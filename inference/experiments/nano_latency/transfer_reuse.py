"""D2H destination reuse control and page-fault diagnostics for transfer sweep."""

import argparse
import gc
import json
import os
import resource
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from metrics import summary
from run import HERE, append, dump, gpu_probe
from transfer_sweep import SIZES_MIB, chunks_for, measure


def main(args):
    if sys.platform != "linux" or not Path("/.dockerenv").exists():
        raise RuntimeError("Execute inside memt-dev")
    snapshot, idle = gpu_probe()
    if args.gpu_uuids not in {gpu["uuid"] for gpu in idle if gpu["index"] == 0}:
        raise RuntimeError("Physical GPU0 is no longer idle")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuids
    import torch

    from memt_sglang.runtime.state import StatePool

    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    run = (
        HERE
        / "results"
        / (
            datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
            + "-reuse-control"
        )
    )
    run.mkdir(parents=True)
    dump(
        run / "manifest.json",
        dict(
            design="d2h_reuse_control",
            gpu_uuids=[args.gpu_uuids],
            sizes_mib=SIZES_MIB,
            started_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            warmups=10,
            repeats=30,
            cpu_memory="pageable",
            layout="mem_layers",
            nvidia_smi_before=snapshot,
            definition="D2H copy_ into CPU tensors already allocated and first-touched; compare original _host allocation path, alternate order; collect process minor faults",
        ),
    )
    rows = []
    pool = cpu = downloaded = None
    status = dict(phase="running", ok=False, run=str(run))
    dump(run / "status.json", status)
    print(json.dumps(dict(event="run", **status)), flush=True)
    try:
        for size in SIZES_MIB:
            counts = chunks_for(size, "mem_layers")
            pool = StatePool(
                {index: (count,) for index, count in enumerate(counts)},
                max_sessions_per_rank=1,
                max_inflight_commits_per_rank=1,
                max_cpu_state_bytes=0,
                device="cuda:0",
            )
            pool.ensure("control")
            slot = pool.sessions["control"]
            for tensor in pool.storage.values():
                tensor[slot].fill_(0.375)
            tensor = None
            cpu = {
                index: torch.zeros(count, dtype=torch.float32, device="cpu")
                for index, count in enumerate(counts)
            }
            assert all(not tensor.is_pinned() for tensor in cpu.values())

            def copy():
                for layer, tensor in pool.storage.items():
                    cpu[layer].copy_(tensor[slot])

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            for repeat in range(-10, 30):
                modes = (
                    ["preallocated", "allocate_and_copy"]
                    if repeat % 2 == 0
                    else ["allocate_and_copy", "preallocated"]
                )
                for mode in modes:
                    before = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
                    if mode == "preallocated":
                        _, wall, cuda = measure(torch, copy, start, end)
                    else:
                        downloaded, wall, cuda = measure(
                            torch, lambda: pool._host("control"), start, end
                        )
                    faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt - before
                    if mode == "allocate_and_copy" and repeat == 29:
                        assert all(
                            torch.equal(downloaded[layer], tensor)
                            for layer, tensor in cpu.items()
                        )
                    if mode == "allocate_and_copy":
                        downloaded = None
                    row = dict(
                        size_mib=size,
                        mode=mode,
                        repeat=repeat,
                        warmup=repeat < 0,
                        wall_ms=wall,
                        cuda_ms=cuda,
                        minor_faults=faults,
                    )
                    rows.append(row)
                    append(run / "transfers.jsonl", row)
            torch.cuda.synchronize()
            assert all(torch.all(tensor == 0.375).item() for tensor in cpu.values())
            append(
                run / "correctness.jsonl",
                dict(
                    size_mib=size,
                    preallocated_d2h_all_elements_correct=True,
                    cpu_pinned=False,
                ),
            )
            stats = {
                mode: dict(
                    wall_ms=summary(
                        [
                            row["wall_ms"]
                            for row in rows
                            if row["size_mib"] == size
                            and row["mode"] == mode
                            and not row["warmup"]
                        ]
                    ),
                    minor_faults=summary(
                        [
                            row["minor_faults"]
                            for row in rows
                            if row["size_mib"] == size
                            and row["mode"] == mode
                            and not row["warmup"]
                        ]
                    ),
                )
                for mode in ("preallocated", "allocate_and_copy")
            }
            print(
                json.dumps(
                    dict(event="control_complete", size_mib=size, statistics=stats)
                ),
                flush=True,
            )
            pool = cpu = downloaded = None
            gc.collect()
            torch.cuda.empty_cache()
        status.update(
            phase="complete",
            ok=True,
            samples=420,
            finished_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        )
    finally:
        pool = cpu = downloaded = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        status["remaining_torch_allocated_bytes"] = torch.cuda.memory_allocated()
        dump(run / "status.json", status)
        print(json.dumps(dict(event="finished", **status)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-uuids", required=True)
    main(parser.parse_args())
