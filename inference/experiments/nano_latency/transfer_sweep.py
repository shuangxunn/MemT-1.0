"""Measure pageable H2D/D2H using the actual Mem StatePool copy methods."""

import argparse
import gc
import importlib.metadata
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from run import HERE, append, dump, gpu_probe

SIZES_MIB = [40, 80, 160, 320, 640, 1024, 1280]


def chunks_for(size_mib, layout):
    """Keep Nano/Flash endpoint layer counts; intermediate layers total exactly."""
    total = size_mib * 1024**2 // 4
    count = 1 if layout == "contiguous" else (20 if size_mib == 1280 else 10)
    base, extra = divmod(total, count)
    return [base + (index < extra) for index in range(count)]


def measure(torch, operation, start, end):
    torch.cuda.current_stream().synchronize()
    since = time.perf_counter_ns()
    start.record()
    result = operation()
    end.record()
    end.synchronize()
    wall_ms = (time.perf_counter_ns() - since) / 1e6
    return result, wall_ms, start.elapsed_time(end)


def main(args):
    if sys.platform != "linux" or not Path("/.dockerenv").exists():
        raise RuntimeError("Execute only inside the authorized memt-dev container")
    snapshot, idle = gpu_probe()
    chosen = args.gpu_uuids.split(",")
    if len(chosen) != 1 or chosen[0] not in {
        gpu["uuid"] for gpu in idle if gpu["index"] == 0
    }:
        raise RuntimeError("Requested physical GPU 0 is no longer idle")
    os.environ["CUDA_VISIBLE_DEVICES"] = chosen[0]
    sizes = [int(value) for value in args.sizes_mib.split(",")]
    layouts = ["mem_layers", "contiguous"]
    run = (
        HERE
        / "results"
        / (
            datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
            + "-transfers"
        )
    )
    run.mkdir(parents=True)
    import torch

    from memt_sglang.runtime.state import StatePool

    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    manifest = dict(
        design="transfer_sweep",
        run=str(run),
        started_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        physical_gpu_index=0,
        gpu_uuids=chosen,
        sizes_mib=sizes,
        layouts=layouts,
        warmups=args.warmups,
        repeats=args.repeats,
        dtype="float32",
        cpu_memory="pageable",
        gpu_name=torch.cuda.get_device_name(0),
        cuda_version=torch.version.cuda,
        packages={
            name: importlib.metadata.version(name)
            for name in ("torch", "sglang", "numpy")
        },
        nvidia_smi_before=snapshot,
        definitions=dict(
            h2d="StatePool._upload into preallocated GPU slot, CPU source already materialized",
            d2h="StatePool._host: detach().to(cpu,copy=True), includes fresh pageable CPU allocation",
            timing="Isolated current stream, perf_counter plus CUDA events, synchronize before and after",
            layouts="mem_layers: 10 FP32 tensors except 1280MiB uses20; contiguous: one FP32 tensor",
            correctness="Full torch.equal round trip for each size and layout, outside timing",
            scope="Independent transfer microbenchmark using runtime methods; no model, no queue or fairness controls",
        ),
    )
    dump(run / "manifest.json", manifest)
    (run / "topology.txt").write_text(
        subprocess.run(
            ["nvidia-smi", "topo", "-m"], capture_output=True, text=True
        ).stdout
    )
    status = dict(
        phase="running",
        ok=False,
        run=str(run),
        completed_samples=0,
        total_samples=len(sizes) * len(layouts) * 2 * args.repeats,
    )
    dump(run / "status.json", status)
    print(json.dumps(dict(event="run", **status)), flush=True)
    expected_cpu = pool = downloaded = None
    checks = []
    try:
        for size in sizes:
            for layout in layouts:
                counts = chunks_for(size, layout)
                shapes = {layer: (elements,) for layer, elements in enumerate(counts)}
                pool = StatePool(
                    shapes,
                    max_sessions_per_rank=1,
                    max_inflight_commits_per_rank=1,
                    max_cpu_state_bytes=0,
                    device="cuda:0",
                )
                assert pool.session_bytes == size * 1024**2
                pool.ensure("transfer")
                slot = pool.sessions["transfer"]
                expected_cpu = {
                    layer: torch.empty(elements, dtype=torch.float32, device="cpu")
                    for layer, elements in enumerate(counts)
                }
                generator = torch.Generator(device="cpu").manual_seed(20261220 + size)
                for tensor in expected_cpu.values():
                    tensor.uniform_(-1, 1, generator=generator)
                    assert not tensor.is_pinned()
                pool._upload(slot, expected_cpu)
                torch.cuda.synchronize()
                downloaded = pool._host("transfer")
                assert all(
                    torch.equal(downloaded[layer], tensor)
                    for layer, tensor in expected_cpu.items()
                )
                downloaded = None
                check = dict(
                    size_mib=size,
                    layout=layout,
                    full_round_trip_equal=True,
                    chunk_count=len(counts),
                    chunk_bytes=[count * 4 for count in counts],
                    bytes=pool.session_bytes,
                    cpu_pinned=False,
                )
                checks.append(check)
                append(run / "correctness.jsonl", check)
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                # The source stays resident on both CPU and GPU. Warmups and
                # measured pairs alternate direction order to reduce drift.
                for repeat in range(-args.warmups, args.repeats):
                    directions = ["H2D", "D2H"] if repeat % 2 == 0 else ["D2H", "H2D"]
                    for direction in directions:
                        status.update(
                            size_mib=size,
                            layout=layout,
                            direction=direction,
                            repeat=repeat,
                        )
                        dump(run / "status.json", status)
                        if direction == "H2D":
                            _, wall_ms, cuda_ms = measure(
                                torch,
                                lambda: pool._upload(slot, expected_cpu),
                                start,
                                end,
                            )
                        else:
                            downloaded, wall_ms, cuda_ms = measure(
                                torch, lambda: pool._host("transfer"), start, end
                            )
                            assert all(
                                not tensor.is_pinned() for tensor in downloaded.values()
                            )
                            downloaded = None  # CPU deallocation is outside timing.
                        row = dict(
                            size_mib=size,
                            nbytes=size * 1024**2,
                            layout=layout,
                            chunk_count=len(counts),
                            direction=direction,
                            repeat=repeat,
                            warmup=repeat < 0,
                            wall_ms=wall_ms,
                            cuda_ms=cuda_ms,
                            effective_gib_per_second=(size / 1024) / (wall_ms / 1000),
                        )
                        append(run / "transfers.jsonl", row)
                        if repeat >= 0:
                            status["completed_samples"] += 1
                # Check the actual final payload too, after all measured trials.
                downloaded = pool._host("transfer")
                assert all(
                    torch.equal(downloaded[layer], tensor)
                    for layer, tensor in expected_cpu.items()
                )
                print(
                    json.dumps(
                        dict(
                            event="transfer_case_complete",
                            size_mib=size,
                            layout=layout,
                            samples_per_direction=args.repeats,
                            completed_samples=status["completed_samples"],
                        )
                    ),
                    flush=True,
                )
                dump(run / "status.json", status)
                downloaded = expected_cpu = pool = None
                gc.collect()
                torch.cuda.empty_cache()
        status.update(
            phase="complete",
            ok=True,
            finished_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            correctness_checks=len(checks),
            all_correct=True,
        )
    except BaseException as error:
        status.update(
            phase="failed",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        downloaded = expected_cpu = pool = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        status["remaining_torch_allocated_bytes"] = torch.cuda.memory_allocated()
        dump(run / "status.json", status)
        print(json.dumps(dict(event="finished", **status)), flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-uuids", required=True)
    parser.add_argument("--sizes-mib", default=",".join(map(str, SIZES_MIB)))
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    raise SystemExit(main(parser.parse_args()))
