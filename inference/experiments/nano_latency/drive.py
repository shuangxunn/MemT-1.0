"""Poll selected container-visible GPUs every 180 seconds, then run the sweep."""

import argparse
import importlib.util
import json
import shlex
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(args):
    spec = importlib.util.spec_from_file_location(
        "latency_watch", HERE.parents[2] / "tools/watch_idle_gpus.py"
    )
    watch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(watch)
    next_check = (
        datetime.fromisoformat(args.not_before).timestamp() if args.not_before else 0
    )
    stop_file = HERE / "results/STOP_WAITING"
    last_heartbeat = 0
    while True:
        now = time.time()
        if stop_file.exists():
            print(json.dumps(dict(event="waiting_stopped")), flush=True)
            return 2
        if now < next_check:
            if now - last_heartbeat >= 50:
                print(
                    json.dumps(
                        dict(
                            event="waiting",
                            next_check=datetime.fromtimestamp(
                                next_check, timezone.utc
                            ).isoformat(),
                        )
                    ),
                    flush=True,
                )
                last_heartbeat = now
            time.sleep(min(10, next_check - now))
            continue
        try:
            snapshot = watch.remote_probe(watch.DEFAULT_HOST)
            idle = watch.idle_gpus(snapshot, 100, 5)
            if args.gpu_indices:
                indices = [int(value) for value in args.gpu_indices.split(",")]
                idle = [gpu for gpu in idle if gpu["index"] in indices]
                count = len(indices)
            else:
                count = args.count
            record = dict(
                event="gpu_check",
                checked_at=snapshot["checked_at"],
                idle_count=len(idle),
                gpus=[
                    dict(
                        index=gpu["index"],
                        uuid=gpu["uuid"],
                        used_mib=gpu["memory_used_mib"],
                        util=gpu["utilization_pct"],
                    )
                    for gpu in snapshot["gpus"]
                ],
            )
            print(json.dumps(record), flush=True)
            if len(idle) >= count:
                selected = ",".join(gpu["uuid"] for gpu in idle[:count])
                command = shlex.join(
                    [
                        "docker",
                        "exec",
                        "-i",
                        "memt-dev",
                        "/opt/memt-venv/bin/python",
                        "-u",
                        "/workspace/inference/experiments/nano_latency/"
                        + (
                            "transfer_reuse.py"
                            if args.reuse_control
                        else "kv_cache.py"
                        if args.kv_cache
                            else "transfer_sweep.py"
                            if args.transfers
                            else "focused.py"
                            if args.focused
                            else "run.py"
                        ),
                        "--gpu-uuids",
                        selected,
                        *(["--resume-run", args.resume_run] if args.resume_run else []),
                        *(
                            ["--skipped-inputs", args.skipped_inputs]
                            if args.skipped_inputs
                            else []
                        ),
                    ]
                )
                print(json.dumps(dict(event="launch", gpu_uuids=selected)), flush=True)
                return subprocess.run(
                    [
                        "ssh",
                        "-T",
                        "-o",
                        "BatchMode=yes",
                        "-o",
                        "ConnectTimeout=15",
                        "-o",
                        "ServerAliveInterval=15",
                        "-o",
                        "ServerAliveCountMax=2",
                        watch.DEFAULT_HOST,
                        command,
                    ]
                ).returncode
        except Exception as error:
            print(
                json.dumps(
                    dict(event="probe_error", error=f"{type(error).__name__}: {error}")
                ),
                flush=True,
            )
        next_check = time.time() + 180


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--not-before")
    parser.add_argument("--gpu-indices")
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--resume-run")
    parser.add_argument("--skipped-inputs", default="")
    parser.add_argument("--focused", action="store_true")
    parser.add_argument("--transfers", action="store_true")
    parser.add_argument("--reuse-control", action="store_true")
    parser.add_argument("--kv-cache", action="store_true")
    raise SystemExit(main(parser.parse_args()))
