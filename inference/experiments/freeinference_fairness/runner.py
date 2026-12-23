"""Prepare, calibrate and replay the FreeInference/Nano MemT workload."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

INFERENCE_ROOT = Path(__file__).resolve().parents[2]
if str(INFERENCE_ROOT) not in sys.path:
    sys.path.insert(0, str(INFERENCE_ROOT))

from freeinference_trace import (
    W1_END_MS,
    W1_START_MS,
    TraceRequest,
    ensure_trace,
    load_window,
    select_dense_window,
)
from metrics import summarize_requests
from replay import StreamingTransport, replay_open_loop, run_saturated_probe
from workload import (
    MODEL_CONTEXT_TOKENS,
    MODEL_OUTPUT_LIMIT,
    ReplayRequest,
    prepare_workload,
)

from memt_sglang.client.native import NativeClient

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DEFAULT_WARMUP_SECONDS = 300
DEFAULT_MEASUREMENT_SECONDS = 600
SLOT_BYTES = 40 * 1024 * 1024
CPU_BACKING_BYTES = 50 * 1024**3


def run_directory():
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d-%H%M%S")
    output = RESULTS / stamp
    output.mkdir(parents=True)
    return output


def save_json(path: Path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def load_requests(path: Path) -> list[TraceRequest]:
    with path.open(encoding="utf-8") as source:
        return [TraceRequest(**json.loads(line)) for line in source if line.strip()]


def prepare_source(args):
    output = Path(args.output) if args.output else run_directory()
    output.mkdir(parents=True, exist_ok=True)
    source_shard = ensure_trace(
        Path(args.trace) if args.trace else output / "freeinference_day.zst"
    )
    warmup_ms = int(args.warmup_seconds * 1000)
    measurement_ms = int(args.measurement_seconds * 1000)
    if args.measurement_start == "auto":
        if warmup_ms != 300_000 or measurement_ms != 600_000:
            raise ValueError(
                "automatic dense-window selection requires five-minute warmup and ten-minute measurement"
            )
        requests, window_choice = select_dense_window(
            source_shard,
            warmup_ms=warmup_ms,
            measurement_ms=measurement_ms,
        )
        measurement_start_ms = window_choice["measurement_start_ms"]
        measurement_end_ms = window_choice["measurement_end_ms"]
        warmup_start_ms = window_choice["warmup_start_ms"]
    else:
        measurement_start = datetime.fromisoformat(args.measurement_start)
        if measurement_start.tzinfo is None:
            raise ValueError("measurement-start must include a UTC offset")
        measurement_start_ms = int(measurement_start.timestamp() * 1000)
        warmup_start_ms = measurement_start_ms - warmup_ms
        measurement_end_ms = measurement_start_ms + measurement_ms
        requests = load_window(
            source_shard,
            warmup_start_ms=warmup_start_ms,
            measurement_start_ms=measurement_start_ms,
            measurement_end_ms=measurement_end_ms,
        )
        window_choice = {
            "measurement_start_ms": measurement_start_ms,
            "measurement_end_ms": measurement_end_ms,
            "warmup_start_ms": warmup_start_ms,
            "selection_rule": "explicit start_ms window",
        }
    print(
        json.dumps(
            {
                "phase": "reading_freeinference_window",
                "trace_file": str(source_shard),
                "warmup_start_ms": warmup_start_ms,
                "measurement_start_ms": measurement_start_ms,
                "measurement_end_ms": measurement_end_ms,
            }
        ),
        flush=True,
    )
    if not requests:
        raise RuntimeError("FreeInference window returned no usable requests")
    trace_path = output / "source_window.jsonl"
    with trace_path.open("w", encoding="utf-8") as stream:
        for row in requests:
            stream.write(json.dumps(asdict(row), separators=(",", ":")) + "\n")

    warmup = [row for row in requests if row.started_at * 1000 < measurement_start_ms]
    measurement = [
        row
        for row in requests
        if measurement_start_ms <= row.started_at * 1000 < measurement_end_ms
    ]
    warmup_sessions = {row.session_id for row in warmup}
    measurement_sessions = {row.session_id for row in measurement}

    metadata = {
        "dataset": "FreeInference Agentic Trace 2026-06-21 daily shard",
        "synthetic_content": True,
        "source_trace_sha256": "6febe1f01df542cae13daa2e509d22d1a86b78b22bfad21ef4f44b027c549e53",
        "selection_rule": "top-level requests selected only by start_ms; source end_ms is ignored",
        "session_rule": "FreeInference explicit session_id scoped by user_id",
        "trace_order_tie_break": "daily-shard session/request iteration order",
        "original_w1_start_ms": W1_START_MS,
        "original_w1_end_ms": W1_END_MS,
        "window_choice": window_choice,
        "replay_origin": warmup_start_ms / 1000,
        "measurement_start": measurement_start_ms / 1000,
        "measurement_end": measurement_end_ms / 1000,
        "source_warmup_seconds": args.warmup_seconds,
        "source_measurement_seconds": args.measurement_seconds,
        "warmup_requests": len(warmup),
        "measurement_requests": len(measurement),
        "source_total_requests": len(requests),
        "warmup_users": len({row.tenant_id for row in warmup}),
        "measurement_users": len({row.tenant_id for row in measurement}),
        "warmup_sessions": len(warmup_sessions),
        "measurement_sessions": len(measurement_sessions),
        "source_sessions_total": len(warmup_sessions | measurement_sessions),
        "source_shard": str(source_shard),
        "trace_file": str(output / "source_window.jsonl"),
    }
    summary_path = output / "trace_metadata.json"
    save_json(summary_path, metadata)
    print(
        json.dumps({"trace": str(trace_path), "metadata": metadata}, indent=2),
        flush=True,
    )


def peak_session_cohort(requests: list[ReplayRequest]) -> list[ReplayRequest]:
    by_session = {}
    for row in requests:
        by_session.setdefault(row.session_id, row)
    return [by_session[session] for session in sorted(by_session)]


def idle_gpu_uuids():
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()
    return {
        fields[0].strip()
        for row in rows
        if len(fields := row.split(",")) == 3
        and float(fields[1]) < 100
        and float(fields[2]) <= 5
    }


def visible_idle_gpu_uuids():
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()
    return [
        fields[0].strip()
        for row in rows
        if len(fields := row.split(",")) == 3
        and float(fields[1]) < 100
        and float(fields[2]) <= 5
    ]


def resolve_gpus(args):
    if args.gpus is None:
        idle = visible_idle_gpu_uuids()
        if len(idle) < 2:
            raise RuntimeError(f"Need two idle H20 GPUs; only found {len(idle)}")
        args.gpus = idle[:2]


def check_selected_gpus(gpus: list[str]):
    idle = idle_gpu_uuids()
    selected = set(gpus)
    if len(selected) != 2:
        raise ValueError("Nano TP2 requires exactly two distinct GPU UUIDs")
    if not selected <= idle:
        raise RuntimeError(
            f"selected GPUs are not currently idle; selected={sorted(selected)} idle={sorted(idle)}"
        )


def server_command(args, run_dir: Path):
    runtime = {"tenant_weights": {}}
    for name in ("fairness_alpha", "active_window_seconds", "min_residency_seconds"):
        value = getattr(args, name, None)
        if value is not None:
            runtime[name] = value
    command = [
        sys.executable,
        "-m",
        "memt_sglang.launch",
        "--model-path",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--tp-size",
        "2",
        "--dp-size",
        "1",
        "--ep-size",
        "1",
        "--state-directory",
        str(run_dir / "state"),
        "--max-sessions-per-rank",
        str(args.max_sessions_per_rank),
        "--max-inflight-commits-per-rank",
        str(args.max_inflight_commits_per_rank),
        "--max-cpu-state-bytes",
        str(CPU_BACKING_BYTES),
        "--min-kv-tokens",
        "2048",
        "--max-total-tokens",
        str(MODEL_CONTEXT_TOKENS),
        "--context-length",
        str(MODEL_CONTEXT_TOKENS),
        "--max-running-requests",
        str(args.running_requests),
        "--max-prefill-tokens",
        str(MODEL_CONTEXT_TOKENS),
        "--mem-fraction-static",
        "0.60",
        "--dtype",
        "bfloat16",
        "--attention-backend",
        "triton",
        "--linear-attn-backend",
        "triton",
        "--sampling-backend",
        "pytorch",
        "--mamba-ssm-dtype",
        "float32",
        "--moe-runner-backend",
        "triton",
        "--disable-custom-all-reduce",
        "--json-model-override-args",
        json.dumps({"memt_runtime": runtime}),
    ]
    if args.retain_kv:
        command.insert(-2, "--enable-streaming-session")
    return command


class RunningServer:
    def __init__(self, args, run_dir):
        self.args = args
        self.run_dir = run_dir
        self.server = None
        self.log = None

    def __enter__(self):
        try:
            resolve_gpus(self.args)
            check_selected_gpus(self.args.gpus)
            self.run_dir.mkdir(parents=True, exist_ok=True)
            (self.run_dir / "state").mkdir(exist_ok=True)
            with socket.socket() as check:
                check.bind(("127.0.0.1", self.args.port))
            command = server_command(self.args, self.run_dir)
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": ",".join(self.args.gpus),
                "OMP_NUM_THREADS": "4",
                "HF_HUB_OFFLINE": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "PYTHONPATH": str(Path.cwd()),
            }
            self.log = (self.run_dir / "server.log").open("w", encoding="utf-8")
            self.server = subprocess.Popen(
                command,
                stdout=self.log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            self.command = command
            client = NativeClient(f"http://127.0.0.1:{self.args.port}", timeout=3600)
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if self.server.poll() is not None:
                    raise RuntimeError(
                        f"Nano TP2 server exited with {self.server.returncode}"
                    )
                try:
                    capability = client.capabilities(refresh=True)
                    save_json(self.run_dir / "server_identity.json", capability)
                    save_json(
                        self.run_dir / "server_command.json",
                        {"argv": command, "gpu_uuids": self.args.gpus},
                    )
                    return client
                except Exception:
                    time.sleep(1)
            raise TimeoutError("Nano TP2 did not become ready within 10 minutes")
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def __exit__(self, exc_type, exc_value, tb):
        group_gone = True
        if self.server is not None:
            try:
                os.killpg(self.server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.server.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.server.wait(timeout=30)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                try:
                    os.killpg(self.server.pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            try:
                os.killpg(self.server.pid, 0)
            except ProcessLookupError:
                group_gone = True
            else:
                group_gone = False
        if self.log is not None:
            self.log.close()
        with socket.socket() as check:
            port_closed = check.connect_ex(("127.0.0.1", self.args.port)) != 0
        save_json(
            self.run_dir / "server_cleanup.json",
            {
                "server_exit_code": None
                if self.server is None
                else self.server.returncode,
                "process_group_gone": group_gone,
                "port_closed": port_closed,
            },
        )


def choose_synthetic_token_id(model_path: str) -> int:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    special = set(tokenizer.all_special_ids)
    for phrase in (" x", " hello", " 7", " test", " apple", " the"):
        ids = tokenizer.encode(phrase, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in special:
            return int(ids[0])
    for token_id in range(min(tokenizer.vocab_size, 2048)):
        if token_id not in special:
            return int(token_id)
    raise RuntimeError("Could not identify a non-special synthetic input token")


def validate_length_budget(client: NativeClient, token_id: int, path: Path):
    """Exercise both approved Nano token extremes before rate calibration."""
    transport = StreamingTransport(client.base_url)
    client.transport = transport
    # The single output token reserves 1 slot inside the 262,144-token context.
    session = "nano-context-budget-probe"
    client.create_session(session, tenant_id="__context_budget__")
    transport.set_scheduled_arrival(time.monotonic())
    started = time.monotonic()
    prompt_result = client.query(
        session,
        [token_id] * (MODEL_CONTEXT_TOKENS - 1),
        max_new_tokens=1,
        sampling={"temperature": 0},
    )
    prompt_elapsed = time.monotonic() - started
    client.close(session)

    session = "nano-output-budget-probe"
    client.create_session(session, tenant_id="__output_budget__")
    transport.set_scheduled_arrival(time.monotonic())
    started = time.monotonic()
    output_result = client.query(
        session,
        [token_id],
        max_new_tokens=MODEL_OUTPUT_LIMIT,
        sampling={"temperature": 0},
    )
    output_elapsed = time.monotonic() - started
    client.close(session)
    checks = {
        "context_limit_tokens": MODEL_CONTEXT_TOKENS,
        "output_limit_tokens": MODEL_OUTPUT_LIMIT,
        "longest_prompt_finish_reason": prompt_result.get("meta_info", {}).get(
            "finish_reason"
        ),
        "longest_prompt_actual_input_tokens": MODEL_CONTEXT_TOKENS - 1,
        "longest_prompt_actual_output_tokens": len(prompt_result.get("output_ids", [])),
        "longest_prompt_elapsed_seconds": prompt_elapsed,
        "max_output_actual_input_tokens": 1,
        "max_output_actual_output_tokens": len(output_result.get("output_ids", [])),
        "max_output_elapsed_seconds": output_elapsed,
        "prompt_limit_passed": len(prompt_result.get("output_ids", [])) == 1,
        "output_limit_passed": len(output_result.get("output_ids", []))
        == MODEL_OUTPUT_LIMIT,
    }
    save_json(path, checks)
    if not checks["prompt_limit_passed"] or not checks["output_limit_passed"]:
        raise RuntimeError("Nano context/output length budget acceptance failed")
    return checks


async def monitor_fairness(client, stop_event, output_path: Path, *, interval=30):
    session = "memt-fairness-metric-observer"
    await asyncio.to_thread(client.create_session, session, tenant_id="__observer__")
    samples = []
    try:
        with client.lease(session) as token:
            while not stop_event.is_set():
                try:
                    status = await asyncio.to_thread(
                        client.control, session, "status", lease=token
                    )
                    fairness = status.get("mem_fairness", {})
                    samples.append(
                        {
                            "time_monotonic": time.monotonic(),
                            "tenants": fairness.get("tenants", {}),
                            "queue": fairness.get("queue", {}),
                            "transfers": fairness.get("transfers", {}),
                        }
                    )
                    save_json(output_path, samples)
                except Exception as error:
                    samples.append({"error": f"{type(error).__name__}: {error}"})
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=interval)
                except asyncio.TimeoutError:
                    pass
    finally:
        await asyncio.to_thread(client.close, session)
    return samples


def load_metadata(trace_path: Path):
    path = trace_path.with_name("trace_metadata.json")
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def calibration_run(args):
    trace = Path(args.trace)
    metadata = load_metadata(trace)
    source = load_requests(trace)
    replay_requests, scaled = prepare_workload(
        source,
        replay_origin=metadata["replay_origin"],
        measurement_start=metadata["measurement_start"],
        measurement_end=metadata["measurement_end"],
        sustainable_rate_rps=metadata["measurement_requests"]
        / metadata["source_measurement_seconds"],
        target_fraction=1.0,
    )
    length_rows = [row for row in replay_requests if row.is_measurement]
    session_rows = peak_session_cohort(replay_requests)
    output = Path(args.output) if args.output else run_directory()
    output.mkdir(parents=True, exist_ok=True)
    print(
        json.dumps(
            {
                "phase": "tp2_nano_budget_and_sustainable_rate",
                "trace_requests": len(source),
                "measurement_lengths": len(length_rows),
                "source_session_cohort": len(session_rows),
                "slot_count": 60,
                "cpu_backing_bytes_per_dp_rank": CPU_BACKING_BYTES,
                "concurrency": args.concurrency,
                "warmup_seconds": args.warmup_seconds,
                "measurement_seconds": args.measurement_seconds,
            }
        ),
        flush=True,
    )
    token_id = choose_synthetic_token_id(args.model)
    resolve_gpus(args)
    print(json.dumps({"selected_gpu_uuids": args.gpus}), flush=True)
    with RunningServer(args, output) as client:
        budget = validate_length_budget(client, token_id, output / "length_budget.json")
        transport = StreamingTransport(f"http://127.0.0.1:{args.port}")
        probe = asyncio.run(
            run_saturated_probe(
                session_rows,
                length_rows,
                client=client,
                transport=transport,
                warmup_seconds=args.warmup_seconds,
                measurement_seconds=args.measurement_seconds,
                concurrency=args.concurrency,
                output_file=output / "calibration_requests.jsonl",
                synthetic_token_id=token_id,
                progress=lambda state: print(json.dumps(state), flush=True),
            )
        )
    probe["length_budget"] = budget
    probe["synthetic_token_id"] = token_id
    probe["method"] = (
        "closed-loop saturated completion rate; fixed outstanding concurrency and all sessions present in the selected start-time window"
    )
    save_json(output / "calibration.json", probe)
    print(
        json.dumps(
            {"calibration": str(output / "calibration.json"), **probe}, indent=2
        ),
        flush=True,
    )


def replay_run(args):
    trace_path = Path(args.trace)
    metadata = load_metadata(trace_path)
    source = load_requests(trace_path)
    replay_requests, scaled = prepare_workload(
        source,
        replay_origin=metadata["replay_origin"],
        measurement_start=metadata["measurement_start"],
        measurement_end=metadata["measurement_end"],
        sustainable_rate_rps=args.mu,
        target_fraction=0.5,
    )
    output = Path(args.output) if args.output else run_directory()
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "scaling.json", scaled)
    print(
        json.dumps({"phase": "scaled_replay", "scaling": scaled}, indent=2), flush=True
    )
    token_id = choose_synthetic_token_id(args.model)
    resolve_gpus(args)
    print(json.dumps({"selected_gpu_uuids": args.gpus}), flush=True)
    stop_event = asyncio.Event()
    with RunningServer(args, output) as client:
        transport = StreamingTransport(f"http://127.0.0.1:{args.port}")

        async def execute():
            replay_task = asyncio.create_task(
                replay_open_loop(
                    replay_requests,
                    client=client,
                    transport=transport,
                    output_file=output / "requests.jsonl",
                    max_client_workers=args.client_workers,
                    synthetic_token_id=token_id,
                    retain_kv=args.retain_kv,
                    progress=lambda state: print(json.dumps(state), flush=True),
                )
            )
            monitor_task = asyncio.create_task(
                monitor_fairness(
                    client,
                    stop_event,
                    output / "fairness_status_samples.json",
                    interval=args.status_interval,
                )
            )
            try:
                rows = await replay_task
            finally:
                stop_event.set()
            status = await monitor_task
            return rows, status

        rows, status = asyncio.run(execute())
    metrics = summarize_requests(rows)
    save_json(output / "metrics.json", metrics)
    replay_metadata = {
        **scaled,
        "slot_count": args.max_sessions_per_rank + args.max_inflight_commits_per_rank,
        "slots_per_rank": args.max_sessions_per_rank + args.max_inflight_commits_per_rank,
        "max_sessions_per_rank": args.max_sessions_per_rank,
        "max_inflight_commits_per_rank": args.max_inflight_commits_per_rank,
        "state_bytes_per_slot": SLOT_BYTES,
        "max_cpu_state_bytes_per_dp_rank": CPU_BACKING_BYTES,
        "model": args.model,
        "tensor_parallel": 2,
        "data_parallel": 1,
        "synthetic_content": True,
        "retain_kv": args.retain_kv,
        "source_cached_tokens_are_only_covariates": True,
        "status_samples": len(status),
        "static_isolation_counterfactual": "not_run",
    }
    save_json(output / "run_metadata.json", replay_metadata)
    print(
        json.dumps(
            {
                "run": str(output),
                "metadata": replay_metadata,
                "measurement": {
                    key: value for key, value in metrics.items() if key != "per_user"
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser(
        "prepare", help="fetch and select the FreeInference W1 request window"
    )
    prepare.add_argument(
        "--trace", help="verified FreeInference daily .jsonl.zst shard"
    )
    prepare.add_argument(
        "--measurement-start",
        default="auto",
        help="'auto' selects the densest 10-minute subwindow in the prior W1 hour",
    )
    prepare.add_argument("--warmup-seconds", type=float, default=DEFAULT_WARMUP_SECONDS)
    prepare.add_argument(
        "--measurement-seconds", type=float, default=DEFAULT_MEASUREMENT_SECONDS
    )
    prepare.add_argument("--output")
    prepare.set_defaults(function=prepare_source)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--trace", required=True, help="source_window.jsonl")
    common.add_argument("--model", default="/home/zh/models/MemT-1.0-Nano")
    common.add_argument("--gpus", nargs=2, metavar=("GPU_UUID_1", "GPU_UUID_2"))
    common.add_argument("--port", type=int, default=31041)
    common.add_argument("--running-requests", type=int, default=60)
    common.add_argument("--max-sessions-per-rank", type=int, default=59)
    common.add_argument("--max-inflight-commits-per-rank", type=int, default=1)
    common.add_argument("--fairness-alpha", type=float)
    common.add_argument("--active-window-seconds", type=float)
    common.add_argument("--min-residency-seconds", type=float)
    common.add_argument("--retain-kv", action="store_true")
    common.add_argument("--output")

    calibrate = commands.add_parser(
        "calibrate", parents=[common], help="measure sustainable TP2 service rate"
    )
    calibrate.add_argument("--warmup-seconds", type=float, default=300)
    calibrate.add_argument("--measurement-seconds", type=float, default=600)
    calibrate.add_argument("--concurrency", type=int, default=60)
    calibrate.set_defaults(function=calibration_run)

    replay = commands.add_parser(
        "replay", parents=[common], help="replay the trace at 0.5 times measured mu"
    )
    replay.add_argument("--mu", type=float, required=True)
    replay.add_argument("--client-workers", type=int, default=128)
    replay.add_argument("--status-interval", type=float, default=30)
    replay.set_defaults(function=replay_run)
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        args.function(args)
    except BaseException:
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
