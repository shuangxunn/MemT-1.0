"""Run a serial Nano latency sweep entirely inside memt-dev."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen
from uuid import uuid4
from zoneinfo import ZoneInfo

from metrics import TokenClock

HERE = Path(__file__).resolve().parent
INFERENCE = HERE.parents[1]
ROOT = INFERENCE.parent
INPUTS = [128, 512, 2048, 4096, 8192, 16384, 32768, 65536]
OUTPUTS = [32, 128, 512, 2048, 8192]


def dump(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def append(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value) + "\n")


def read_lines(path):
    return (
        [json.loads(line) for line in path.read_text().splitlines() if line]
        if path.exists()
        else []
    )


def gpu_probe():
    spec = importlib.util.spec_from_file_location(
        "latency_gpu_watch", ROOT / "tools/watch_idle_gpus.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    snapshot = module.probe()
    return snapshot, module.idle_gpus(snapshot, 100, 5)


class Server:
    def __init__(self, args, run):
        self.args, self.run = args, run
        self.process = None
        self.log = None
        self.attempt = max(
            [0] + [int(path.stem.split("-")[-1]) for path in run.glob("command-*.json")]
        )

    def start(self):
        snapshot, idle = gpu_probe()
        chosen = self.args.gpu_uuids.split(",")
        if len(set(chosen)) != len(chosen) or not set(chosen).issubset(
            {gpu["uuid"] for gpu in idle}
        ):
            raise RuntimeError(
                "The selected GPUs are no longer idle: " + json.dumps(snapshot)
            )
        append(self.run / "gpu_checks.jsonl", snapshot)
        with socket.socket() as check:
            check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            check.bind(("127.0.0.1", self.args.port))
        self.attempt += 1
        env = dict(os.environ)
        env.update(
            CUDA_VISIBLE_DEVICES=self.args.gpu_uuids,
            OMP_NUM_THREADS="4",
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            PYTHONPATH=str(HERE)
            + os.pathsep
            + str(INFERENCE)
            + os.pathsep
            + env.get("PYTHONPATH", ""),
            MEMT_LATENCY_PROFILE_DIR=str(self.run / "profile"),
        )
        # Fix one eager configuration for every length; do not inherit graph experiments.
        for name in list(env):
            if name.startswith("MEMT_EXPERIMENT_"):
                env.pop(name)
        # Use the model's current imr-v1 defaults; older fairness keys are rejected.
        runtime = {}
        command = [
            sys.executable,
            "-m",
            "memt_sglang.launch",
            "--model-path",
            self.args.model,
            "--port",
            str(self.args.port),
            "--tp-size",
            str(len(chosen)),
            "--ep-size",
            "1",
            "--dp-size",
            "1",
            "--state-directory",
            str(self.run / "state"),
            "--max-sessions-per-rank",
            "3",
            "--max-inflight-commits-per-rank",
            "1",
            "--max-cpu-state-bytes",
            str(32 * 40 * 1024**2),
            "--min-kv-tokens",
            "2048",
            "--max-total-tokens",
            "262144",
            "--context-length",
            "262144",
            "--max-prefill-tokens",
            "245760",
            "--max-running-requests",
            "1",
            "--mem-fraction-static",
            str(self.args.mem_fraction_static or (0.80 if len(chosen) == 1 else 0.70)),
            "--dtype",
            "bfloat16",
            "--attention-backend",
            "triton",
            "--sampling-backend",
            "pytorch",
            "--linear-attn-backend",
            "triton",
            "--mamba-ssm-dtype",
            "float32",
            "--moe-runner-backend",
            "triton",
            "--disable-custom-all-reduce",
            "--stream-interval",
            "1",
            "--json-model-override-args",
            json.dumps({"memt_runtime": runtime}),
        ]
        if getattr(self.args, "enable_radix_cache", False):
            command.append("--enable-radix-cache")
        dump(
            self.run / f"command-{self.attempt}.json",
            dict(command=command, gpu_uuids=chosen, runtime=runtime),
        )
        self.log = (self.run / f"server-{self.attempt}.log").open("a", buffering=1)
        self.process = subprocess.Popen(
            command,
            cwd=INFERENCE,
            env=env,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        print(
            json.dumps(
                dict(
                    event="server_start",
                    pid=self.process.pid,
                    attempt=self.attempt,
                    run=str(self.run),
                )
            ),
            flush=True,
        )
        from memt_sglang.client import NativeClient

        self.client = NativeClient(f"http://127.0.0.1:{self.args.port}", timeout=3600)
        deadline = time.monotonic() + 1200
        while True:
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"Server exited {self.process.returncode}; inspect server-{self.attempt}.log"
                )
            try:
                self.capabilities = self.client.capabilities(refresh=True)
                break
            except Exception:
                if time.monotonic() > deadline:
                    raise TimeoutError("Nano readiness exceeded 20 minutes")
                time.sleep(1)
        dump(self.run / f"capabilities-{self.attempt}.json", self.capabilities)
        print(json.dumps(dict(event="server_ready", attempt=self.attempt)), flush=True)

    def stop(self):
        if self.process is not None:
            # Only the server process group created by this runner is signalled.
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=15)
            self.process = None
        if self.log is not None:
            self.log.close()
            self.log = None


def stream_query(client, endpoint, session, ids, output_tokens, lease):
    rid = f"memt|{session}|query|{uuid4().hex}"
    payload = dict(
        rid=rid,
        input_ids=ids,
        stream=True,
        memt_lease=lease,
        memt_epoch=client.capabilities()["epoch"],
        sampling_params=dict(
            max_new_tokens=output_tokens,
            min_new_tokens=output_tokens,
            n=1,
            ignore_eos=False,
            temperature=0.0,
            top_p=1.0,
            skip_special_tokens=False,
        ),
    )
    request = Request(
        endpoint + "/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    clock = TokenClock(started)
    meta, final_ids, done = {}, [], False
    with urlopen(request, timeout=3600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            now = time.perf_counter()
            if data == b"[DONE]":
                done = True
                continue
            if not data:
                continue
            result = json.loads(data)
            if result.get("error"):
                raise RuntimeError(str(result["error"]))
            meta = result.get("meta_info", {})
            if meta.get("id") != rid:
                raise RuntimeError("SSE response RID mismatch")
            if result.get("output_ids"):
                final_ids = result["output_ids"]
                clock.observe(len(final_ids), now)
    result = dict(
        clock.result(),
        rid=rid,
        http_ms=(time.perf_counter() - started) * 1000,
        finish_reason=meta.get("finish_reason"),
        server_meta=meta,
        output_ids=final_ids,
        cached_tokens=meta.get("cached_tokens"),
        output_ids_sha256=hashlib.sha256(json.dumps(final_ids).encode()).hexdigest(),
    )
    if not done or clock.count != output_tokens:
        raise RuntimeError("Incomplete fixed-length response: " + json.dumps(result))
    if meta.get("prompt_tokens") not in (None, len(ids)):
        raise RuntimeError("Server prompt token count differs from exact input length")
    return result


def build_prompts(tokenizer, lengths):
    marker = "LATENCY_INSERT_POINT_63781"
    rendered = tokenizer.apply_chat_template(
        [dict(role="user", content=marker)],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    before, after = rendered.split(marker)
    prefix = tokenizer.encode(before, add_special_tokens=False)
    suffix = tokenizer.encode(after, add_special_tokens=False)
    filler = tokenizer.encode(
        " The observations are recorded in order. Continue the detailed numbered explanation without stopping.",
        add_special_tokens=False,
    )
    prompts = {}
    for length in lengths:
        count = length - len(prefix) - len(suffix)
        if count < 1:
            raise ValueError("Input length is shorter than the chat template")
        prompts[length] = (
            prefix + (filler * (count // len(filler) + 1))[:count] + suffix
        )
        assert len(prompts[length]) == length
    return prompts


def monitor(run, stop):
    while not stop.is_set():
        try:
            append(run / "gpu_usage.jsonl", gpu_probe()[0])
        except Exception as error:
            append(
                run / "gpu_usage.jsonl", dict(error=str(error), time_ns=time.time_ns())
            )
        stop.wait(20)


def main(args):
    if sys.platform != "linux" or not Path("/.dockerenv").exists():
        raise RuntimeError(
            "This runner must execute inside the authorized memt-dev container"
        )
    run = (
        Path(args.resume_run)
        if args.resume_run
        else HERE
        / "results"
        / datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    )
    run = run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    (run / "state").mkdir(exist_ok=True)
    inputs = [int(value) for value in args.inputs.split(",")]
    outputs = [int(value) for value in args.outputs.split(",")]
    model_config = json.loads((Path(args.model) / "config.json").read_text())
    text_config = model_config["backbone_configs"]["text_config"]
    manifest = dict(
        run=str(run),
        started_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        gpu_uuids=args.gpu_uuids.split(","),
        model=args.model,
        tp=len(args.gpu_uuids.split(",")),
        ep=1,
        dp=1,
        inputs=inputs,
        skipped_inputs=[
            int(value) for value in args.skipped_inputs.split(",") if value
        ],
        outputs=outputs,
        repeats=args.repeats,
        warmups_per_input=2,
        context_limit=text_config["max_position_embeddings"],
        model_config_sha256=hashlib.sha256(
            (Path(args.model) / "config.json").read_bytes()
        ).hexdigest(),
        packages={
            name: importlib.metadata.version(name)
            for name in (
                "torch",
                "sglang",
                "transformers",
                "flashinfer-python",
                "sglang-kernel",
            )
        },
        definitions=dict(
            ttft="Loopback HTTP send to first SSE frame with at least one output token; lease acquired beforehand",
            tpot="(arrival of last new output token - arrival of first)/(actual output tokens - 1)",
            commit_cuda="CUDA-event span of the full native forward, including backbone and TP communication",
            memory_cuda="Sum of CUDA-event spans of the ten Mem run_layer calls within a commit forward",
            transfers="Actual StatePool._host/_upload, ten FP32 layer tensors, 40 MiB per TP rank; allocation included in D2H wall time",
        ),
    )
    if args.resume_run:
        original_manifest = json.loads((run / "manifest.json").read_text())
        if original_manifest["tp"] != manifest["tp"]:
            raise ValueError("Cannot combine different TP configurations in one run")
        manifest["started_at"] = original_manifest["started_at"]
        append(
            run / "resumptions.jsonl",
            dict(
                time_ns=time.time_ns(),
                inputs=inputs,
                reason="Fixed SSE epoch selection; skip OOM inputs as authorized",
            ),
        )
    dump(run / "manifest.json", manifest)
    dump(run / "model_config.json", model_config)
    status = dict(
        phase="starting",
        ok=False,
        completed_queries=len(
            {
                (row["input_tokens"], row["requested_output_tokens"], row["repeat"])
                for row in read_lines(run / "queries.jsonl")
                if row.get("ok") and not row["warmup"]
            }
        ),
        total_queries=len(inputs) * len(outputs) * args.repeats,
        run=str(run),
    )
    dump(run / "status.json", status)
    print(json.dumps(dict(event="run", **status)), flush=True)
    server = Server(args, run)
    stop = threading.Event()
    monitor_thread = None
    try:
        server.start()
        monitor_thread = threading.Thread(target=monitor, args=(run, stop), daemon=True)
        monitor_thread.start()
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.model, local_files_only=True, trust_remote_code=False
        )
        prompts = build_prompts(tokenizer, sorted(set(inputs + [128, 2048])))
        query_session = "lat_query_" + uuid4().hex[:12]

        def seed_query_session():
            nonlocal query_session
            query_session = "lat_query_" + uuid4().hex[:12]
            server.client.create_session(query_session, tenant_id="latency")
            server.client.commit(query_session, prompts[2048])

        def restart():
            server.stop()
            time.sleep(3)
            server.start()

        # Phase 1: genuine state migrations under pressure on the loaded server.
        previous_phases = read_lines(run / "phases.jsonl")
        if not any(
            row.get("phase") == "transfer" and row.get("event") == "end"
            for row in previous_phases
        ):
            status.update(phase="transfer")
            dump(run / "status.json", status)
            append(
                run / "phases.jsonl",
                dict(phase="transfer", event="start", time_ns=time.time_ns()),
            )
            sessions = [
                "lat_transfer_" + str(index) + "_" + uuid4().hex[:8]
                for index in range(6)
            ]
            for session in sessions:
                server.client.create_session(session, tenant_id="latency")
            for cycle in range(12):
                for session in sessions:
                    server.client.commit(session, prompts[128])
                print(
                    json.dumps(dict(event="transfer_cycle", cycle=cycle + 1)),
                    flush=True,
                )
            for session in sessions:
                server.client.close(session)
            append(
                run / "phases.jsonl",
                dict(phase="transfer", event="end", time_ns=time.time_ns()),
            )

        # Phase 2: one unchunked commit request per input length, with real weights.
        completed = {
            (row["input_tokens"], row["repeat"])
            for row in read_lines(run / "commits.jsonl")
            if row.get("ok")
        }
        for length in inputs:
            if all((length, repeat) in completed for repeat in range(args.repeats)):
                continue
            failed = False
            for repeat in range(-2, args.repeats):
                if repeat >= 0 and (length, repeat) in completed:
                    continue
                session = f"lat_commit_{length}_{repeat + 2}_{uuid4().hex[:8]}"
                status.update(phase="commit", input_tokens=length, repeat=repeat)
                dump(run / "status.json", status)
                row = dict(
                    input_tokens=length,
                    repeat=repeat,
                    warmup=repeat < 0,
                    session=session,
                    server_attempt=server.attempt,
                )
                try:
                    server.client.create_session(session, tenant_id="latency")
                    with server.client.lease(session) as lease:
                        started = time.perf_counter()
                        with server.client.transaction(
                            session, lease=lease
                        ) as transaction:
                            before = time.perf_counter()
                            response = server.client.request(
                                session,
                                "commit",
                                prompts[length],
                                max_new_tokens=0,
                                lease=lease,
                                transaction=transaction,
                            )
                            row["generate_http_ms"] = (
                                time.perf_counter() - before
                            ) * 1000
                            row["rid"] = response["meta_info"]["id"]
                        row["transaction_ms"] = (time.perf_counter() - started) * 1000
                    row["ok"] = True
                    server.client.close(session)
                except Exception as error:
                    row.update(ok=False, error=f"{type(error).__name__}: {error}")
                    failed = True
                append(run / "commits.jsonl", row)
                print(
                    json.dumps(
                        dict(
                            event="commit",
                            **{k: v for k, v in row.items() if k != "rid"},
                        )
                    ),
                    flush=True,
                )
                if failed:
                    append(run / "failures.jsonl", row)
                    restart()
                    break

        # Phase 3: resident read-only Mem; no implicit commit and no retained KV.
        seed_query_session()
        completed = {
            (row["input_tokens"], row["requested_output_tokens"], row["repeat"])
            for row in read_lines(run / "queries.jsonl")
            if row.get("ok")
        }
        for length in inputs:
            invalid = [
                output
                for output in outputs
                if length + output > manifest["context_limit"]
            ]
            for output in invalid:
                append(
                    run / "failures.jsonl",
                    dict(
                        phase="query",
                        input_tokens=length,
                        requested_output_tokens=output,
                        error="Input plus output exceeds checkpoint context limit",
                    ),
                )
            valid = [output for output in outputs if output not in invalid]
            cases = [(min(valid), -2), (min(valid), -1)] if valid else []
            cases += [
                (output, repeat) for output in valid for repeat in range(args.repeats)
            ]
            failed = False
            for output, repeat in cases:
                if repeat >= 0 and (length, output, repeat) in completed:
                    continue
                status.update(
                    phase="query",
                    input_tokens=length,
                    output_tokens=output,
                    repeat=repeat,
                )
                dump(run / "status.json", status)
                row = dict(
                    input_tokens=length,
                    requested_output_tokens=output,
                    repeat=repeat,
                    warmup=repeat < 0,
                    session=query_session,
                    server_attempt=server.attempt,
                )
                try:
                    with server.client.lease(query_session) as lease:
                        observation = server.client.control(
                            query_session, "status", lease=lease
                        )
                        if not observation["resident"]:
                            raise RuntimeError(
                                "Query benchmark state is not GPU resident"
                            )
                        row.update(
                            stream_query(
                                server.client,
                                server.client.base_url,
                                query_session,
                                prompts[length],
                                output,
                                lease,
                            )
                        )
                    row["ok"] = True
                except Exception as error:
                    row.update(ok=False, error=f"{type(error).__name__}: {error}")
                    failed = True
                append(run / "queries.jsonl", row)
                if not row["warmup"] and row["ok"]:
                    status["completed_queries"] += 1
                dump(run / "status.json", status)
                print(
                    json.dumps(
                        dict(
                            event="query",
                            **{
                                k: v
                                for k, v in row.items()
                                if k not in ("token_frames", "server_meta")
                            },
                        )
                    ),
                    flush=True,
                )
                if failed:
                    append(run / "failures.jsonl", row)
                    restart()
                    seed_query_session()
                    break
            if failed:
                append(
                    run / "failures.jsonl",
                    dict(
                        phase="query",
                        input_tokens=length,
                        error="Remaining combinations at this input length were not run after the recorded failure",
                    ),
                )
        server.client.close(query_session)
        status.update(
            phase="complete",
            ok=True,
            finished_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        )
    except BaseException as error:
        status.update(
            phase="failed",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        stop.set()
        if monitor_thread is not None:
            monitor_thread.join(timeout=25)
        server.stop()
        status["server_cleaned_up"] = True
        status["gpu_after"] = gpu_probe()[0]
        dump(run / "status.json", status)
        print(json.dumps(dict(event="finished", **status)), flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/home/zh/models/MemT-1.0-Nano")
    parser.add_argument("--gpu-uuids", required=True)
    parser.add_argument("--mem-fraction-static", type=float)
    parser.add_argument("--port", type=int, default=31019)
    parser.add_argument("--inputs", default=",".join(map(str, INPUTS)))
    parser.add_argument("--outputs", default=",".join(map(str, OUTPUTS)))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--resume-run")
    parser.add_argument("--skipped-inputs", default="")
    raise SystemExit(main(parser.parse_args()))
