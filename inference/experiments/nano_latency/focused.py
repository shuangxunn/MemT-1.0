"""Two serial scans: fixed output for TTFT, fixed input for TPOT."""

import argparse
import hashlib
import importlib.metadata
import json
import socket
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from run import (
    HERE,
    INPUTS,
    OUTPUTS,
    Server,
    append,
    build_prompts,
    dump,
    gpu_probe,
    monitor,
    read_lines,
    stream_query,
)


def experiment_cases(inputs, outputs):
    return [dict(scan="ttft", input_tokens=n, output_tokens=16) for n in inputs] + [
        dict(scan="tpot", input_tokens=16384, output_tokens=n) for n in outputs
    ]


def main(args):
    if sys.platform != "linux" or not Path("/.dockerenv").exists():
        raise RuntimeError("Execute inside the authorized memt-dev container")
    inputs = [int(value) for value in args.inputs.split(",")]
    outputs = [int(value) for value in args.outputs.split(",")]
    cases = experiment_cases(inputs, outputs)
    run = (
        Path(args.resume_run)
        if args.resume_run
        else HERE
        / "results"
        / (
            datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
            + "-focused"
        )
    ).resolve()
    run.mkdir(parents=True, exist_ok=True)
    (run / "state").mkdir(exist_ok=True)
    config_path = Path(args.model) / "config.json"
    config = json.loads(config_path.read_text())
    context = config["backbone_configs"]["text_config"]["max_position_embeddings"]
    if any(case["input_tokens"] + case["output_tokens"] > context for case in cases):
        raise ValueError("A requested case exceeds checkpoint context")
    manifest = dict(
        design="focused",
        started_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        run=str(run),
        model=args.model,
        gpu_uuids=args.gpu_uuids.split(","),
        tp=len(args.gpu_uuids.split(",")),
        ep=1,
        dp=1,
        concurrency=1,
        inputs=inputs,
        outputs=outputs,
        cases=cases,
        repeats=args.repeats,
        ttft_fixed_output=16,
        tpot_fixed_input=16384,
        warmups_per_input=2,
        context_limit=context,
        model_config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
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
            ttft="Loopback HTTP send to first SSE frame carrying output IDs; lease, status and tokenization excluded",
            tpot="(arrival of last new output token - arrival of first)/(actual output count-1)",
            memory="A fixed nonzero state seeded using a 2048-token commit; resident and read-only during measurement",
            warmup="Two output16 requests per unique input length before its measured requests",
        ),
        prior_run="20261219-224656",
        skipped_prior_oom_inputs=[131072, 245760],
    )
    if args.resume_run:
        previous = json.loads((run / "manifest.json").read_text())
        for key in ("design", "tp", "cases", "repeats", "model_config_sha256"):
            if previous[key] != manifest[key]:
                raise ValueError(f"Cannot resume with different {key}")
        manifest["started_at"] = previous["started_at"]
        append(
            run / "resumptions.jsonl",
            dict(time_ns=time.time_ns(), reason="Resume focused scans"),
        )
    dump(run / "manifest.json", manifest)
    dump(run / "model_config.json", config)
    completed = {
        (
            row["scan"],
            row["input_tokens"],
            row["requested_output_tokens"],
            row["repeat"],
        )
        for row in read_lines(run / "queries.jsonl")
        if row.get("ok") and not row["warmup"]
    }
    status = dict(
        phase="starting",
        ok=False,
        run=str(run),
        completed_queries=len(completed),
        total_queries=len(cases) * args.repeats,
        design="focused",
    )
    dump(run / "status.json", status)
    print(json.dumps(dict(event="run", **status)), flush=True)
    server = Server(args, run)
    stop = threading.Event()
    thread = None
    active_row = None
    active_started = None
    try:
        server.start()
        thread = threading.Thread(target=monitor, args=(run, stop), daemon=True)
        thread.start()
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.model, local_files_only=True, trust_remote_code=False
        )
        prompts = build_prompts(tokenizer, sorted(set(inputs + [2048, 16384])))
        session = "lat_focus_" + uuid4().hex[:12]

        def seed():
            nonlocal session
            session = "lat_focus_" + uuid4().hex[:12]
            server.client.create_session(
                session, tenant_id="latency", epoch=server.capabilities["epoch"]
            )
            server.client.commit(session, prompts[2048])

        seed()
        warmed = set()
        failed_cases = []
        for case in cases:
            scan, length, output = (
                case["scan"],
                case["input_tokens"],
                case["output_tokens"],
            )
            if all(
                (scan, length, output, repeat) in completed
                for repeat in range(args.repeats)
            ):
                continue
            trials = [(16, -2), (16, -1)] if length not in warmed else []
            trials += [(output, repeat) for repeat in range(args.repeats)]
            failed = False
            for requested_output, repeat in trials:
                key = (scan, length, requested_output, repeat)
                if repeat >= 0 and key in completed:
                    continue
                status.update(
                    phase="query",
                    scan=scan,
                    input_tokens=length,
                    output_tokens=requested_output,
                    repeat=repeat,
                )
                dump(run / "status.json", status)
                row = dict(
                    scan=scan,
                    input_tokens=length,
                    requested_output_tokens=requested_output,
                    repeat=repeat,
                    warmup=repeat < 0,
                    session=session,
                    server_attempt=server.attempt,
                )
                active_row = row
                active_started = time.time_ns()
                try:
                    with server.client.lease(session) as lease:
                        observation = server.client.control(
                            session, "status", lease=lease
                        )
                        if not observation["resident"]:
                            raise RuntimeError("Mem must already reside on GPU")
                        row.update(
                            stream_query(
                                server.client,
                                server.client.base_url,
                                session,
                                prompts[length],
                                requested_output,
                                lease,
                            )
                        )
                    row["ok"] = True
                except Exception as error:
                    row.update(ok=False, error=f"{type(error).__name__}: {error}")
                    append(run / "failures.jsonl", row)
                    failed = True
                row["started_at_ns"] = active_started
                row["finished_at_ns"] = time.time_ns()
                append(run / "queries.jsonl", row)
                active_row = None
                if row["ok"] and not row["warmup"]:
                    completed.add(key)
                    status["completed_queries"] = len(completed)
                dump(run / "status.json", status)
                print(
                    json.dumps(
                        dict(
                            event="query",
                            **{
                                key: value
                                for key, value in row.items()
                                if key not in ("token_frames", "server_meta")
                            },
                        )
                    ),
                    flush=True,
                )
                if failed:
                    logs = (run / f"server-{server.attempt}.log").read_text(
                        errors="replace"
                    )
                    oom = (
                        "out of memory" in logs.lower()
                        or "outofmemoryerror" in logs.lower()
                    )
                    if not oom:
                        raise RuntimeError(
                            "Non-OOM request failure; inspect failures.jsonl before continuing"
                        )
                    failed_cases.append(case)
                    append(
                        run / "skipped_cases.jsonl",
                        dict(
                            case=case,
                            reason="Observed CUDA OOM",
                            time_ns=time.time_ns(),
                        ),
                    )
                    server.stop()
                    time.sleep(3)
                    server.start()
                    seed()
                    warmed.clear()
                    break
            if not failed:
                warmed.add(length)
        server.client.close(session)
        status.update(
            phase="complete"
            if len(completed) == status["total_queries"]
            else "partial",
            ok=len(completed) == status["total_queries"],
            skipped_cases=failed_cases,
            finished_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        )
    except BaseException as error:
        if active_row is not None:
            active_row.update(
                ok=False,
                interrupted=True,
                started_at_ns=active_started,
                finished_at_ns=time.time_ns(),
                error=f"{type(error).__name__}: {error}",
            )
            append(run / "interrupted_requests.jsonl", active_row)
        status.update(
            phase="paused" if isinstance(error, KeyboardInterrupt) else "failed",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        if not isinstance(error, KeyboardInterrupt):
            raise
    finally:
        stop.set()
        if thread is not None:
            thread.join(timeout=25)
        server.stop()
        status["server_cleaned_up"] = True
        with socket.socket() as check:
            check.settimeout(2)
            status["server_port_closed"] = (
                check.connect_ex(("127.0.0.1", args.port)) != 0
            )
        status["gpu_after"] = gpu_probe()[0]
        dump(run / "status.json", status)
        print(json.dumps(dict(event="finished", **status)), flush=True)
    return 0 if status["phase"] in ("complete", "partial", "paused") else 1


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
