"""Nano TP1/TP2 HTTP and CUDA acceptance; owns only its server process groups."""

import argparse
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from memt_sglang.client.native import NativeClient

OUT = Path(__file__).resolve().parent / "results"


def wait_for(predicate, *, seconds=30):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(0.05)
    raise TimeoutError("Acceptance condition did not become true")


def idle_uuids():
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


def tensor_digest(filename):
    from safetensors.torch import load_file

    digest = hashlib.sha256()
    for name, tensor in sorted(load_file(filename).items()):
        digest.update(name.encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def stop_owned_server(server):
    """Retire descendants even when the server leader already failed."""

    def group_exists():
        try:
            os.killpg(server.pid, 0)
            return True
        except ProcessLookupError:
            return False

    if group_exists():
        try:
            os.killpg(server.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        server.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(server.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        server.wait(timeout=20)
    deadline = time.monotonic() + 5
    while group_exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    return not group_exists()


def run_server(args, tp, root):
    run = root / f"tp{tp}"
    state_dir = run / "state"
    state_dir.mkdir(parents=True)
    port = args.port + tp - 1
    selected = args.gpus.split(",")[:tp]
    if not set(selected) <= idle_uuids():
        raise RuntimeError(
            "Selected GPUs are no longer idle; no task will be displaced"
        )
    with socket.socket() as check:
        check.bind(("127.0.0.1", port))
    runtime = {"tenant_weights": {"A": 1, "B": 1, "C": 1}}
    command = [
        sys.executable,
        "-m",
        "memt_sglang.launch",
        "--model-path",
        args.model,
        "--port",
        str(port),
        "--tp-size",
        str(tp),
        "--dp-size",
        "1",
        "--ep-size",
        "1",
        "--state-directory",
        str(state_dir),
        "--max-sessions-per-rank",
        "2",
        "--max-inflight-commits-per-rank",
        "1",
        "--min-kv-tokens",
        "2048",
        "--max-total-tokens",
        "8192",
        "--context-length",
        "4096",
        "--max-running-requests",
        "8",
        "--max-prefill-tokens",
        "4096",
        "--mem-fraction-static",
        "0.80" if tp == 1 else "0.60",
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
    info = {
        "tp": tp,
        "gpu_uuids": selected,
        "command": command,
        "checks": {},
        "ok": False,
    }
    result_file = run / "live_result.json"

    def progress(phase):
        info["phase"] = phase
        result_file.write_text(json.dumps(info, indent=2), encoding="utf8")
        print(
            json.dumps({"tp": tp, "phase": phase, "checks": info["checks"]}), flush=True
        )

    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": ",".join(selected),
        "OMP_NUM_THREADS": "4",
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "PYTHONPATH": str(Path.cwd()),
    }
    executor = ThreadPoolExecutor(max_workers=2)
    log = (run / "server.log").open("w")
    server = subprocess.Popen(
        command,
        stdout=log,
        stderr=subprocess.STDOUT,
        env=environment,
        start_new_session=True,
    )
    info["server_pid"] = server.pid
    started = time.monotonic()
    client = NativeClient(f"http://127.0.0.1:{port}", timeout=180)
    try:
        progress("starting")
        deadline = time.monotonic() + 600
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"Server exited {server.returncode}")
            try:
                capabilities = client.capabilities(refresh=True)
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Server readiness timed out") from None
                time.sleep(1)
        info["checks"]["startup"] = True
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        document = tokenizer.encode("Remember: the project code is ORCHID 472. " * 8)
        prompt = tokenizer.encode("What is the project code? Answer briefly.")

        def status(name, lease=None):
            if lease is not None:
                return client.control(name, "status", lease=lease)
            with client.lease(name) as token:
                return client.control(name, "status", lease=token)

        def export(name, filename):
            with client.lease(name) as token:
                client.control(
                    name,
                    "export",
                    lease=token,
                    file=filename,
                    encoding=capabilities["memory_encoding"],
                )
            return tensor_digest(state_dir / filename)

        # Real model writes -> versioned async backup -> eviction -> exact restore.
        client.create_session("remember", tenant_id="A")
        client.commit("remember", document)
        before_query = client.query(
            "remember", prompt, max_new_tokens=12, sampling={"temperature": 0}
        )
        before = export("remember", "before.safetensors")
        cleaned = wait_for(lambda: (v := status("remember"))["cpu_backup_valid"] and v)
        assert cleaned["gpu_clean"], cleaned
        assert cleaned["mem_fairness"]["transfers"]["background_completed"] > 0
        assert len(cleaned["mem_tp"]) == tp
        comparable = [
            {k: v for k, v in row.items() if k != "tp_rank"}
            for row in cleaned["mem_tp"]
        ]
        assert all(row == comparable[0] for row in comparable), comparable
        info["tp_clean_state"] = cleaned["mem_tp"]
        info["checks"]["async_clean_and_tp_consensus"] = True
        for i in range(6):
            client.create_session(f"pressure{i}", tenant_id="B")
        assert not status("remember")["resident"]
        after_query = client.query(
            "remember", prompt, max_new_tokens=12, sampling={"temperature": 0}
        )
        after = export("remember", "after.safetensors")
        assert before == after
        assert before_query["output_ids"] == after_query["output_ids"]
        path = after_query["memt_mem"]
        assert path["T_restore_seconds"] > 0, path
        info["restore_admission"] = path
        info["state_sha256"] = {"before": before, "after": after}
        info["checks"]["state_and_generation_round_trip"] = True
        for name in ["remember", *(f"pressure{i}" for i in range(6))]:
            client.close(name)
        progress("state_round_trip_passed")

        # Three slots: an established transaction pins two; hot owns the third.
        # A cold begin needs two slots, so it waits and blocks a later hot query.
        for name, tenant in (("cold", "C"), ("pinned", "A"), ("hot", "B")):
            client.create_session(name, tenant_id=tenant)
        pinned_lease = client.control("pinned", "acquire", ttl=180)["lease"]
        cold_lease = client.control("cold", "acquire", ttl=180)["lease"]
        client.control("pinned", "begin", lease=pinned_lease, transaction="hold")
        assert not status("cold", cold_lease)["resident"]
        cold = executor.submit(
            client.control, "cold", "begin", lease=cold_lease, transaction="cold-tx"
        )
        wait_for(lambda: status("pinned", pinned_lease)["mem_fairness"]["queued"] == 1)
        hot = executor.submit(client.query, "hot", prompt, max_new_tokens=8)
        queued = wait_for(
            lambda: (
                (v := status("pinned", pinned_lease))["mem_fairness"]["queued"] == 2
                and v
            )
        )
        assert not cold.done() and not hot.done()
        info["blocked_queue"] = queued["mem_fairness"]["queue"]
        commits = client.commit(
            "pinned", document, lease=pinned_lease, transaction="hold"
        )
        assert all(result.get("memt_mem") == {} for result in commits), commits
        client.control("pinned", "publish", lease=pinned_lease, transaction="hold")
        cold.result(timeout=30)
        hot_result = hot.result(timeout=30)
        assert hot_result["memt_mem"]["W_admit_seconds"] > 0
        observation = status("pinned", pinned_lease)
        records = observation["mem_fairness"]["recent_admissions"]
        cold_index = max(
            i
            for i, row in enumerate(records)
            if row["session"] == "cold" and row["action"] == "begin"
        )
        hot_index = max(
            i
            for i, row in enumerate(records)
            if row["session"] == "hot" and row["action"] == "prepare"
        )
        assert cold_index < hot_index
        info["queue_admissions"] = records
        info["checks"]["head_blocks_hot_and_commit_bypasses"] = True
        client.control("cold", "abort", lease=cold_lease, transaction="cold-tx")
        client.control("cold", "release", lease=cold_lease)
        client.control("pinned", "release", lease=pinned_lease)
        for name in ("cold", "pinned", "hot"):
            client.close(name)
        progress("queue_and_commit_passed")

        # Disconnect an exact queued begin; it must not execute after capacity frees.
        client.create_session("cancelcold", tenant_id="C")
        client.create_session("pin2", tenant_id="A")
        lease = client.control("pin2", "acquire", ttl=180)["lease"]
        cancel_lease = client.control("cancelcold", "acquire", ttl=180)["lease"]
        client.control("pin2", "begin", lease=lease, transaction="hold2")
        body = json.dumps(
            {
                "action": "begin",
                "session": "cancelcold",
                "lease": cancel_lease,
                "transaction": "cancel-tx",
            }
        ).encode()
        with socket.create_connection(("127.0.0.1", port)) as connection:
            connection.sendall(
                b"POST /memt/control HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: "
                + str(len(body)).encode()
                + b"\r\n\r\n"
                + body
            )
            wait_for(lambda: status("pin2", lease)["mem_fairness"]["queued"] == 1)
        wait_for(lambda: status("pin2", lease)["mem_fairness"]["queued"] == 0)
        client.control("pin2", "abort", lease=lease, transaction="hold2")
        cancelled = status("cancelcold", cancel_lease)
        assert cancelled["status"] != "open", cancelled
        client.control("cancelcold", "recover", lease=cancel_lease)
        client.control("cancelcold", "begin", lease=cancel_lease, transaction="retry")
        client.control("cancelcold", "abort", lease=cancel_lease, transaction="retry")
        client.control("cancelcold", "release", lease=cancel_lease)
        client.control("pin2", "release", lease=lease)
        for name in ("cancelcold", "pin2"):
            client.close(name)
        info["checks"]["disconnect_has_no_late_begin"] = True
        info["ok"] = True
        progress("passed")
    except BaseException:
        info["error"] = traceback.format_exc()
        progress("failed")
        print(info["error"], flush=True)
    finally:
        group_gone = stop_owned_server(server)
        executor.shutdown(wait=True, cancel_futures=True)
        log.close()
        info["server_exit_code"] = server.returncode
        info["owned_process_group_gone"] = group_gone
        with socket.socket() as check:
            info["port_closed"] = check.connect_ex(("127.0.0.1", port)) != 0
        info["elapsed_seconds"] = time.monotonic() - started
        result_file.write_text(json.dumps(info, indent=2), encoding="utf8")
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/home/zh/models/MemT-1.0-Nano")
    parser.add_argument("--port", type=int, default=31021)
    parser.add_argument(
        "--gpus", required=True, help="Two freshly checked idle GPU UUIDs"
    )
    parser.add_argument("--tp", choices=["1", "2", "both"], default="both")
    args = parser.parse_args()
    if len(set(args.gpus.split(","))) < 2:
        raise ValueError("Two distinct GPU UUIDs are required")
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d-%H%M%S")
    root = OUT / stamp
    root.mkdir(parents=True)
    source = OUT / "source_sync.json"
    if source.exists():
        shutil.copy2(source, root / "source_sync.json")
    summary = {"run": str(root), "ok": False, "runs": []}
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": args.gpus.split(",")[0],
        "MEMT_RUN_CUDA_TESTS": "1",
    }
    if not set(args.gpus.split(",")) <= idle_uuids():
        raise RuntimeError("GPUs are no longer idle")
    with (root / "cuda_tests.log").open("w") as log:
        cuda = subprocess.run(
            [
                sys.executable,
                "-m",
                "unittest",
                "discover",
                "-s",
                "tests",
                "-p",
                "test_imr_cuda.py",
                "-v",
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    summary["cuda_tests_exit_code"] = cuda.returncode
    if cuda.returncode == 0:
        for tp in [1, 2] if args.tp == "both" else [int(args.tp)]:
            item = run_server(args, tp, root)
            summary["runs"].append(item)
            (root / "acceptance.json").write_text(
                json.dumps(summary, indent=2), encoding="utf8"
            )
            if not item["ok"]:
                break
    summary["ok"] = (
        cuda.returncode == 0
        and len(summary["runs"]) == (2 if args.tp == "both" else 1)
        and all(
            r["ok"] and r["port_closed"] and r["owned_process_group_gone"]
            for r in summary["runs"]
        )
    )
    (root / "acceptance.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )
    print(json.dumps({"run": str(root), "ok": summary["ok"]}), flush=True)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
