"""Container-only Nano TP2 smoke test; starts and cleans up only its own server."""

import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from memt_sglang.client.native import MemTClientError, NativeClient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/home/zh/models/MemT-1.0-Nano")
    parser.add_argument("--port", type=int, default=31017)
    args = parser.parse_args()
    run = (
        Path(__file__).parent
        / "results"
        / datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    )
    run.mkdir(parents=True)
    state = run.resolve() / "state"
    state.mkdir()
    info = {
        "run": str(run.resolve()),
        "checks": {},
        "runtime": {
            "fairness_alpha": 0.5,
            "active_window_seconds": 300,
            "min_residency_seconds": 2,
            "tenant_weights": {"alice": 1, "bob": 1},
        },
    }
    server = None
    log = None
    started = time.monotonic()
    try:
        gpu_lines = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=uuid,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).splitlines()
        free = [
            line.split(",")[0].strip()
            for line in gpu_lines
            if int(line.split(",")[1]) < 100
        ]
        if len(free) < 2:
            raise RuntimeError(
                "Two empty GPUs are required; no running job will be stopped"
            )
        info["gpu_uuids"] = free[:2]
        with socket.socket() as check:
            check.bind(("127.0.0.1", args.port))
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": ",".join(free[:2]),
            "OMP_NUM_THREADS": "4",
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
        cmd = [
            sys.executable,
            "-m",
            "memt_sglang.launch",
            "--model-path",
            args.model,
            "--port",
            str(args.port),
            "--tp-size",
            "2",
            "--ep-size",
            "1",
            "--dp-size",
            "1",
            "--state-directory",
            str(state),
            "--max-sessions-per-rank",
            "2",
            "--max-inflight-commits-per-rank",
            "1",
            "--max-cpu-state-bytes",
            str(8 * 40 * 1024 * 1024),
            "--min-kv-tokens",
            "2048",
            "--max-total-tokens",
            "8192",
            "--context-length",
            "4096",
            "--max-running-requests",
            "2",
            "--max-prefill-tokens",
            "4096",
            "--mem-fraction-static",
            "0.60",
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
            "--json-model-override-args",
            json.dumps({"memt_runtime": info["runtime"]}),
        ]
        info["command"] = cmd
        log = (run / "server.log").open("w")
        server = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        print(
            json.dumps({"server_pid": server.pid, "run": str(run), "gpus": free[:2]}),
            flush=True,
        )
        base = f"http://127.0.0.1:{args.port}"
        client = NativeClient(base, timeout=180)
        deadline = time.monotonic() + 600
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"Server exited {server.returncode}; see server.log")
            try:
                capabilities = client.capabilities(refresh=True)
                break
            except Exception:
                if time.monotonic() > deadline:
                    raise TimeoutError("Server readiness timed out")
                time.sleep(1)
        print("server_ready", flush=True)
        info["checks"]["startup"] = True
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        document = tokenizer.encode(
            "Remember this fact: the project code is ORCHID 472. " * 8
        )
        query = tokenizer.encode("What is the project code? Answer briefly.")
        created = []

        def create(name, tenant):
            client.create_session(name, tenant_id=tenant)
            created.append(name)

        def status(name):
            with client.lease(name) as lease:
                return client.control(name, "status", lease=lease)

        def export(name, filename):
            with client.lease(name) as lease:
                return client.control(
                    name,
                    "export",
                    lease=lease,
                    file=filename,
                    encoding=capabilities["memory_encoding"],
                )

        def digest(filename):
            from safetensors.torch import load_file

            h = hashlib.sha256()
            for key, tensor in sorted(load_file(state / filename).items()):
                h.update(key.encode())
                h.update(tensor.contiguous().numpy().tobytes())
            return h.hexdigest()

        try:
            create("alice1", "alice")
            create("alice2", "alice")
            client.commit("alice1", document)
            baseline = client.query(
                "alice1", query, max_new_tokens=12, sampling={"temperature": 0}
            )
            export("alice1", "before.safetensors")
            client.commit("alice2", document)
            create("bob1", "bob")
            client.commit("bob1", document)
            observations = {name: status(name) for name in created}
            info["after_pressure"] = observations
            assert not observations["alice1"]["resident"], observations
            restored = client.query(
                "alice1", query, max_new_tokens=12, sampling={"temperature": 0}
            )
            export("alice1", "after.safetensors")
            info["state_sha256"] = {
                "before": digest("before.safetensors"),
                "after": digest("after.safetensors"),
            }
            assert info["state_sha256"]["before"] == info["state_sha256"]["after"]
            assert baseline["output_ids"] == restored["output_ids"]
            info["checks"]["commit_spill_restore_exact_state"] = True
            info["checks"]["restored_generation_matches"] = True
            info["generation_ids"] = baseline["output_ids"]
            print("state_round_trip_passed", flush=True)

            # Import into a candidate and publish, then verify the same state.
            with client.lease("alice1") as lease:
                client.control("alice1", "begin", lease=lease, transaction="import-tx")
                client.control(
                    "alice1",
                    "import",
                    lease=lease,
                    transaction="import-tx",
                    file="before.safetensors",
                    encoding=capabilities["memory_encoding"],
                )
                client.control(
                    "alice1", "publish", lease=lease, transaction="import-tx"
                )
            export("alice1", "imported.safetensors")
            assert digest("imported.safetensors") == info["state_sha256"]["before"]
            info["checks"]["import_publish_state"] = True
        finally:
            for name in created:
                try:
                    client.close(name)
                except Exception:
                    pass

        # An open transaction pins two slots. A fresh session protects the last
        # slot under Q. Admission must wait and then resume when abort frees one.
        create("pinned", "alice")
        lease = client.control("pinned", "acquire", ttl=180)["lease"]
        client.control("pinned", "begin", lease=lease, transaction="hold")
        create("fresh", "bob")
        with ThreadPoolExecutor(max_workers=1) as workers:
            since = time.monotonic()
            waiting = workers.submit(client.create_session, "waiting", tenant_id="bob")
            time.sleep(0.2)
            observation = client.control("pinned", "status", lease=lease)
            assert observation["mem_fairness"]["queued"] == 1, observation
            assert not waiting.done()
            client.control("pinned", "abort", lease=lease, transaction="hold")
            waiting.result(timeout=15)
            created.append("waiting")
            info["queue_wait_seconds"] = time.monotonic() - since
            info["checks"]["queue_unblocks_after_abort"] = True
        client.control("pinned", "release", lease=lease)
        for name in ("pinned", "fresh", "waiting"):
            client.close(name)

        # Close an HTTP connection while its create is queued, then let all Q
        # deadlines expire. It must never create a worker session later.
        create("pin2", "alice")
        lease = client.control("pin2", "acquire", ttl=180)["lease"]
        client.control("pin2", "begin", lease=lease, transaction="hold2")
        create("fresh2", "bob")
        body = json.dumps(
            {"action": "create", "session": "disconnected", "tenant_id": "bob"}
        ).encode()
        with socket.create_connection(("127.0.0.1", args.port)) as connection:
            connection.sendall(
                b"POST /memt/control HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: "
                + str(len(body)).encode()
                + b"\r\n\r\n"
                + body
            )
            time.sleep(0.2)
            observation = client.control("pin2", "status", lease=lease)
            assert observation["mem_fairness"]["queued"] == 1
        time.sleep(0.3)
        observation = client.control("pin2", "status", lease=lease)
        assert observation["mem_fairness"]["queued"] == 0, observation
        client.control("pin2", "abort", lease=lease, transaction="hold2")
        client.control("pin2", "release", lease=lease)
        time.sleep(2.1)
        # Acquire reconciles the uncertain tokenizer reservation. Unknown worker
        # state is proven absent and the reservation is removed.
        try:
            client.control("disconnected", "acquire", ttl=30)
        except MemTClientError as error:
            assert "Unknown session" in str(error), str(error)
        else:
            raise AssertionError("Disconnected admission executed after cancellation")
        client.create_session("disconnected", tenant_id="bob")
        client.close("disconnected")
        client.close("pin2")
        client.close("fresh2")
        info["checks"]["disconnect_cancels_without_late_create"] = True
        info["ok"] = True
    except BaseException:
        info["ok"] = False
        info["error"] = traceback.format_exc()
        print(info["error"], flush=True)
    finally:
        if server is not None and server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()
        if log is not None:
            log.close()
        info["elapsed_seconds"] = time.monotonic() - started
        (run / "live_result.json").write_text(
            json.dumps(info, indent=2), encoding="utf8"
        )
        print(json.dumps(info, indent=2), flush=True)
    return 0 if info["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
