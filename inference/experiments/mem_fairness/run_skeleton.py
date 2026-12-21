"""Functional acceptance of the five Mem allocation steps through real HTTP/Nano.

No mocked worker, wall clock, GPU state, or policy decisions; no benchmarks.
"""

import argparse
import hashlib
import io
import json
import os
import signal
import socket
import subprocess
import sys
import time
import traceback
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from memt_sglang.client.native import MemTClientError, NativeClient

STATE_BYTES = 40 * 1024 * 1024
RUNTIME = {
    "fairness_alpha": 0.5,
    "active_window_seconds": 300,
    "min_residency_seconds": 2,
    "tenant_weights": {"weighted2": 2, "requester2": 2},
}


class SkeletonAcceptance(unittest.TestCase):
    def setUp(self):
        self.client = NativeClient(self.base, timeout=40)
        self.names = {}
        self.leases = {}
        self.transactions = {}
        self.created_at = {}
        self.evidence = []
        self.case = {"test": self.id().split(".")[-1], "evidence": self.evidence}
        self.cases.append(self.case)
        self.prefix = self.case["test"].split("_")[1]
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.pending = []
        self.started = time.monotonic()

    def name(self, name):
        return self.prefix + "." + name

    def create(self, name, tenant="solo", source=None):
        full = self.name(name)
        kwargs = {"tenant_id": tenant}
        if source is not None:
            kwargs.update(source=self.name(source), source_lease=self.hold(source))
        self.client.create_session(full, **kwargs)
        self.names[name] = tenant
        self.created_at[name] = time.monotonic()
        return full

    def hold(self, name):
        if name not in self.leases:
            self.leases[name] = self.client.control(
                self.name(name), "acquire", ttl=3600
            )["lease"]
        return self.leases[name]

    def control(self, name, action, **kwargs):
        return self.client.control(
            self.name(name), action, lease=self.hold(name), **kwargs
        )

    def begin(self, name, transaction="tx"):
        result = self.control(name, "begin", transaction=transaction)
        self.transactions[name] = transaction
        return result

    def abort(self, name):
        result = self.control(name, "abort", transaction=self.transactions[name])
        del self.transactions[name]
        return result

    def close(self, name):
        self.control(name, "close")
        self.names.pop(name)
        self.leases.pop(name, None)
        self.transactions.pop(name, None)

    def query(self, name):
        return self.client.query(
            self.name(name),
            self.query_ids,
            lease=self.hold(name),
            max_new_tokens=1,
            sampling={"temperature": 0},
        )

    def snapshot(self, label):
        states = {name: self.control(name, "status") for name in self.names}
        self.assertTrue(states)
        policy = next(iter(states.values()))["mem_fairness"]
        total = sum(t["occupied"] for t in policy["tenants"].values())
        candidates = sum(s["status"] == "open" for s in states.values())
        published = sum(s["resident"] for s in states.values())
        self.assertEqual(total, published + candidates)
        self.assertEqual(total + policy["free_slots"], 8)
        self.assertEqual(policy["capacity_slots"], 8)
        item = {
            "label": label,
            "resident": sorted(n for n, s in states.items() if s["resident"]),
            "open_transactions": sorted(
                n for n, s in states.items() if s["status"] == "open"
            ),
            "policy": policy,
        }
        self.evidence.append(item)
        return item

    def observe_queue(self, witness, label):
        # The addressed pending operation is busy at the service. Observe through
        # a different session, without opening/closing any slot.
        result = self.control(witness, "status")
        policy = result["mem_fairness"]
        self.assertEqual(
            sum(t["occupied"] for t in policy["tenants"].values())
            + policy["free_slots"],
            8,
        )
        self.evidence.append({"label": label, "witness": witness, "policy": policy})
        return policy

    def count(self, snapshot, tenant):
        return snapshot["policy"]["tenants"].get(tenant, {}).get("occupied", 0)

    def counter(self, snapshot, name):
        return snapshot["policy"]["counters"].get(name, 0)

    def writeback(self, snapshot):
        return snapshot["policy"]["transfers"]["writeback_bytes"]

    def assert_transition(self, before, after, victim, added, writebacks=0, clean=0):
        self.assertEqual(
            set(after["resident"]), (set(before["resident"]) - {victim}) | {added}
        )
        self.assertEqual(
            self.counter(after, "evictions") - self.counter(before, "evictions"), 1
        )
        self.assertEqual(
            self.writeback(after) - self.writeback(before), writebacks * STATE_BYTES
        )
        self.assertEqual(
            after["policy"]["transfers"]["clean_evictions"]
            - before["policy"]["transfers"]["clean_evictions"],
            clean,
        )
        self.assertEqual(after["policy"]["free_slots"], before["policy"]["free_slots"])

    def wait_q(self):
        deadline = (
            max(self.created_at.values()) + RUNTIME["min_residency_seconds"] + 0.1
        )
        if deadline > time.monotonic():
            time.sleep(deadline - time.monotonic())

    def export_hash(self, name, label):
        filename = self.prefix + "." + label + ".safetensors"
        self.control(name, "export", file=filename, encoding=self.encoding)
        from safetensors.torch import load_file

        checksum = hashlib.sha256()
        for layer, tensor in sorted(load_file(self.state_directory / filename).items()):
            checksum.update(layer.encode())
            checksum.update(tensor.contiguous().numpy().tobytes())
        return checksum.hexdigest()

    def submit(self, operation, *args, **kwargs):
        future = self.executor.submit(operation, *args, **kwargs)
        self.pending.append(future)
        return future

    def tearDown(self):
        cleanup_errors = []
        # Unblock outstanding work before waiting for threads to finish.
        for name in list(self.transactions):
            try:
                self.abort(name)
            except Exception as error:
                cleanup_errors.append(str(error))
        for future in self.pending:
            try:
                future.result(timeout=12)
            except Exception as error:
                cleanup_errors.append(str(error))
        self.executor.shutdown(wait=True, cancel_futures=True)
        for name in list(self.names):
            try:
                self.close(name)
            except Exception as error:
                cleanup_errors.append(str(error))
        self.case["elapsed_seconds"] = time.monotonic() - self.started
        self.case["cleanup_errors"] = cleanup_errors
        self.assertEqual(cleanup_errors, [], "Test fixture could not clean up")
        print(
            json.dumps({"finished": self.case["test"], "evidence": len(self.evidence)}),
            flush=True,
        )

    def test_01_free_slot_uses_capacity_without_eviction(self):
        self.create("a")
        before = self.snapshot("one resident, seven free")
        self.create("b")
        after = self.snapshot("new session used exactly one free slot")
        self.assertEqual(after["resident"], ["a", "b"])
        self.assertEqual(
            after["policy"]["free_slots"], before["policy"]["free_slots"] - 1
        )
        self.assertEqual(
            self.counter(after, "evictions"), self.counter(before, "evictions")
        )
        self.assertEqual(self.writeback(after), self.writeback(before))
        self.query("b")

    def test_02_weighted_positive_guarantee_selects_normalized_max(self):
        for i in range(3):
            self.create(f"a{i}", "light")
        for i in range(5):
            self.create(f"b{i}", "weighted2")
        self.wait_q()
        before = self.snapshot("A=3,w=1; B=5,w=2; M=8")
        # Including pending J: G_J=1/4, b_J=floor(.5*1/4*8)=1.
        # A's rho=3 exceeds B's rho=2.5 despite B owning more slots.
        self.create("j", "requester")
        after = self.snapshot("J received its positive guarantee from A")
        self.assert_transition(before, after, "a0", "j", clean=1)
        self.assertEqual(
            [self.count(after, t) for t in ("light", "weighted2", "requester")],
            [2, 5, 1],
        )
        self.assertEqual(after["policy"]["tenants"]["requester"]["guarantee"], 1)
        self.assertGreaterEqual(
            self.count(after, "light"), after["policy"]["tenants"]["light"]["guarantee"]
        )
        self.query("j")

    def test_03_candidate_and_transaction_pins_filter_donors(self):
        for i in range(2):
            self.create(f"a{i}", "light")
            self.begin(f"a{i}")
        for i in range(4):
            self.create(f"b{i}", "weighted2")
        self.wait_q()
        before = self.snapshot(
            "A owns four slots, all its published states are transaction-pinned"
        )
        self.assertEqual(self.count(before, "light"), 4)
        self.create("j", "requester")
        after = self.snapshot(
            "A has greatest rho but empty eligible victim set; B donates"
        )
        self.assert_transition(before, after, "b0", "j", clean=1)
        self.assertEqual(after["open_transactions"], ["a0", "a1"])
        self.assertEqual(self.count(after, "light"), 4)
        self.assertEqual(self.count(after, "weighted2"), 3)
        self.query("j")

    def test_04_clean_lru_is_foreground_order_and_status_does_not_touch(self):
        for i in range(8):
            self.create(f"s{i}")
        self.query("s0")  # Oldest allocation becomes most recently accessed.
        self.wait_q()
        before = self.snapshot("s0 touched; status polling did not change LRU")
        self.create("next")
        after = self.snapshot("oldest remaining clean state s1 was selected")
        self.assert_transition(before, after, "s1", "next", clean=1)
        self.assertIn("s0", after["resident"])

    def test_05_backed_clean_precedes_dirty_and_failed_writeback_frees_nothing(self):
        self.create("source")
        self.client.commit(
            self.name("source"), self.document_ids, lease=self.hold("source")
        )
        original_hash = self.export_hash("source", "baseline")
        for i in range(1, 8):
            self.create(f"c{i}", source="source")
        # All eight have mutable nonzero state and no CPU backing. First spill
        # writes the oldest clone, c1, to the one-rank 80 MiB budget.
        self.wait_q()
        before = self.snapshot("all eight states dirty")
        self.create("temporary", source="source")
        first = self.snapshot("dirty c1 written back before its slot was reused")
        self.assert_transition(before, first, "c1", "temporary", writebacks=1)
        self.assertEqual(first["policy"]["cpu_state_bytes"], STATE_BYTES)
        self.close("temporary")
        self.query("c1")
        self.assertEqual(self.export_hash("c1", "first-restore"), original_hash)
        # c1 now has current backing and is newest, while c2..c7 are older dirty.
        time.sleep(RUNTIME["min_residency_seconds"] + 0.1)
        before = self.snapshot("newest c1 is clean; all older residents dirty")
        self.create("clean-replacement", source="source")
        clean = self.snapshot("clean c1 preferred over older dirty c2")
        self.assert_transition(before, clean, "c1", "clean-replacement", clean=1)
        # Among dirty candidates, an actual foreground hit on c2 must move it
        # behind c3 in LRU order.
        self.query("c2")
        self.wait_q()
        before = self.snapshot("dirty c2 refreshed; c3 is oldest")
        self.create("dirty-replacement", source="source")
        dirty = self.snapshot("exactly one dirty slot returned after writeback")
        self.assert_transition(before, dirty, "c3", "dirty-replacement", writebacks=1)
        self.assertEqual(dirty["policy"]["cpu_state_bytes"], 2 * STATE_BYTES)
        self.wait_q()
        before = self.snapshot("CPU payload full; all resident states dirty")
        with self.assertRaisesRegex(
            MemTClientError, "CPU MemT state capacity exhausted"
        ):
            self.client.create_session(
                self.name("must-fail"),
                tenant_id="solo",
                source=self.name("source"),
                source_lease=self.hold("source"),
            )
        failed = self.snapshot(
            "failed writeback changed neither residency nor free-slot accounting"
        )
        self.assertEqual(failed["resident"], before["resident"])
        self.assertEqual(failed["policy"]["free_slots"], 0)
        self.assertEqual(self.writeback(failed), self.writeback(before))
        self.assertEqual(
            self.counter(failed, "evictions"), self.counter(before, "evictions")
        )
        self.assertEqual(failed["policy"]["cpu_state_bytes"], 2 * STATE_BYTES)
        # Recover each displaced state through ordinary /generate and snapshot.
        self.close("dirty-replacement")
        self.query("c3")
        self.assertEqual(self.export_hash("c3", "dirty-restore"), original_hash)
        self.close("clean-replacement")
        self.query("c1")
        self.assertEqual(self.export_hash("c1", "clean-restore"), original_hash)
        self.case["state_sha256"] = original_hash

    def test_06_at_guarantee_replaces_own_session_without_cross_tenant_churn(self):
        for i in range(6):
            self.create(f"other{i}", "other")
        self.create("own0", "self")
        self.create("own1", "self")
        self.wait_q()
        before = self.snapshot("requester already at b=2; neighbor has spare share")
        self.assertEqual(before["policy"]["tenants"]["self"]["guarantee"], 2)
        self.create("own2", "self")
        after = self.snapshot("own LRU replaced; neighbor's six states unchanged")
        self.assert_transition(before, after, "own0", "own2", clean=1)
        self.assertEqual([self.count(after, t) for t in ("other", "self")], [6, 2])
        self.query("own2")

    def test_07_donor_floor_queues_then_release_resumes_exact_allocation(self):
        for i in range(3):
            self.create(f"blocked{i}", "blocked")
            self.begin(f"blocked{i}")
        self.create("floor", "protected")
        self.create("j", "requester2")
        self.wait_q()
        before = self.snapshot(
            "three transactions pin six slots, protected owns its one-slot floor"
        )
        future = self.submit(self.begin, "j", "need-candidate")
        time.sleep(0.25)
        waiting = self.observe_queue(
            "floor", "J below positive floor but no legal donor; queued"
        )
        self.assertFalse(future.done())
        self.assertEqual(waiting["queued"], 1)
        self.assertEqual(waiting["tenants"]["requester2"]["guarantee"], 2)
        self.assertEqual(waiting["tenants"]["requester2"]["occupied"], 1)
        self.assertEqual(waiting["tenants"]["protected"]["guarantee"], 1)
        self.assertEqual(waiting["tenants"]["protected"]["occupied"], 1)
        self.assertEqual(
            waiting["transfers"]["writeback_bytes"], self.writeback(before)
        )
        self.assertEqual(
            waiting["counters"].get("evictions", 0), self.counter(before, "evictions")
        )
        self.abort("blocked0")
        future.result(timeout=12)
        after = self.snapshot(
            "abort returned exactly one candidate slot; queued J admitted"
        )
        self.assertEqual(after["resident"], before["resident"])
        self.assertEqual(
            [self.count(after, t) for t in ("blocked", "protected", "requester2")],
            [5, 1, 2],
        )
        self.assertEqual(after["policy"]["free_slots"], 0)
        self.assertEqual(after["policy"]["queued"], 0)
        self.assertEqual(
            self.counter(after, "evictions"), self.counter(before, "evictions")
        )

    def test_08_q_wait_resumes_on_timer_without_any_release_or_new_traffic(self):
        first_created = time.monotonic()
        for i in range(8):
            self.create(f"s{i}")
        before = self.snapshot("all states younger than Q")
        submitted = time.monotonic()
        self.assertLess(
            submitted - first_created, 1.5, "Fixture too slow to establish Q protection"
        )
        future = self.submit(self.create, "waiting")
        time.sleep(0.15)
        waiting = self.observe_queue("s7", "no eligible own session yet")
        self.assertFalse(future.done())
        self.assertEqual(waiting["queued"], 1)
        self.assertEqual(waiting["free_slots"], 0)
        # No control request, release, abort or polling until this completes.
        future.result(timeout=8)
        after = self.snapshot("Q timer alone made oldest own state eligible")
        self.assert_transition(before, after, "s0", "waiting", clean=1)
        self.assertEqual(after["policy"]["queued"], 0)
        self.case["q_timer_observed_seconds"] = time.monotonic() - submitted

    def test_09_real_h_stale_precedes_active_and_free_slot_precedes_stale(self):
        for i in range(6):
            self.create(f"active{i}", "active")
        self.create("stale", "stale")
        self.client.commit(
            self.name("stale"), self.document_ids, lease=self.hold("stale")
        )
        original_hash = self.export_hash("stale", "before-h")
        deadline = time.monotonic() + RUNTIME["active_window_seconds"] + 1
        self.snapshot("stale tenant initially active; one free slot")
        # Real monotonic time. Status requests repeatedly observe the stale
        # tenant; only the other tenant gets foreground queries.
        while True:
            for i in range(6):
                self.query(f"active{i}")
            remaining = deadline - time.monotonic()
            self.control("stale", "status")
            print(
                json.dumps({"waiting_real_H_seconds": round(max(0, remaining), 1)}),
                flush=True,
            )
            if remaining <= 0:
                break
            time.sleep(min(30, remaining))
        before = self.snapshot("real H=300 expired despite repeated stale status calls")
        self.assertEqual(before["policy"]["tenants"]["stale"]["demand"], 0)
        self.assertEqual(before["policy"]["tenants"]["stale"]["share"], 0)
        self.assertEqual(before["policy"]["free_slots"], 1)
        self.create("uses-free", "active")
        free = self.snapshot("free slot used before touching eligible stale state")
        self.assertIn("stale", free["resident"])
        self.assertEqual(
            self.counter(free, "evictions"), self.counter(before, "evictions")
        )
        self.assertEqual(self.writeback(free), self.writeback(before))
        self.assertEqual(free["policy"]["free_slots"], 0)
        self.create("reclaims-stale", "active")
        after = self.snapshot(
            "stale dirty state reclaimed before older active clean states"
        )
        self.assert_transition(free, after, "stale", "reclaims-stale", writebacks=1)
        self.close("reclaims-stale")
        self.query("stale")
        self.assertEqual(self.export_hash("stale", "after-h-restore"), original_hash)
        self.case["state_sha256"] = original_hash
        self.case["real_h_seconds"] = RUNTIME["active_window_seconds"]


def start_server(args, run):
    gpu_lines = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).splitlines()
    free = [
        line.split(",")[0].strip()
        for line in gpu_lines
        if int(line.split(",")[1]) < 100
    ]
    if not free:
        raise RuntimeError(
            "An empty GPU is required; existing jobs will not be stopped"
        )
    tp_size = min(2, len(free))
    with socket.socket() as check:
        check.bind(("127.0.0.1", args.port))
    state = (run / "state").resolve()
    state.mkdir()
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": ",".join(free[:tp_size]),
        "OMP_NUM_THREADS": "4",
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    command = [
        sys.executable,
        "-m",
        "memt_sglang.launch",
        "--model-path",
        args.model,
        "--port",
        str(args.port),
        "--tp-size",
        str(tp_size),
        "--ep-size",
        "1",
        "--dp-size",
        "1",
        "--state-directory",
        str(state),
        "--max-sessions-per-rank",
        "4",
        "--max-inflight-commits-per-rank",
        "4",
        "--max-cpu-state-bytes",
        str(2 * STATE_BYTES),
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
        ".85" if tp_size == 1 else ".60",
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
        json.dumps({"memt_runtime": RUNTIME}),
    ]
    log = (run / "server.log").open("w")
    server = subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
    )
    return server, log, command, free[:tp_size], state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/home/zh/models/MemT-1.0-Nano")
    parser.add_argument("--port", type=int, default=31019)
    args = parser.parse_args()
    run = (
        Path(__file__).resolve().parent
        / "results"
        / (
            datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
            + "-skeleton"
        )
    )
    run.mkdir(parents=True)
    info = {"runtime": RUNTIME, "cases": [], "ok": False, "run": str(run)}
    server = log = None
    try:
        server, log, command, gpus, state = start_server(args, run)
        info.update(command=command, gpu_uuids=gpus, server_pid=server.pid)
        print(
            json.dumps({"run": str(run), "server_pid": server.pid, "gpus": gpus}),
            flush=True,
        )
        base = f"http://127.0.0.1:{args.port}"
        client = NativeClient(base, timeout=3)
        deadline = time.monotonic() + 600
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"Server exited {server.returncode}")
            try:
                capabilities = client.capabilities(refresh=True)
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Readiness timed out")
                time.sleep(1)
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
        SkeletonAcceptance.base = base
        SkeletonAcceptance.state_directory = state
        SkeletonAcceptance.encoding = capabilities["memory_encoding"]
        SkeletonAcceptance.document_ids = tokenizer.encode(
            "Remember the project code ORCHID 472 and the blue notebook. " * 4
        ).ids
        SkeletonAcceptance.query_ids = tokenizer.encode("Repeat the project code.").ids
        SkeletonAcceptance.cases = info["cases"]
        print("server_ready; running nine skeleton acceptance scenarios", flush=True)
        output = io.StringIO()
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(SkeletonAcceptance)
        result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
        (run / "tests.log").write_text(output.getvalue(), encoding="utf8")
        failed = {
            test.id().split(".")[-1]: text
            for test, text in result.failures + result.errors
        }
        for case in info["cases"]:
            case["ok"] = case["test"] not in failed
            if case["test"] in failed:
                case["error"] = failed[case["test"]]
        info.update(
            ok=result.wasSuccessful(), tests_run=result.testsRun, failures=failed
        )
        print(output.getvalue(), flush=True)
    except BaseException:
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
        info["cleanup_server_returncode"] = (
            None if server is None else server.returncode
        )
        (run / "skeleton_result.json").write_text(
            json.dumps(info, indent=2), encoding="utf8"
        )
        print(
            json.dumps(
                {
                    "ok": info["ok"],
                    "tests_run": info.get("tests_run"),
                    "result": str(run / "skeleton_result.json"),
                }
            ),
            flush=True,
        )
    return 0 if info["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
