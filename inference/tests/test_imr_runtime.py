"""Storage, transaction and real control-envelope regressions on CPU tensors."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from test_imr_policy import Clock

from memt_sglang.protocol import CapacityError, MemoryRequest
from memt_sglang.runtime.config import RuntimeConfig
from memt_sglang.runtime.fairness import SlotWait
from memt_sglang.runtime.mem_admission import (
    MemAdmission,
    execute_control,
    needs_admission,
)
from memt_sglang.runtime.state import StatePool
from memt_sglang.runtime.worker_sessions import WorkerSessions


def system(*, published=1, commits=1, cpu=256, **options):
    config = RuntimeConfig(
        max_sessions_per_rank=published,
        max_inflight_commits_per_rank=commits,
        max_cpu_state_bytes=cpu,
        **options,
    )
    pool = StatePool(
        {0: (2,), 1: (2,)},
        max_sessions_per_rank=published,
        max_inflight_commits_per_rank=commits,
        max_cpu_state_bytes=cpu,
        device="cpu",
    )
    clock = Clock()
    s = WorkerSessions(pool, config, clock=clock)
    runtime = SimpleNamespace(worker_sessions=s, kv_sessions=set())
    model = SimpleNamespace(memt_runtime=runtime)
    scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(model_runner=SimpleNamespace(model=model)),
        ps=SimpleNamespace(dp_rank=0),
    )
    return s, pool, clock, MemAdmission(scheduler)


def fill(pool, session, number):
    for tensor in pool.storage.values():
        tensor[pool.sessions[session]].fill_(number)
    pool.mark_dirty(session)


def assert_value(case, pool, session, number):
    tensors = (
        {
            layer: tensor[pool.sessions[session]]
            for layer, tensor in pool.storage.items()
        }
        if session in pool.sessions
        else pool.cpu_sessions[session]
    )
    for tensor in tensors.values():
        case.assertTrue(torch.equal(tensor, torch.full_like(tensor, number)))


def query(session, nonce="query"):
    return MemoryRequest(session, "query", nonce).rid


class StorageTests(unittest.TestCase):
    def test_default_backing_budget_and_resident_oversubscription(self):
        s, p, _, _ = system()
        self.assertEqual(p.capacity, 2)
        for name in ("a", "b", "c"):
            s.create(name)
        self.assertEqual(len(s.tenants), 3)
        self.assertEqual(len(p.sessions), 2)

    def test_dirty_swap_at_full_cpu_budget_preserves_all_values(self):
        s, p, _, _ = system(cpu=16)
        for i, name in enumerate(("a", "b", "c"), 1):
            s.create(name)
            fill(p, name, i)
        self.assertEqual(p.cpu_state_bytes, 16)
        s.ensure_resident("a")
        for i, name in enumerate(("a", "b", "c"), 1):
            assert_value(self, p, name, i)
        self.assertLessEqual(p.cpu_state_bytes, 16)

    def test_failed_restore_rolls_back_victim_mapping_and_tensor(self):
        s, p, _, _ = system(cpu=16)
        for i, name in enumerate(("a", "b", "c"), 1):
            s.create(name)
            fill(p, name, i)
        before = dict(p.sessions)
        original = p._upload
        calls = 0

        def upload(slot, state):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("injected upload failure")
            return original(slot, state)

        with (
            patch.object(p, "_upload", side_effect=upload),
            self.assertRaises(RuntimeError),
        ):
            s.ensure_resident("a")
        self.assertEqual(before, p.sessions)
        self.assertFalse(p.transferring)
        for i, name in enumerate(("a", "b", "c"), 1):
            assert_value(self, p, name, i)

    def test_cpu_exhaustion_preserves_dirty_state(self):
        s, p, _, _ = system(cpu=0)
        s.create("a")
        s.create("b")
        fill(p, "a", 1)
        fill(p, "b", 2)
        with self.assertRaises(CapacityError):
            s.create("c")
        assert_value(self, p, "a", 1)
        assert_value(self, p, "b", 2)

    def test_clone_from_cpu_and_tenant_inheritance(self):
        s, p, _, _ = system()
        s.create("a", tenant_id="A")
        fill(p, "a", 9)
        p.spill("a")
        s.create("clone", source="a")
        self.assertEqual(s.tenants["clone"], "A")
        assert_value(self, p, "clone", 9)


class SharedTransactionCapacityTests(unittest.TestCase):
    def test_shared_slots_allow_more_transactions_than_legacy_commit_setting(self):
        for published, commits in ((5, 1), (4, 2)):
            with self.subTest(published=published, commits=commits):
                s, p, _, q = system(published=published, commits=commits)
                for i, name in enumerate(("a", "b", "c"), 1):
                    s.create(name, tenant_id=name)
                    fill(p, name, i)
                    q.enqueue(
                        None,
                        dict(id=name, action="begin", session=name, transaction=name),
                    )
                    replies = q.drain(lambda env: execute_control(q.scheduler, env))
                    self.assertEqual(len(replies), 1)
                    self.assertTrue(replies[0][1]["ok"], replies)
                self.assertEqual(p.capacity, 6)
                self.assertEqual(len(s.transactions), 3)
                self.assertGreater(len(s.transactions), commits)
                self.assertFalse(q.pending)
                self.assertEqual(p.free_slots, 0)
                self.assertEqual(s.fairness.counts(), {"a": 2, "b": 2, "c": 2})
                all_slots = [
                    *p.sessions.values(),
                    *(tx.slot for tx in s.transactions.values()),
                ]
                self.assertEqual(len(set(all_slots)), 6)

                for i, name in enumerate(("a", "b", "c"), 1):
                    rid = MemoryRequest(name, "commit", name, length=1).rid
                    s.prepare(rid, transaction=name)
                    for tensor in p.storage.values():
                        self.assertTrue(
                            torch.equal(
                                tensor[s.transactions[name].slot],
                                torch.full_like(tensor[0], i),
                            )
                        )
                        tensor[s.transactions[name].slot].fill_(i + 10)
                    s.advance(rid, 1)
                    s.fence(name, rid)
                s.publish("a", "a")
                s.abort("b", "b")
                s.publish("c", "c")
                self.assertFalse(s.transactions)
                self.assertEqual(p.free_slots, 3)
                for name, expected in (("a", 11), ("b", 2), ("c", 13)):
                    assert_value(self, p, name, expected)

    def test_full_pool_queues_cold_begin_then_release_restores_complete_working_set(
        self,
    ):
        s, p, _, q = system(published=3, commits=1)
        for i, name in enumerate(("a", "b", "c"), 1):
            s.create(name, tenant_id=name)
            fill(p, name, i)
        s.begin("a", "a")
        s.begin("b", "b")
        self.assertEqual(len(s.transactions), 2)
        self.assertNotIn("c", p.sessions)
        assert_value(self, p, "c", 3)
        before = dict(p.sessions)
        q.enqueue(None, dict(id="cold", action="begin", session="c", transaction="c"))
        replies = q.drain(lambda env: execute_control(q.scheduler, env))
        self.assertFalse(replies)
        self.assertIn("cold", q.pending)
        self.assertIn("slots_locked", q.pending["cold"]["blocked_reason"])
        self.assertEqual(p.sessions, before)
        self.assertNotIn("c", s.transactions)
        self.assertEqual(s.fairness.summary("c")["samples"], 0)
        s.abort("a", "a")
        replies = q.drain(lambda env: execute_control(q.scheduler, env))
        self.assertEqual(len(replies), 1)
        self.assertTrue(replies[0][1]["ok"], replies)
        self.assertFalse(q.pending)
        self.assertEqual(set(s.transactions), {"b", "c"})
        self.assertEqual(p.free_slots, 0)
        self.assertEqual(s.fairness.summary("c")["samples"], 1)
        assert_value(self, p, "c", 3)


class CleaningTests(unittest.TestCase):
    def test_preclean_retains_gpu_then_clean_eviction_has_no_second_copy(self):
        s, p, _, _ = system()
        s.create("a")
        fill(p, "a", 7)
        self.assertTrue(p.start_clean("a"))
        self.assertIn("a", p.sessions)
        self.assertFalse(p.is_clean("a"))
        self.assertEqual(p.reserved_clean_bytes, 16)
        p.poll_cleaning()
        self.assertTrue(p.is_clean("a"))
        with patch.object(p, "_host", side_effect=AssertionError("duplicate D2H")):
            p.spill("a")
            p.restore("a")
        assert_value(self, p, "a", 7)
        self.assertEqual(p.metrics["writeback_bytes"], 16)

    def test_eviction_waits_for_existing_clean_task(self):
        s, p, _, _ = system()
        s.create("a")
        fill(p, "a", 7)
        p.start_clean("a")
        p.spill("a")
        self.assertFalse(p.cleaning)
        self.assertEqual(p.metrics["foreground_clean_waits"], 1)
        assert_value(self, p, "a", 7)

    def test_stale_version_never_becomes_clean(self):
        s, p, _, _ = system()
        s.create("a")
        fill(p, "a", 7)
        p.start_clean("a")
        p.versions["a"] += 1  # fault injection: a stale completion
        p.poll_cleaning()
        self.assertFalse(p.is_clean("a"))
        self.assertNotIn("a", p.cpu_sessions)
        self.assertEqual(p.metrics["background_invalidated"], 1)

    def test_clean_budget_and_peer_failure_leave_dirty_authority_on_gpu(self):
        s, p, _, _ = system(cpu=16)
        s.create("a")
        s.create("b")
        fill(p, "a", 7)
        fill(p, "b", 8)
        p.start_clean("a")
        self.assertFalse(p.start_clean("b"))
        p.poll_cleaning()
        p.mark_dirty("a")
        p.reconcile = lambda v: [v, "peer allocation failed"] if v is None else [v, v]
        self.assertFalse(p.start_clean("a"))
        self.assertFalse(p.cleaning)
        self.assertFalse(p.is_clean("a"))
        assert_value(self, p, "a", 7)

    def test_publish_waits_for_old_version_then_invalidates_backup(self):
        s, p, _, _ = system()
        s.create("a")
        fill(p, "a", 7)
        p.start_clean("a")
        s.begin("a", "tx")
        for tensor in p.storage.values():
            tensor[s.transactions["a"].slot].fill_(8)
        s.publish("a", "tx")
        self.assertFalse(p.cleaning)
        self.assertFalse(p.is_clean("a"))
        assert_value(self, p, "a", 8)

    def test_peer_completion_failure_does_not_publish_local_backup(self):
        s, p, _, _ = system()
        s.create("a")
        fill(p, "a", 7)
        p.start_clean("a")

        def reconcile(value):
            if isinstance(value, tuple):
                return [value, (True, "peer DMA failed")]
            return [value, value]

        p.reconcile = reconcile
        p.poll_cleaning()
        self.assertFalse(p.cleaning)
        self.assertFalse(p.is_clean("a"))
        self.assertEqual(p.metrics["background_failures"], 1)
        assert_value(self, p, "a", 7)

    def test_local_event_error_survives_waiting_for_peer_completion(self):
        s, p, _, _ = system()
        s.create("a")
        fill(p, "a", 7)
        p.start_clean("a")

        class Event:
            calls = 0

            def query(self):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("local event failed once")
                return True

        polls = 0

        def reconcile(value):
            nonlocal polls
            if isinstance(value, tuple):
                polls += 1
                return [value, (polls > 1, None)]
            return [value, value]

        p.cleaning["a"].event = Event()
        p.reconcile = reconcile
        p.poll_cleaning()
        self.assertIn("a", p.cleaning)
        p.poll_cleaning()
        self.assertFalse(p.cleaning)
        self.assertFalse(p.is_clean("a"))
        self.assertEqual(p.metrics["background_failures"], 1)
        assert_value(self, p, "a", 7)


class AdmissionTests(unittest.TestCase):
    def test_commit_bypasses_blocked_head_and_releases_transaction(self):
        s, p, clock, q = system()
        s.create("cold", tenant_id="C")
        s.create("a", tenant_id="A")
        s.begin("a", "tx")
        env = dict(
            id="cold", action="prepare", session="cold", request_id=query("cold")
        )
        q.enqueue(None, env)

        def execute(env):
            return execute_control(q.scheduler, env)

        self.assertEqual(q.drain(execute), [])
        before = s.fairness.summary("A")["samples"]
        rid = MemoryRequest("a", "commit", "commit", length=1).rid
        commit = dict(
            id="commit", action="prepare", session="a", request_id=rid, transaction="tx"
        )
        self.assertFalse(needs_admission(commit, s))
        self.assertTrue(execute(commit)["ok"])
        self.assertEqual(s.requests[rid].slot, s.transactions["a"].slot)
        self.assertEqual(s.fairness.summary("A")["samples"], before)
        s.advance(rid, 1)
        s.fence("a", rid)
        self.assertTrue(
            execute(dict(action="publish", session="a", transaction="tx"))["ok"]
        )
        clock.advance()
        self.assertEqual(len(q.drain(execute)), 1)
        self.assertTrue(s.has_active_request("cold"))
        self.assertFalse(q.pending)

    def test_two_slot_head_blocks_later_hot_query_without_partial_allocation(self):
        s, p, clock, q = system()
        for name in ("cold", "a", "b"):
            s.create(name)
        a, b = query("a", "old"), query("b", "old")
        s.prepare(a)
        s.prepare(b)
        head = dict(id="head", action="begin", session="cold", transaction="tx")
        q.enqueue(None, head)

        def execute(env):
            return execute_control(q.scheduler, env)

        self.assertEqual(q.drain(execute), [])
        s.fence("a", a)
        clock.advance()
        hot = dict(
            id="hot", action="prepare", session="a", request_id=query("a", "new")
        )
        q.enqueue(None, hot)
        self.assertEqual(q.drain(execute), [])
        self.assertFalse(s.has_active_request("a"))
        self.assertNotIn("cold", s.transactions)
        s.fence("b", b)
        q.drain(execute)
        self.assertIn("cold", s.transactions)
        self.assertIn("hot", q.pending)
        s.abort("cold", "tx")
        q.drain(execute)
        self.assertFalse(q.pending)

    def test_cancelled_ticket_never_allocates_or_samples(self):
        s, p, _, q = system()
        s.create("a")
        s.begin("a", "tx")
        env = dict(id="cancel", action="create", session="later", tenant_id="B")
        q.enqueue(None, env)
        q.cancel("cancel")
        s.abort("a", "tx")
        self.assertEqual(q.drain(lambda env: execute_control(q.scheduler, env)), [])
        self.assertNotIn("later", s.tenants)
        self.assertEqual(s.fairness.summary("B")["samples"], 0)

    def test_begin_retry_does_not_queue_or_sample_twice(self):
        s, _, _, _ = system()
        s.create("a")
        s.begin("a", "tx")
        before = s.fairness.summary("default")["samples"]
        self.assertFalse(
            needs_admission(dict(action="begin", session="a", transaction="tx"), s)
        )
        s.begin("a", "tx")
        self.assertEqual(before, s.fairness.summary("default")["samples"])

    def test_cancelling_blocked_head_unblocks_resident_query(self):
        s, _, clock, q = system(published=2)
        for name in ("a", "hot", "cold"):
            s.create(name)
        s.begin("a", "tx")
        q.enqueue(
            None, dict(id="head", action="begin", session="cold", transaction="wait")
        )
        clock.advance()
        q.enqueue(
            None,
            dict(id="hot", action="prepare", session="hot", request_id=query("hot")),
        )
        execute = q.control.dispatch

        def reply(env):
            try:
                return {"ok": True, "result": execute(env)}
            except SlotWait as error:
                return {"ok": False, "error_type": "SlotWait", "error": str(error)}

        self.assertEqual(q.drain(reply), [])
        q.cancel("head")
        q.drain(reply)
        self.assertTrue(s.has_active_request("hot"))
        self.assertFalse(q.pending)

    def test_admission_timings_are_nonnegative_and_partition_total(self):
        s, _, _, q = system()
        env = dict(id="create", action="create", session="a")
        q.enqueue(None, env)
        result = q.drain(lambda env: execute_control(q.scheduler, env))[0][1]
        m = result["result"]["mem_admission"]
        self.assertGreaterEqual(m["W_admit_seconds"], 0)
        self.assertAlmostEqual(
            m["O_seconds"],
            m["W_admit_seconds"] + m["T_wb_seconds"] + m["T_restore_seconds"],
        )
        self.assertEqual(len(m["tp_rank_timings"]), 1)


if __name__ == "__main__":
    unittest.main()
