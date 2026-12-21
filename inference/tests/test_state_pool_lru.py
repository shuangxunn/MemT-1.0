"""CPU backing and residency regressions under the shared published/candidate pool."""

import asyncio
import unittest
from unittest.mock import patch

from memt_sglang.protocol import (
    CapacityError,
    MemoryRequest,
    SessionError,
    TransactionStatus,
)
from memt_sglang.runtime.config import RuntimeConfig
from memt_sglang.runtime.fairness import SlotWait
from memt_sglang.runtime.service import SessionService
from memt_sglang.runtime.state import StatePool
from memt_sglang.runtime.worker_sessions import WorkerSessions


class Clock:
    def __init__(self):
        self.time = 1000.0

    def __call__(self):
        return self.time

    def advance(self, seconds=3):
        self.time += seconds


def make_sessions(*, published=1, commits=1, cpu=64, **config):
    clock = Clock()
    pool = StatePool(
        {0: (2,)},
        max_sessions_per_rank=published,
        max_inflight_commits_per_rank=commits,
        max_cpu_state_bytes=cpu,
        device="cpu",
    )
    sessions = WorkerSessions(pool, RuntimeConfig(**config), clock=clock)
    return sessions, pool, clock


def fill(pool, session, value):
    pool.storage[0][pool.sessions[session]].fill_(value)
    pool.mark_dirty(session)


def value(pool, session):
    if session in pool.sessions:
        return pool.storage[0][pool.sessions[session]][0].item()
    if session in pool.cpu_sessions:
        return pool.cpu_sessions[session][0][0].item()
    return 0.0


class TestSessionSpilling(unittest.TestCase):
    def test_default_cpu_budget_and_shared_capacity(self):
        pool = StatePool(
            {0: (2,)},
            max_sessions_per_rank=3,
            max_inflight_commits_per_rank=1,
            device="cpu",
        )
        self.assertEqual(pool.session_bytes, 8)
        self.assertEqual(pool.max_cpu_state_bytes, 16 * 3 * 8)
        for n in range(4):
            pool.ensure(str(n))
        self.assertEqual(pool.free_slots, 0)

    def test_lru_restoration_and_status_is_observation(self):
        s, pool, clock = make_sessions()
        s.create("a")
        fill(pool, "a", 11)
        s.create("b")
        fill(pool, "b", 22)
        before = dict(s.last_used)
        s.status("a")
        self.assertEqual(before, s.last_used)
        clock.advance()
        s.create("c")
        self.assertNotIn("a", pool.sessions)
        self.assertEqual(value(pool, "a"), 11)
        clock.advance()
        s.ensure_resident("a")
        self.assertEqual(value(pool, "a"), 11)
        self.assertEqual(value(pool, "b"), 22)

    def test_swap_at_cpu_cap_and_redundant_backing_reclamation(self):
        s, pool, clock = make_sessions(cpu=8)
        s.create("a")
        fill(pool, "a", 11)
        s.create("b")
        fill(pool, "b", 22)
        clock.advance()
        s.create("c")
        fill(pool, "c", 33)
        clock.advance()
        s.ensure_resident("a")
        self.assertEqual(pool.cpu_state_bytes, 8)
        self.assertEqual([value(pool, x) for x in ("a", "b", "c")], [11, 22, 33])
        # Restore has a valid backing; clean eviction does not rewrite it.
        clock.advance()
        s.ensure_resident("b")
        self.assertLessEqual(pool.cpu_state_bytes, 8)

    def test_clean_before_dirty_and_initial_zero_needs_no_cpu_payload(self):
        s, pool, clock = make_sessions(cpu=0)
        s.create("dirty")
        fill(pool, "dirty", 7)
        s.create("zero")
        clock.advance()
        s.create("new")
        self.assertIn("dirty", pool.sessions)
        self.assertNotIn("zero", pool.sessions)
        self.assertEqual(pool.cpu_state_bytes, 0)
        self.assertEqual(pool.metrics["clean_evictions"], 1)
        clock.advance()
        s.ensure_resident("zero")
        self.assertEqual(value(pool, "zero"), 0)

    def test_open_transactions_and_requests_are_pinned(self):
        s, pool, clock = make_sessions()
        s.create("a")
        s.begin("a", "tx")
        clock.advance()
        with self.assertRaises(SlotWait):
            s.create("b")
        self.assertEqual(pool.free_slots, 0)
        s.abort("a", "tx")
        s.create("b")
        a = MemoryRequest("a", "query", "one")
        b = MemoryRequest("b", "query", "two")
        s.prepare(a.rid)
        s.prepare(b.rid)
        clock.advance()
        with self.assertRaises(SlotWait):
            s.create("c")
        self.assertEqual(len(s.requests), 2)
        s.fence("a")
        s.create("c")
        self.assertIn("c", pool.sessions)

    def test_q_prevents_early_eviction(self):
        s, pool, clock = make_sessions()
        s.create("a")
        s.create("b")
        clock.advance(1.999)
        with self.assertRaises(SlotWait):
            s.create("c")
        clock.advance(0.001)
        s.create("c")

    def test_begin_preflights_working_set_without_pinning(self):
        s, pool, clock = make_sessions()
        s.create("a")
        fill(pool, "a", 9)
        s.create("b")
        clock.advance()
        s.create("c")
        s.prepare(MemoryRequest("b", "query", "busy").rid)
        clock.advance()
        before = dict(pool.sessions)
        with self.assertRaises(SlotWait):
            s.begin("a", "tx")
        self.assertEqual(pool.sessions, before)
        self.assertNotIn("a", s.transactions)

    def test_publish_invalidates_backup_and_abort_preserves_published(self):
        s, pool, clock = make_sessions()
        s.create("a")
        fill(pool, "a", 12)
        pool.spill("a")
        pool.restore("a")
        self.assertTrue(pool.is_clean("a"))
        s.begin("a", "tx")
        pool.storage[0][s.transactions["a"].slot].fill_(41)
        s.publish("a", "tx")
        self.assertFalse(pool.is_clean("a"))
        self.assertEqual(value(pool, "a"), 41)
        s.begin("a", "tx2")
        pool.storage[0][s.transactions["a"].slot].fill_(99)
        s.abort("a", "tx2")
        self.assertEqual(value(pool, "a"), 41)
        self.assertEqual(pool.free_slots, 1)

    def test_clone_from_cpu_and_tenant_inheritance(self):
        s, pool, clock = make_sessions()
        s.create("source", tenant_id="alice")
        fill(pool, "source", 17)
        pool.spill("source")
        s.create("clone", source="source")
        self.assertEqual(s.tenants["clone"], "alice")
        self.assertEqual(value(pool, "source"), 17)
        self.assertEqual(value(pool, "clone"), 17)
        with self.assertRaises(SessionError):
            s.create("wrong", source="source", tenant_id="bob")
        self.assertNotIn("wrong", pool.sessions)

    def test_failed_upload_rolls_back_all_state_and_accounting(self):
        s, pool, clock = make_sessions()
        s.create("a")
        fill(pool, "a", 13)
        s.create("b")
        fill(pool, "b", 29)
        pool.spill("a")
        s.create("c")
        clock.advance()
        original = pool._upload
        called = 0

        def fail_once(slot, state):
            nonlocal called
            called += 1
            original(slot, state)
            if called == 1:
                raise RuntimeError("injected transfer failure")

        before = dict(pool.sessions)
        with patch.object(pool, "_upload", side_effect=fail_once):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                pool.swap("a", "b")
        self.assertEqual(pool.sessions, before)
        self.assertEqual(value(pool, "a"), 13)
        self.assertEqual(value(pool, "b"), 29)
        self.assertFalse(pool.transferring)

    def test_cpu_exhaustion_does_not_destroy_state(self):
        s, pool, clock = make_sessions(cpu=0)
        for x in ("a", "b"):
            s.create(x)
            fill(pool, x, 42)
        clock.advance()
        with self.assertRaises(CapacityError):
            s.create("c")
        self.assertEqual(set(pool.sessions), {"a", "b"})
        self.assertEqual(value(pool, "a"), 42)
        s.reset("a")
        self.assertEqual(value(pool, "a"), 0)
        s.reset("a", close=True)
        s.reset("a", close=True)
        self.assertNotIn("a", s.tenants)
        self.assertEqual(pool.free_slots, 1)

    def test_peer_transfer_failure_rolls_back_before_mapping_commit(self):
        s, pool, clock = make_sessions()
        s.create("a")
        fill(pool, "a", 13)
        s.create("b")
        fill(pool, "b", 29)
        pool.spill("a")
        s.create("c")
        before = dict(pool.sessions)
        calls = []

        def agree(error):
            calls.append(error)
            if len(calls) == 2:
                raise RuntimeError("peer upload failed")

        pool.agree = agree
        with self.assertRaisesRegex(RuntimeError, "peer upload"):
            pool.swap("a", "b")
        self.assertEqual(pool.sessions, before)
        self.assertEqual(value(pool, "a"), 13)
        self.assertEqual(value(pool, "b"), 29)
        self.assertEqual(len(calls), 3)
        self.assertFalse(pool.transferring)

    def test_runtime_defaults_and_validation(self):
        config = RuntimeConfig.from_hf_config(
            {
                "memt_runtime": {
                    "max_sessions_per_rank": 2,
                    "max_inflight_commits_per_rank": 1,
                    "min_kv_tokens": 1,
                }
            }
        )
        self.assertEqual(
            (
                config.fairness_alpha,
                config.active_window_seconds,
                config.min_residency_seconds,
            ),
            (0.5, 300, 2),
        )
        for options in (
            {"fairness_alpha": 0},
            {"fairness_alpha": 1.1},
            {"tenant_weights": {"x": -1}},
            {"active_window_seconds": float("inf")},
        ):
            with self.assertRaises(ValueError):
                RuntimeConfig(**options)


class TestService(unittest.IsolatedAsyncioTestCase):
    def service(self, channel):
        return SessionService(
            lambda: channel,
            {
                "memt_runtime": {
                    "max_sessions_per_rank": 1,
                    "max_inflight_commits_per_rank": 1,
                    "min_kv_tokens": 1,
                },
                "max_prefill_tokens": 16,
                "chunk_tokens": 8,
            },
            dp_size=2,
        )

    async def test_create_fallback_and_tenant_propagation(self):
        calls = []

        class Channel:
            async def call(self, rank, action, **payload):
                calls.append((rank, action, payload))
                if rank == 0:
                    raise CapacityError("CPU MemT state capacity exhausted")
                return {"status": TransactionStatus.IDLE}

        service = self.service(Channel())
        await service.control(
            {"action": "create", "session": "a", "tenant_id": "alice"}
        )
        self.assertEqual([x[0] for x in calls], [0, 1])
        self.assertEqual(service.sessions["a"].tenant_id, "alice")
        self.assertTrue(all(x[2]["tenant_id"] == "alice" for x in calls))

    async def test_waiting_create_does_not_hold_global_lock(self):
        started = asyncio.Event()
        release = asyncio.Event()

        class Channel:
            async def call(self, rank, action, **payload):
                if payload["session"] == "waiting":
                    started.set()
                    await release.wait()
                return {"status": TransactionStatus.IDLE}

        service = self.service(Channel())
        pending = asyncio.create_task(
            service.control({"action": "create", "session": "waiting"})
        )
        await started.wait()
        await asyncio.wait_for(
            service.control({"action": "create", "session": "other"}), 1
        )
        self.assertEqual(service.sessions["other"].tenant_id, "default")
        release.set()
        await pending


if __name__ == "__main__":
    unittest.main()
