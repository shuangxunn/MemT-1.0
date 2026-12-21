"""Tenant entitlement, time sharing, byte DRR and deferred control contracts."""

import json
import unittest
from collections import Counter
from types import SimpleNamespace

from test_state_pool_lru import fill, make_sessions

from memt_sglang.protocol import MemoryRequest
from memt_sglang.runtime.control import PREFIX, ControlChannel
from memt_sglang.runtime.mem_admission import MemAdmission, execute_control


class TestFairness(unittest.TestCase):
    def test_weighted_guarantees_demand_and_donor_floor(self):
        s, pool, clock = make_sessions(
            published=7, tenant_weights={"a": 3, "b": 1}, fairness_alpha=1
        )
        for n in range(7):
            s.create(f"a{n}", tenant_id="a")
        s.create("b0", tenant_id="b")
        clock.advance()
        s.create("b1", tenant_id="b")
        demand, shares, bounds = s.fairness.shares()
        self.assertEqual(demand, {"a": 7, "b": 2})
        self.assertEqual(shares, {"a": 0.75, "b": 0.25})
        self.assertEqual(bounds, {"a": 6, "b": 2})
        self.assertEqual(s.fairness.counts(), {"a": 6, "b": 2})
        s.create("b2", tenant_id="b")
        self.assertEqual(s.fairness.counts(), {"a": 6, "b": 2})
        self.assertIn("b0", pool.zero_sessions)

    def test_alpha_half_floor_and_candidate_charge(self):
        s, pool, clock = make_sessions(published=7)
        s.create("a", tenant_id="a")
        s.create("b", tenant_id="b")
        s.begin("a", "tx")
        demand, _, bounds = s.fairness.shares()
        self.assertEqual(demand, {"a": 2, "b": 1})
        self.assertEqual(bounds, {"a": 2, "b": 1})
        self.assertEqual(s.fairness.counts(), {"a": 2, "b": 1})
        self.assertEqual(pool.capacity, 8)

    def test_stale_tenant_reclaimed_without_refresh_from_status(self):
        s, pool, clock = make_sessions(published=3)
        for n in range(4):
            s.create(f"a{n}", tenant_id="a")
        clock.advance(299)
        for n in range(4):
            s.status(f"a{n}")
        clock.advance(2)
        s.create("b", tenant_id="b")
        demand, shares, _ = s.fairness.shares()
        self.assertNotIn("a", shares)
        self.assertEqual(demand, {"b": 1})
        self.assertIn("b", pool.sessions)

    def test_recent_demand_excludes_old_sessions_but_keeps_active_request(self):
        s, _, clock = make_sessions(published=3)
        s.create("a1", tenant_id="a")
        s.create("a2", tenant_id="a")
        s.prepare(MemoryRequest("a1", "query", "pinned").rid)
        clock.advance(301)
        s.create("a3", tenant_id="a")
        self.assertEqual(s.fairness.shares()[0], {"a": 2})
        s.fence("a1")
        self.assertEqual(s.fairness.shares()[0], {"a": 2})

    def test_sliding_slot_time_counts_candidates_and_clips_window(self):
        s, _, clock = make_sessions(active_window_seconds=15)
        s.create("a", tenant_id="a")
        clock.advance(10)
        s.begin("a", "tx")
        clock.advance(10)
        s.abort("a", "tx")
        self.assertEqual(s.fairness.slot_times()["a"], 25)
        self.assertEqual(s.fairness.counts()["a"], 1)

    def test_drr_long_run_matches_weights(self):
        s, _, _ = make_sessions(tenant_weights={"a": 3, "b": 1})
        s.fairness.pending = {"a": ("a", "a", False), "b": ("b", "b", False)}
        counts = Counter(s.fairness.restore_turn(["a", "b"]) for _ in range(400))
        self.assertEqual(counts, {"a": 300, "b": 100})

    def test_dp_groups_have_independent_capacity(self):
        s1, _, _ = make_sessions()
        s2, _, _ = make_sessions()
        s1.create("same", tenant_id="a")
        s2.create("same", tenant_id="b")
        self.assertEqual(s1.fairness.counts(), {"a": 1})
        self.assertEqual(s2.fairness.counts(), {"b": 1})


def queue_for(sessions):
    scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(
                model=SimpleNamespace(
                    memt_runtime=SimpleNamespace(worker_sessions=sessions)
                )
            )
        ),
        ps=SimpleNamespace(dp_rank=0),
    )
    return MemAdmission(scheduler), lambda e: execute_control(scheduler, e)


def enqueue(queue, action, session, ticket, **kwargs):
    env = {"id": ticket, "session": session, "action": action, **kwargs}
    queue.enqueue(SimpleNamespace(rid=ticket), env)


class TestAdmission(unittest.TestCase):
    def test_q_timer_progresses_without_new_ingress_and_zero_floor_rotates(self):
        s, pool, clock = make_sessions()
        s.create("a", tenant_id="a")
        s.create("b", tenant_id="b")
        queue, execute = queue_for(s)
        enqueue(queue, "create", "c", "ticket", tenant_id="c")
        self.assertEqual(queue.drain(execute), [])
        clock.advance(2)
        completed = queue.drain(execute)
        self.assertTrue(completed[0][1]["ok"])
        self.assertIn("c", pool.sessions)
        self.assertFalse(queue.pending)
        self.assertFalse(s.fairness.pending)

    def test_cancelled_create_never_appears_later(self):
        s, pool, clock = make_sessions()
        s.create("a")
        s.create("b")
        queue, execute = queue_for(s)
        enqueue(queue, "create", "c", "ticket")
        queue.drain(execute)
        queue.cancel("ticket")
        clock.advance()
        self.assertEqual(queue.drain(execute), [])
        self.assertNotIn("c", s.tenants)
        self.assertEqual(pool.free_slots, 0)

    def test_waiting_request_keeps_demand_after_h_and_runs_after_fence(self):
        s, pool, clock = make_sessions()
        s.create("a", tenant_id="a")
        s.begin("a", "tx")
        queue, execute = queue_for(s)
        enqueue(queue, "create", "b", "ticket", tenant_id="b")
        clock.advance(301)
        self.assertEqual(s.fairness.shares()[0], {"a": 2, "b": 1})
        self.assertEqual(queue.drain(execute), [])
        s.abort("a", "tx")
        self.assertTrue(queue.drain(execute)[0][1]["ok"])
        self.assertIn("b", pool.sessions)

    def test_least_normalized_slot_time_and_fifo(self):
        s, _, clock = make_sessions()
        s.create("a", tenant_id="a")
        clock.advance(10)
        queue, _ = queue_for(s)
        enqueue(queue, "create", "a2", "one", tenant_id="a")
        enqueue(queue, "create", "b", "two", tenant_id="b")
        enqueue(queue, "create", "b2", "three", tenant_id="b")
        self.assertEqual(s.fairness.order(queue.pending), ["two", "three", "one"])

    def test_queued_cpu_restores_are_bandwidth_scheduled_and_preserve_values(self):
        s, pool, clock = make_sessions()
        s.create("a", tenant_id="a")
        fill(pool, "a", 11)
        pool.spill("a")
        s.create("b", tenant_id="b")
        fill(pool, "b", 22)
        pool.spill("b")
        queue, execute = queue_for(s)
        for session in ("a", "b"):
            rid = MemoryRequest(session, "query", session).rid
            enqueue(queue, "prepare", session, session, request_id=rid)
        first = queue.drain(execute)
        self.assertEqual(len(first), 1)
        second = queue.drain(execute)
        self.assertEqual(len(second), 1)
        self.assertEqual(len(s.requests), 2)
        self.assertEqual(pool.metrics["restore_bytes"], 16)
        self.assertEqual(s.fairness.tenant_metrics["a"]["restore_bytes"], 8)
        self.assertEqual(s.fairness.tenant_metrics["b"]["writeback_bytes"], 8)

    def test_newly_required_restore_cannot_bypass_byte_drr(self):
        s, pool, clock = make_sessions()
        s.create("a", tenant_id="a")
        fill(pool, "a", 11)
        s.create("b", tenant_id="b")
        fill(pool, "b", 22)
        clock.advance()
        queue, execute = queue_for(s)
        enqueue(queue, "create", "c", "create", tenant_id="c")
        enqueue(
            queue,
            "prepare",
            "a",
            "query",
            request_id=MemoryRequest("a", "query", "one").rid,
        )
        first = queue.drain(execute)
        self.assertEqual(len(first), 1)
        self.assertNotIn("a", pool.sessions)
        self.assertEqual(pool.metrics["restore_bytes"], 0)
        self.assertIn("query", queue.pending)
        self.assertTrue(queue.drain(execute)[0][1]["ok"])
        self.assertEqual(pool.metrics["restore_bytes"], 8)

    def test_fence_cancels_only_the_addressed_pending_query(self):
        s, _, _ = make_sessions()
        s.create("a")
        queue, _ = queue_for(s)
        enqueue(queue, "prepare", "a", "q1", request_id="one")
        enqueue(queue, "prepare", "a", "q2", request_id="two")
        self.assertEqual(len(queue.cancel_session("a", "one")), 1)
        self.assertEqual(list(queue.pending), ["q2"])


class TestChannelCancellation(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_sends_exact_cancel_ticket(self):
        sent = []

        class Manager:
            def auto_create_handle_loop(self):
                pass

            def _dispatch_to_scheduler(self, request):
                sent.append(json.loads(request.rid[len(PREFIX) :]))

        channel = ControlChannel(Manager(), timeout=0.01)
        with self.assertRaises(TimeoutError):
            await channel.call(0, "create", session="waiting", tenant_id="a")
        self.assertEqual(sent[1]["action"], "cancel_admission")
        self.assertEqual(sent[1]["ticket"], sent[0]["id"])
        self.assertFalse(channel.pending)


if __name__ == "__main__":
    unittest.main()
