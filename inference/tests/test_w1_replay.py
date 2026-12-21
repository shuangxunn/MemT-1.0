"""Event-clock and pinning regressions for the W1 offline experiment."""

import unittest

from experiments.mem_fairness.replay_w1_fairness import WARMUP_START_MS, Replay


def event(session, start, duration, order, tenant="T"):
    return {
        "session": session,
        "tenant": tenant,
        "start_ms": WARMUP_START_MS + start,
        "end_ms": WARMUP_START_MS + start + duration,
        "duration_ms": duration,
        "trace_order": order,
    }


def access(replay, item):
    replay.advance_to(item["start_ms"])
    replay.access(item, measured=True)


class TestW1Replay(unittest.TestCase):
    def make(self, slots=2):
        return Replay(mode="fairness", slots=slots, cpu_capacity=96)

    def test_hit_does_not_restart_minimum_residency(self):
        r = self.make()
        access(r, event("a", 0, 100, 1))
        access(r, event("b", 0, 2000, 2))
        access(r, event("a", 900, 1, 3))
        self.assertEqual(r.resident["a"], WARMUP_START_MS)
        access(r, event("c", 1000, 1, 4))
        self.assertEqual(set(r.resident), {"b", "c"})
        self.assertEqual(r.records[-1]["victim"], "a")
        self.assertEqual(r.records[-1]["admission_wait_ms"], 0)

    def test_full_pool_waits_until_completion_and_preserves_duration(self):
        r = self.make()
        access(r, event("a", 0, 1500, 1))
        access(r, event("b", 0, 2000, 2))
        access(r, event("c", 100, 400, 3))
        self.assertEqual(len(r.pending), 1)
        r.advance_to(WARMUP_START_MS + 1500)
        self.assertFalse(r.pending)
        record = r.records[-1]
        self.assertEqual(record["arrival_ms"], WARMUP_START_MS + 100)
        self.assertEqual(record["admission_wait_ms"], 1400)
        self.assertEqual(record["completion_ms"], WARMUP_START_MS + 1900)

    def test_q_expiry_alone_unblocks_own_replacement(self):
        r = self.make(slots=1)
        access(r, event("a", 0, 0, 1))
        access(r, event("b", 1, 0, 2))
        self.assertEqual(len(r.pending), 1)
        r.advance_to(WARMUP_START_MS + 1000)
        self.assertFalse(r.pending)
        self.assertEqual(r.records[-1]["admission_wait_ms"], 999)

    def test_completion_refreshes_h_window_like_runtime_fence(self):
        r = self.make()
        access(r, event("a", 0, 150_000, 1))
        r.advance_to(WARMUP_START_MS + 150_001)
        self.assertEqual(r.policy.shares()[0]["T"], 1)
        r.advance_to(WARMUP_START_MS + 270_000)
        self.assertNotIn("T", r.policy.shares()[0])

    def test_same_session_wait_is_counted_once_and_serializes(self):
        r = self.make()
        access(r, event("a", 0, 2000, 1))
        access(r, event("a", 100, 300, 2))
        self.assertEqual(r.serialized_arrivals, 1)
        r.advance_to(WARMUP_START_MS + 2000)
        self.assertEqual(len(r.records), 2)
        self.assertEqual(r.records[-1]["admission_wait_ms"], 1900)
        self.assertEqual(r.records[-1]["arrival_outcome"], "hit")
        self.assertEqual(len(r.active), 1)


if __name__ == "__main__":
    unittest.main()
