"""Deterministic policy oracles without torch, CUDA or SGLang."""

import math
import unittest
from types import SimpleNamespace

from memt_sglang.runtime.config import RuntimeConfig
from memt_sglang.runtime.fairness import MemFairness, SlotWait


class Clock:
    time = 1000.0

    def __call__(self):
        return self.time

    def advance(self, seconds=1):
        self.time += seconds


def policy(capacity=2, weights=None):
    clock = Clock()
    pool = SimpleNamespace(
        sessions={},
        capacity=capacity,
        free_slots=0,
        transferring=set(),
        cleaning={},
        cpu_state_bytes=0,
        is_clean=lambda _: True,
    )
    sessions = SimpleNamespace(
        pool=pool,
        tenants={},
        transactions={},
        has_active_request=lambda _: False,
    )
    result = MemFairness(
        sessions, RuntimeConfig(tenant_weights=weights or {}), clock=clock
    )
    return result, sessions, clock


class ShadowPolicyTests(unittest.TestCase):
    def test_fractional_reference_including_less_than_one_slot(self):
        for capacity, expected in [
            (0.6, [0.6, 0, 0]),
            (1, [1, 0, 0]),
            (1.6, [1, 0.6, 0]),
        ]:
            for depth, hit in enumerate(expected, 1):
                self.assertAlmostEqual(MemFairness.shadow_hit(depth, capacity), hit)

    def test_net_miss_difference_with_shared_denominator(self):
        p, s, _ = policy()
        s.tenants.update(a="A", b="B")
        s.pool.sessions.update(a=0, b=1)
        p.record_access(p.preview_access("a"))  # compulsory shadow miss, actual hit
        del s.pool.sessions["a"]
        for _ in range(3):
            p.record_access(p.preview_access("a"))  # three baseline-hit actual misses
        stats = p.summary("A")
        self.assertEqual(stats["samples"], 4)
        self.assertEqual(stats["actual_misses"], 3)
        self.assertEqual(stats["base_expected_misses"], 1)
        self.assertAlmostEqual(stats["imr"], 2 / 6)

    def test_baseline_benefits_offset_harm_before_clipping(self):
        p, _, _ = policy()
        for actual, base in [(0, 1), (1, 0)]:
            p.record_access(
                dict(tenant="A", session="a", actual_miss=actual, base_miss=base)
            )
        self.assertEqual(p.summary("A")["imr"], 0)

    def test_expiry_zeroes_feedback_but_does_not_rebuild_stack(self):
        p, s, clock = policy()
        s.tenants["a"] = "A"
        p.record_access(p.preview_access("a"))
        stack = p.stacks["A"]
        clock.advance(121)
        self.assertEqual(p.summary("A")["samples"], 0)
        self.assertEqual(p.summary("A")["imr"], 0)
        self.assertIs(stack, p.stacks["A"])
        self.assertEqual(p.preview_access("a")["stack_depth"], 1)

    def test_preview_and_status_do_not_record_or_move_access(self):
        p, s, _ = policy()
        s.tenants["a"] = "A"
        for _ in range(10):
            p.preview_access("a")
            p.snapshot()
        self.assertEqual(p.summary("A")["samples"], 0)
        self.assertNotIn("A", p.stacks)

    def test_closing_last_session_does_not_erase_recent_tenant_reference(self):
        p, s, clock = policy()
        s.tenants["a"] = "A"
        p.record_access(p.preview_access("a"))
        p.forget("a")
        del s.tenants["a"]
        self.assertEqual(p.references(), {"A": 2})
        clock.advance(121)
        self.assertEqual(p.references(), {})

    def test_reference_union_and_dynamic_weight_change_without_stack_reset(self):
        p, s, clock = policy(capacity=3, weights={"A": 2})
        s.tenants.update(a="A", b="B")
        s.pool.sessions["a"] = 0
        p.pending["b"] = ("B", "b", False)
        self.assertEqual(p.references(), {"A": 2, "B": 1})
        p.record_access(p.preview_access("b"))
        p.pending.clear()
        self.assertEqual(p.references(), {"A": 2, "B": 1})
        clock.advance(121)
        self.assertEqual(p.references(), {"A": 3})
        self.assertEqual(p.preview_access("b")["stack_depth"], 1)

    def test_aging_is_wall_clock_not_other_tenants_access_frequency(self):
        p, s, clock = policy()
        s.tenants.update(a="A", b="B")
        s.pool.sessions.update(a=0, b=1)
        p.touch("a")
        before = p.value("a")
        for _ in range(1000):
            p.touch("b")
        self.assertEqual(p.value("a"), before)
        clock.advance(60)
        self.assertAlmostEqual(p.value("a"), before / math.e)

    def test_global_value_pinning_and_no_residency_timer(self):
        p, s, _ = policy()
        s.tenants.update(a="A", b="B")
        s.pool.sessions.update(a=0, b=1)
        p.touch("a")
        p.touch("b")
        for _ in range(10):
            p.record_access(dict(tenant="A", session="a", actual_miss=1, base_miss=0))
        self.assertEqual(p.victims("A", 1), ["b"])
        s.transactions["b"] = object()
        self.assertEqual(p.victims("B", 1), ["a"])
        with self.assertRaises(SlotWait):
            p.victims("B", 2)
        self.assertEqual(len(s.pool.sessions), 2)

    def test_score_tie_uses_normalized_occupancy_then_stable_id(self):
        p, s, _ = policy(capacity=3)
        s.tenants.update(a="A", b="B", c="B")
        s.pool.sessions.update(a=0, b=1, c=2)
        self.assertEqual(p.victims("A", 1), ["b"])

    def test_wait_divided_by_weight_descending_and_fifo_ties(self):
        p, _, _ = policy(weights={"A": 2})
        p.pending.update(a=("A", "a", False), b=("B", "b", False), c=("B", "c", False))
        items = {
            "a": {"started": p.now() - 4, "sequence": 1},
            "b": {"started": p.now() - 3, "sequence": 2},
            "c": {"started": p.now() - 2, "sequence": 3},
        }
        self.assertEqual(p.order(items), ["b", "a", "c"])

    def test_defaults_and_legacy_configuration_error(self):
        base = dict(
            max_sessions_per_rank=4, max_inflight_commits_per_rank=2, min_kv_tokens=1
        )
        config = RuntimeConfig.from_hf_config({"memt_runtime": base})
        self.assertEqual(config.imr_smoothing_count, 2)
        self.assertEqual(config.age_tau_seconds, 60)
        with self.assertRaisesRegex(ValueError, "Legacy fairness"):
            RuntimeConfig.from_hf_config(
                {"memt_runtime": {**base, "fairness_alpha": 0.5}}
            )
        for values in (
            {"tenant_weights": {"A": 0}},
            {"age_tau_seconds": 0},
            {"imr_power": 0.5},
            {"dirty_penalty": -1},
        ):
            with self.assertRaises(ValueError):
                RuntimeConfig(**values)


if __name__ == "__main__":
    unittest.main()
