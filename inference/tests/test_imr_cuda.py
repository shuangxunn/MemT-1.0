"""Opt-in real CUDA storage tests; normal CPU discovery does not initialize CUDA."""

import json
import os
import unittest

import torch

from memt_sglang.runtime.state import StatePool


@unittest.skipUnless(
    os.environ.get("MEMT_RUN_CUDA_TESTS") == "1", "opt-in CUDA acceptance"
)
class CudaCleaningTests(unittest.TestCase):
    def pool(self):
        return StatePool(
            {0: (512, 512), 1: (512, 512)},
            max_sessions_per_rank=1,
            max_inflight_commits_per_rank=1,
            device="cuda:0",
        )

    def test_pinned_async_round_trip_without_duplicate_writeback(self):
        p = self.pool()
        p.ensure("a")
        for layer, tensor in p.storage.items():
            tensor[p.sessions["a"]].fill_(layer + 7)
        p.mark_dirty("a")
        self.assertTrue(p.start_clean("a"))
        task = p.cleaning["a"]
        self.assertTrue(all(t.is_pinned() for t in task.host.values()))
        self.assertIsNotNone(task.event)
        p.spill("a")
        written = p.metrics["writeback_bytes"]
        p.restore("a")
        p.spill("a")
        self.assertEqual(p.metrics["writeback_bytes"], written)
        p.restore("a")
        for layer, tensor in p.storage.items():
            self.assertTrue(
                torch.equal(
                    tensor[p.sessions["a"]], torch.full_like(tensor[0], layer + 7)
                )
            )

    def test_clean_stream_overlaps_independent_compute(self):
        p = self.pool()
        p.ensure("a")
        p.mark_dirty("a")
        torch.cuda.current_stream().synchronize()
        compute = torch.cuda.Stream()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(compute):
            begin.record()
            torch.cuda._sleep(200_000_000)
            end.record()
        begin.synchronize()  # wait only for the start, while compute remains active
        p.start_clean("a")
        task = p.cleaning["a"]
        task.event.synchronize()
        end.synchronize()
        copy_begin = begin.elapsed_time(task.start_event)
        copy_end = begin.elapsed_time(task.event)
        compute_end = begin.elapsed_time(end)
        self.assertGreaterEqual(copy_begin, 0)
        self.assertLess(copy_begin, compute_end)
        self.assertGreater(copy_end, 0)
        print(
            json.dumps(
                {
                    "cuda_overlap_ms": {
                        "copy_begin": copy_begin,
                        "copy_end": copy_end,
                        "compute_end": compute_end,
                    }
                }
            ),
            flush=True,
        )
        p.poll_cleaning()
        self.assertTrue(p.is_clean("a"))

    def test_reset_and_slot_reuse_wait_for_copy_and_drop_old_version(self):
        p = self.pool()
        p.ensure("a")
        for tensor in p.storage.values():
            tensor[p.sessions["a"]].fill_(9)
        p.mark_dirty("a")
        p.start_clean("a")
        p.zero("a")
        self.assertFalse(p.cleaning)
        self.assertNotIn("a", p.cpu_sessions)
        p.release("a")
        p.ensure("b")
        for tensor in p.storage.values():
            self.assertEqual(torch.count_nonzero(tensor[p.sessions["b"]]).item(), 0)


if __name__ == "__main__":
    unittest.main()
