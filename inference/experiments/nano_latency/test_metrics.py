import io
import json
import unittest
from unittest.mock import patch

from kv_cache import LENGTHS, case_token_ids
from metrics import TokenClock, summary


class TimingTests(unittest.TestCase):
    def test_kv_cache_token_lengths_and_isolated_markers(self):
        pool = list(range(1000))
        prefixes = []
        suffixes = []
        for index, (prefix_len, append_len) in enumerate(
            (prefix, appended)
            for prefix in LENGTHS
            for appended in LENGTHS
        ):
            prefix = case_token_ids(pool, prefix_len, append_len, index)
            combined_prefix, suffix = case_token_ids(
                pool, prefix_len, append_len, index, repeat=0
            )
            _, shape_suffix = case_token_ids(
                pool, prefix_len, append_len, index, repeat=5
            )
            self.assertEqual(len(prefix), prefix_len)
            self.assertEqual(combined_prefix, prefix)
            self.assertEqual(len(suffix), append_len)
            self.assertEqual(len(shape_suffix), append_len)
            self.assertNotEqual(shape_suffix[0], suffix[0])
            prefixes.append(prefix[0])
            suffixes.append(suffix[0])
        self.assertEqual(len(set(prefixes)), len(LENGTHS) ** 2)
        self.assertEqual(len(set(suffixes)), len(LENGTHS) ** 2)

    def test_transfer_payloads_preserve_exact_bytes_and_endpoint_layers(self):
        from transfer_sweep import SIZES_MIB, chunks_for

        for size in SIZES_MIB:
            for layout in ("mem_layers", "contiguous"):
                chunks = chunks_for(size, layout)
                self.assertEqual(sum(chunks) * 4, size * 1024**2)
                self.assertTrue(all(value > 0 for value in chunks))
        self.assertEqual(len(chunks_for(40, "mem_layers")), 10)
        self.assertEqual(len(chunks_for(1280, "mem_layers")), 20)
        self.assertEqual(len(chunks_for(1280, "contiguous")), 1)

    def test_focused_scans_hold_requested_axes_fixed(self):
        from focused import experiment_cases

        cases = experiment_cases([128, 512, 16384, 65536], [32, 128, 8192])
        self.assertEqual(len(cases), 7)
        self.assertEqual(
            {c["output_tokens"] for c in cases if c["scan"] == "ttft"}, {16}
        )
        self.assertEqual(
            {c["input_tokens"] for c in cases if c["scan"] == "tpot"}, {16384}
        )

    def test_stream_uses_server_epoch_without_private_session_map(self):
        from run import stream_query

        class Client:
            def capabilities(self):
                return {"epoch": "confirmed-epoch"}

        def response(request, timeout):
            payload = json.loads(request.data)
            self.assertEqual(payload["memt_epoch"], "confirmed-epoch")
            frames = [
                dict(
                    output_ids=[1], meta_info=dict(id=payload["rid"], prompt_tokens=2)
                ),
                dict(
                    output_ids=[1, 2],
                    meta_info=dict(id=payload["rid"], prompt_tokens=2),
                ),
            ]
            data = b"".join(
                b"data: " + json.dumps(frame).encode() + b"\n\n" for frame in frames
            )
            return io.BytesIO(data + b"data: [DONE]\n\n")

        with patch("run.urlopen", side_effect=response):
            result = stream_query(
                Client(), "http://localhost", "lat_test", [3, 4], 2, "lease"
            )
        self.assertEqual(result["output_tokens"], 2)
        self.assertIsNotNone(result["ttft_ms"])

    def test_final_metadata_does_not_extend_tpot(self):
        clock = TokenClock(10.0)
        clock.observe(1, 10.1)
        clock.observe(2, 10.12)
        clock.observe(3, 10.14)
        clock.observe(3, 11.0)
        result = clock.result()
        self.assertAlmostEqual(result["ttft_ms"], 100)
        self.assertAlmostEqual(result["tpot_ms"], 20)
        self.assertEqual(result["output_tokens"], 3)

    def test_coalesced_frames_use_token_denominator(self):
        clock = TokenClock(0)
        clock.observe(1, 0.1)
        clock.observe(4, 0.16)
        self.assertAlmostEqual(clock.result()["tpot_ms"], 20)
        self.assertEqual(clock.result()["coalesced_frames"], 1)

    def test_one_token_has_no_tpot(self):
        clock = TokenClock(0)
        clock.observe(1, 0.1)
        self.assertIsNone(clock.result()["tpot_ms"])

    def test_empty_frames_do_not_start_clock(self):
        clock = TokenClock(0)
        clock.observe(0, 0.1)
        self.assertIsNone(clock.result()["ttft_ms"])

    def test_decreasing_token_count_is_invalid(self):
        clock = TokenClock(0)
        clock.observe(2, 0.1)
        with self.assertRaises(ValueError):
            clock.observe(1, 0.2)

    def test_five_sample_p95_is_maximum(self):
        result = summary([5, 1, 3, 2, 4])
        self.assertEqual(result["median"], 3)
        self.assertEqual(result["p95"], 5)


if __name__ == "__main__":
    unittest.main()
