import json
import tempfile
import unittest
from pathlib import Path

import zstandard
from freeinference_trace import load_window
from metrics import percentile, summarize_requests
from synthetic import next_context, prefix_for_input
from trace_scale import request_rate_rps, target_rate_rps, timestamp_scale_factor
from workload import prepare_workload


def write_trace(path, sessions):
    compressor = zstandard.ZstdCompressor()
    with path.open("wb") as output:
        with compressor.stream_writer(output, closefd=False) as writer:
            for session in sessions:
                writer.write(json.dumps(session).encode() + b"\n")


def session(user, session_id, requests):
    return {"user_id": user, "session_id": session_id, "requests": requests}


def request(start_ms, *, end_ms=None, prompt=100, completion=20, step=0):
    value = {
        "step": step,
        "turn_index": step,
        "start_ms": start_ms,
        "provider_tokens": {
            "prompt": prompt,
            "completion": completion,
            "cached": 10,
        },
        "ttft_ms": 150,
        "model": "source-model",
        "provider": "F",
    }
    if end_ms is not None:
        value["end_ms"] = end_ms
    return value


class FreeInferenceWindowTests(unittest.TestCase):
    def test_window_membership_uses_start_only_and_keeps_user_sessions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl.zst"
            write_trace(
                path,
                [
                    session(
                        "u1",
                        "s1",
                        [
                            request(1000, end_ms=999_999, prompt=30, completion=4),
                            request(1500, end_ms=1200, prompt=40, completion=5, step=1),
                            request(2000, end_ms=3000, prompt=60, completion=6, step=2),
                        ],
                    ),
                    session("u2", "s2", [request(1800, end_ms=1000)]),
                ],
            )
            rows = load_window(
                path,
                warmup_start_ms=1000,
                measurement_start_ms=1500,
                measurement_end_ms=2000,
            )

        self.assertEqual([row.started_at for row in rows], [1.0, 1.5, 1.8])
        self.assertEqual([row.input_tokens for row in rows], [30, 40, 100])
        self.assertEqual([row.output_tokens for row in rows], [4, 5, 20])
        self.assertEqual(rows[0].tenant_id, "u1")
        self.assertEqual(rows[0].session_id, rows[1].session_id)
        self.assertNotEqual(rows[1].session_id, rows[2].session_id)
        self.assertEqual(rows[1].source_ttft_seconds, 0.15)


class ScaledWorkloadTests(unittest.TestCase):
    def test_measurement_rate_sets_time_axis_and_stretches_warmup(self):
        requests = load_fake_requests()
        replay, metadata = prepare_workload(
            requests,
            replay_origin=0,
            measurement_start=2,
            measurement_end=5,
            sustainable_rate_rps=0.5,
        )
        expected_source = request_rate_rps(3, 3)
        expected_scale = timestamp_scale_factor(
            expected_source, target_rate_rps(0.5, 0.5)
        )
        self.assertAlmostEqual(metadata["time_axis_scale"], expected_scale)
        self.assertAlmostEqual(
            metadata["scaled_warmup_duration_seconds"], 2 * expected_scale
        )
        self.assertAlmostEqual(metadata["achieved_scheduled_rate_rps"], 0.25)
        self.assertEqual(sum(row.is_measurement for row in replay), 3)

    def test_context_and_output_caps_are_reported_separately(self):
        requests = load_fake_requests(
            [(5, 262_144, 65_537), (6, 10, 0)],
            measurement_start=5,
            measurement_end=7,
        )
        replay, metadata = prepare_workload(
            requests,
            replay_origin=5,
            measurement_start=5,
            measurement_end=7,
            sustainable_rate_rps=1,
        )
        self.assertEqual(replay[0].input_tokens + replay[0].output_tokens, 262_144)
        self.assertEqual(metadata["context_clipped_count"], 1)
        self.assertEqual(metadata["output_clipped_count"], 1)
        self.assertEqual(metadata["zero_output_adjusted_count"], 1)

    def test_synthetic_turn_keeps_parent_and_generated_output_prefix(self):
        first_ids, first_chunks, clipped = prefix_for_input(
            None, input_tokens=5, filler_token_id=42
        )
        self.assertEqual(first_ids, [42] * 5)
        self.assertEqual(clipped, 0)
        context = next_context(first_chunks, [7, 8])
        second_ids, second_chunks, clipped = prefix_for_input(
            context, input_tokens=9, filler_token_id=42
        )
        self.assertEqual(second_ids, [42] * 5 + [7, 8] + [42] * 2)
        self.assertEqual(len(second_ids), 9)
        self.assertEqual(clipped, 0)
        clipped_ids, _, clipped = prefix_for_input(
            next_context(second_chunks, [9, 10]),
            input_tokens=4,
            filler_token_id=42,
        )
        self.assertEqual(clipped_ids, [42] * 4)
        self.assertEqual(clipped, 7)

    def test_per_user_metrics_include_real_system_completion_duration(self):
        summary = summarize_requests(
            [
                {
                    "tenant_id": "u1",
                    "user_id": "u1",
                    "is_measurement": True,
                    "ok": True,
                    "ttft_seconds": 0.2,
                    "server_ttft_seconds": 0.1,
                    "system_duration_seconds": 1.2,
                    "system_service_seconds": 1.1,
                    "completed_at_unix_ns": 2_000_000_000,
                    "completion_time_basis": "inference_service_terminal_sse_event",
                    "source_ttft_seconds": 0.15,
                    "memt_mem": {
                        "O_seconds": 0.03,
                        "W_admit_seconds": 0.01,
                        "T_wb_seconds": 0.005,
                        "T_restore_seconds": 0.015,
                    },
                    "source_input_tokens": 30,
                    "source_output_tokens": 10,
                    "cached_tokens": 5,
                }
            ]
        )
        row = summary["per_user"]["u1"]
        self.assertAlmostEqual(row["ttft_mean_seconds"], 0.2)
        self.assertAlmostEqual(row["system_duration_mean_seconds"], 1.2)
        self.assertAlmostEqual(row["mem_O_mean_seconds"], 0.03)
        self.assertAlmostEqual(row["mem_swap_path_mean_seconds"], 0.02)
        self.assertAlmostEqual(row["source_ttft_mean_seconds"], 0.15)
        self.assertEqual(summary["static_isolation_counterfactual"], "not_run")
        self.assertEqual(
            summary["completion_time_basis"],
            "inference_service_terminal_sse_event",
        )
        self.assertFalse(summary["dataset_end_ms_used"])
        self.assertAlmostEqual(percentile([1, 2, 3, 4], 0.95), 4)


def load_fake_requests(
    rows=((0, 100, 20), (1, 100, 20), (2, 100, 20), (3, 100, 20), (4, 100, 20)),
    *,
    measurement_start=2,
    measurement_end=5,
):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "trace.jsonl.zst"
        write_trace(
            path,
            [
                session(
                    "u1",
                    "s1",
                    [
                        request(
                            int(start * 1000),
                            prompt=input_tokens,
                            completion=output_tokens,
                            step=index,
                        )
                        for index, (start, input_tokens, output_tokens) in enumerate(
                            rows
                        )
                    ],
                )
            ],
        )
        return load_window(
            path,
            warmup_start_ms=0,
            measurement_start_ms=int(measurement_start * 1000),
            measurement_end_ms=int(measurement_end * 1000),
        )


if __name__ == "__main__":
    unittest.main()
