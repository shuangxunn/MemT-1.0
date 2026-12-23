"""Per-user latency and Mem admission metrics for FreeInference replay."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from statistics import fmean


def percentile(values: Iterable[float], fraction: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be in [0, 1]")
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def summarize_requests(rows: list[dict]) -> dict:
    """Summarize only measurement requests, retaining every row's user key."""
    measured = [row for row in rows if row.get("is_measurement", True)]
    by_tenant = defaultdict(list)
    for row in measured:
        by_tenant[row["tenant_id"]].append(row)

    users = {}
    for tenant_id, samples in sorted(by_tenant.items()):
        successful = [sample for sample in samples if sample.get("ok")]
        ttft = [
            sample["ttft_seconds"]
            for sample in successful
            if sample.get("ttft_seconds") is not None
        ]
        server_ttft = [
            sample["server_ttft_seconds"]
            for sample in successful
            if sample.get("server_ttft_seconds") is not None
        ]
        source_ttft = [
            sample["source_ttft_seconds"]
            for sample in samples
            if sample.get("source_ttft_seconds") is not None
        ]
        system_duration = [
            sample["system_duration_seconds"]
            for sample in successful
            if sample.get("system_duration_seconds") is not None
        ]
        system_service = [
            sample["system_service_seconds"]
            for sample in successful
            if sample.get("system_service_seconds") is not None
        ]
        client_queue = [
            sample["client_queue_seconds"]
            for sample in successful
            if sample.get("client_queue_seconds") is not None
        ]
        output_counts = [
            sample["response_tokens_actual"]
            for sample in successful
            if sample.get("response_tokens_actual") is not None
        ]
        mem = [sample.get("memt_mem") or {} for sample in successful]

        def mem_values(key):
            return [
                value[key] for value in mem if isinstance(value.get(key), (int, float))
            ]

        mem_swap_path = [
            value["T_wb_seconds"] + value["T_restore_seconds"]
            for value in mem
            if isinstance(value.get("T_wb_seconds"), (int, float))
            and isinstance(value.get("T_restore_seconds"), (int, float))
        ]

        users[tenant_id] = {
            "user_id": samples[0]["user_id"],
            "requests": len(samples),
            "completed": len(successful),
            "failed": len(samples) - len(successful),
            "completion_ratio": len(successful) / len(samples),
            "ttft_mean_seconds": fmean(ttft) if ttft else None,
            "ttft_p50_seconds": percentile(ttft, 0.50),
            "ttft_p95_seconds": percentile(ttft, 0.95),
            "ttft_p99_seconds": percentile(ttft, 0.99),
            "server_ttft_mean_seconds": fmean(server_ttft) if server_ttft else None,
            "server_ttft_p99_seconds": percentile(server_ttft, 0.99),
            "source_ttft_mean_seconds": fmean(source_ttft) if source_ttft else None,
            "source_ttft_p99_seconds": percentile(source_ttft, 0.99),
            "system_duration_mean_seconds": fmean(system_duration)
            if system_duration
            else None,
            "system_duration_p99_seconds": percentile(system_duration, 0.99),
            "system_service_mean_seconds": fmean(system_service)
            if system_service
            else None,
            "system_service_p99_seconds": percentile(system_service, 0.99),
            "client_queue_mean_seconds": fmean(client_queue) if client_queue else None,
            "client_queue_p99_seconds": percentile(client_queue, 0.99),
            "response_tokens_actual_mean": fmean(output_counts)
            if output_counts
            else None,
            "response_tokens_actual_p99": percentile(output_counts, 0.99),
            "mem_O_mean_seconds": fmean(mem_values("O_seconds"))
            if mem_values("O_seconds")
            else None,
            "mem_O_p99_seconds": percentile(mem_values("O_seconds"), 0.99),
            "mem_W_admit_mean_seconds": fmean(mem_values("W_admit_seconds"))
            if mem_values("W_admit_seconds")
            else None,
            "mem_W_admit_p99_seconds": percentile(mem_values("W_admit_seconds"), 0.99),
            "mem_T_wb_mean_seconds": fmean(mem_values("T_wb_seconds"))
            if mem_values("T_wb_seconds")
            else None,
            "mem_T_wb_p99_seconds": percentile(mem_values("T_wb_seconds"), 0.99),
            "mem_T_restore_mean_seconds": fmean(mem_values("T_restore_seconds"))
            if mem_values("T_restore_seconds")
            else None,
            "mem_T_restore_p99_seconds": percentile(
                mem_values("T_restore_seconds"), 0.99
            ),
            "mem_swap_path_mean_seconds": fmean(mem_swap_path)
            if mem_swap_path
            else None,
            "mem_swap_path_p99_seconds": percentile(mem_swap_path, 0.99),
            "mem_swap_path_definition": "T_wb_seconds + T_restore_seconds from the same request's group critical path",
            "input_tokens_source_mean": fmean(
                sample["source_input_tokens"] for sample in samples
            ),
            "output_tokens_source_mean": fmean(
                sample["source_output_tokens"] for sample in samples
            ),
            "cached_tokens_source_mean": fmean(
                sample["cached_tokens"] for sample in samples
            ),
            "synthetic_prefix_clipped_request_count": sum(
                sample.get("synthetic_prefix_clipped_tokens", 0) > 0
                for sample in samples
            ),
            "synthetic_prefix_missing_request_count": sum(
                sample.get("synthetic_prefix_missing", False) for sample in samples
            ),
            "cached_tokens_are_covariates_only": True,
        }

    means = [
        row["ttft_mean_seconds"]
        for row in users.values()
        if row["ttft_mean_seconds"] is not None
    ]
    mem_means = [
        row["mem_O_mean_seconds"]
        for row in users.values()
        if row["mem_O_mean_seconds"] is not None
    ]
    return {
        "measurement_requests": len(measured),
        "completed": sum(bool(row.get("ok")) for row in measured),
        "failed": sum(not bool(row.get("ok")) for row in measured),
        "users": len(users),
        "per_user": users,
        "per_user_mean_ttft_distribution_seconds": {
            "p50": percentile(means, 0.50),
            "p95": percentile(means, 0.95),
            "p99": percentile(means, 0.99),
            "max": max(means) if means else None,
        },
        "per_user_mean_mem_O_distribution_seconds": {
            "p50": percentile(mem_means, 0.50),
            "p95": percentile(mem_means, 0.95),
            "p99": percentile(mem_means, 0.99),
            "max": max(mem_means) if mem_means else None,
        },
        "static_isolation_counterfactual": "not_run",
        "completion_time_basis": "inference_service_terminal_sse_event",
        "dataset_end_ms_used": False,
    }
