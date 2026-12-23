"""Trace time scaling and synthetic Nano token-length workload preparation."""

from __future__ import annotations

from dataclasses import dataclass

from freeinference_trace import TraceRequest
from trace_scale import (
    request_rate_rps,
    target_rate_rps,
    timestamp_scale_factor,
)

MODEL_CONTEXT_TOKENS = 262_144
MODEL_OUTPUT_LIMIT = 65_536


@dataclass(frozen=True, slots=True)
class ReplayRequest:
    invocation_id: str
    tenant_id: str
    user_id: str
    session_id: str
    source_model: str
    provider: str
    arrival_seconds: float
    source_input_tokens: int
    source_output_tokens: int
    cached_tokens: int
    source_ttft_seconds: float | None
    input_tokens: int
    output_tokens: int
    context_clipped: bool
    turn_id: int
    is_measurement: bool


def prepare_workload(
    requests: list[TraceRequest],
    *,
    replay_origin: float,
    measurement_start: float,
    measurement_end: float,
    sustainable_rate_rps: float,
    target_fraction: float = 0.5,
    max_context_tokens: int = MODEL_CONTEXT_TOKENS,
    max_output_tokens: int = MODEL_OUTPUT_LIMIT,
) -> tuple[list[ReplayRequest], dict]:
    """Preserve arrivals and identity while expanding gaps to target rate.

    The source interval is half open. Scaling all timestamps by ``s`` produces
    ``offered_rate = source_rate / s``. Consequently both the five minute
    warmup and ten minute measurement are stretched by ``s`` in wall time.
    """
    if not replay_origin <= measurement_start < measurement_end:
        raise ValueError(
            "expected replay_origin <= measurement_start < measurement_end"
        )
    if max_context_tokens < 2 or max_output_tokens < 1:
        raise ValueError("context and output limits are too small")
    if any(
        request.started_at < replay_origin or request.started_at >= measurement_end
        for request in requests
    ):
        raise ValueError("all requests must belong to the replay interval")

    duration = measurement_end - measurement_start
    measurement_requests = [
        request
        for request in requests
        if measurement_start <= request.started_at < measurement_end
    ]
    warmup_requests = len(requests) - len(measurement_requests)
    source_rate = request_rate_rps(len(measurement_requests), duration)
    target_rate = target_rate_rps(sustainable_rate_rps, target_fraction)
    factor = timestamp_scale_factor(source_rate, target_rate)
    result = []
    context_clipped = []
    output_clipped = []
    zero_output_adjusted = []
    for row in requests:
        output_tokens = min(max(row.output_tokens, 1), max_output_tokens)
        input_limit = max_context_tokens - output_tokens
        input_tokens = min(max(row.input_tokens, 1), input_limit)
        was_context_clipped = input_tokens != max(row.input_tokens, 1)
        was_output_clipped = row.output_tokens > max_output_tokens
        if was_context_clipped:
            context_clipped.append(row.invocation_id)
        if was_output_clipped:
            output_clipped.append(row.invocation_id)
        if row.output_tokens == 0:
            zero_output_adjusted.append(row.invocation_id)
        result.append(
            ReplayRequest(
                invocation_id=row.invocation_id,
                tenant_id=row.tenant_id,
                user_id=row.user_id,
                session_id=row.session_id,
                source_model=row.source_model,
                provider=row.provider,
                arrival_seconds=(row.started_at - replay_origin) * factor,
                source_input_tokens=row.input_tokens,
                source_output_tokens=row.output_tokens,
                cached_tokens=row.cached_tokens,
                source_ttft_seconds=row.source_ttft_seconds,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                context_clipped=was_context_clipped,
                turn_id=row.turn_index,
                is_measurement=row.started_at >= measurement_start,
            )
        )

    replay_duration = duration * factor
    metadata = {
        "source_request_count": len(requests),
        "source_warmup_request_count": warmup_requests,
        "source_measurement_request_count": len(measurement_requests),
        "source_warmup_duration_seconds": measurement_start - replay_origin,
        "source_duration_seconds": duration,
        "source_rate_rps": source_rate,
        "target_fraction_of_sustainable": target_fraction,
        "sustainable_rate_rps": sustainable_rate_rps,
        "target_rate_rps": target_rate,
        "time_axis_scale": factor,
        "scaled_measurement_duration_seconds": replay_duration,
        "scaled_warmup_duration_seconds": (measurement_start - replay_origin) * factor,
        "achieved_scheduled_rate_rps": len(measurement_requests) / replay_duration,
        "context_limit_tokens": max_context_tokens,
        "output_limit_tokens": max_output_tokens,
        "context_clipped_count": len(context_clipped),
        "context_clipped_invocation_ids": context_clipped,
        "output_clipped_count": len(output_clipped),
        "output_clipped_invocation_ids": output_clipped,
        "zero_output_adjusted_count": len(zero_output_adjusted),
        "zero_output_adjusted_invocation_ids": zero_output_adjusted,
    }
    return result, metadata
