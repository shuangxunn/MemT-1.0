"""Rate-preserving timestamp scaling for trace-driven request arrivals."""

from __future__ import annotations

import math
from collections.abc import Sequence


def request_rate_rps(request_count: int, duration_seconds: float) -> float:
    """Return the offered request rate for a half-open trace window."""
    if type(request_count) is not int or request_count <= 0:
        raise ValueError("request_count must be a positive integer")
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("duration_seconds must be finite and positive")
    return request_count / duration_seconds


def target_rate_rps(sustainable_rate_rps: float, fraction: float = 0.5) -> float:
    """Return the selected fraction of the measured sustainable service rate."""
    if not math.isfinite(sustainable_rate_rps) or sustainable_rate_rps <= 0:
        raise ValueError("sustainable_rate_rps must be finite and positive")
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("fraction must be finite and in (0, 1]")
    return sustainable_rate_rps * fraction


def timestamp_scale_factor(source_rate_rps: float, target_rate: float) -> float:
    """Return the time-axis multiplier that maps source rate to target rate.

    Arrival intervals are multiplied by this value, so the resulting rate is
    ``source_rate_rps / multiplier``. Values greater than one slow the trace.
    """
    if not math.isfinite(source_rate_rps) or source_rate_rps <= 0:
        raise ValueError("source_rate_rps must be finite and positive")
    if not math.isfinite(target_rate) or target_rate <= 0:
        raise ValueError("target_rate must be finite and positive")
    return source_rate_rps / target_rate


def scale_timestamps(
    timestamps: Sequence[float], *, origin: float, factor: float
) -> list[float]:
    """Scale sorted timestamps around ``origin`` without changing row order."""
    if not math.isfinite(origin):
        raise ValueError("origin must be finite")
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("factor must be finite and positive")

    scaled = []
    previous = None
    for timestamp in timestamps:
        if not math.isfinite(timestamp):
            raise ValueError("timestamps must be finite")
        if previous is not None and timestamp < previous:
            raise ValueError("timestamps must be nondecreasing")
        scaled.append(origin + (timestamp - origin) * factor)
        previous = timestamp
    return scaled
