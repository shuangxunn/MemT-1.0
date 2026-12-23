"""Metric definitions shared by collection, checks and result reporting."""

import math
import statistics


def summary(values):
    values = sorted(value for value in values if value is not None)
    if not values:
        return dict(n=0, median=None, mean=None, p95=None, minimum=None, maximum=None)
    return dict(
        n=len(values),
        median=statistics.median(values),
        mean=statistics.mean(values),
        p95=values[max(0, math.ceil(0.95 * len(values)) - 1)],
        minimum=values[0],
        maximum=values[-1],
    )


class TokenClock:
    """Time cumulative token IDs; ignore duplicate final SSE metadata frames."""

    def __init__(self, start):
        self.start = start
        self.first = None
        self.last = None
        self.count = 0
        self.frames = []

    def observe(self, count, now):
        if count < self.count:
            raise ValueError("Cumulative output token count decreased")
        if count == self.count:
            return
        if self.first is None:
            self.first = now
        self.frames.append(
            dict(
                offset_ms=(now - self.start) * 1000,
                tokens=count,
                added=count - self.count,
            )
        )
        self.last = now
        self.count = count

    def result(self):
        return dict(
            output_tokens=self.count,
            ttft_ms=None if self.first is None else (self.first - self.start) * 1000,
            tpot_ms=None
            if self.count < 2
            else (self.last - self.first) * 1000 / (self.count - 1),
            last_token_ms=None
            if self.last is None
            else (self.last - self.start) * 1000,
            coalesced_frames=sum(frame["added"] > 1 for frame in self.frames),
            token_frames=self.frames,
        )
