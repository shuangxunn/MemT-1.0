"""Load FreeInference top-level requests by arrival time from one daily shard."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

TRACE_SHA256 = "6febe1f01df542cae13daa2e509d22d1a86b78b22bfad21ef4f44b027c549e53"
TRACE_URL = (
    "https://huggingface.co/datasets/harvardMadsys/"
    "freeinference_agentic_trace/resolve/main/"
    "release/2026-06-21_2026-06-27/traces/2026-06-21.jsonl.zst"
)
W1_START_MS = 1_782_038_100_000  # 2026-06-21 18:35:00 Asia/Shanghai
W1_END_MS = 1_782_041_700_000  # 2026-06-21 19:35:00 Asia/Shanghai


@dataclass(frozen=True, slots=True)
class TraceRequest:
    invocation_id: str
    user_id: str
    session_id: str
    started_at: float
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    source_ttft_seconds: float | None
    source_model: str
    provider: str
    turn_index: int
    trace_order: int

    @property
    def tenant_id(self) -> str:
        return self.user_id


def ensure_trace(path: Path, *, url: str = TRACE_URL) -> Path:
    """Download the 2026-06-21 daily shard once and verify its published hash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and _sha256(path) == TRACE_SHA256:
        return path
    temporary = path.with_suffix(path.suffix + ".download")
    urlretrieve(url, temporary)
    if _sha256(temporary) != TRACE_SHA256:
        temporary.unlink(missing_ok=True)
        raise ValueError("Downloaded FreeInference shard failed SHA-256 verification")
    temporary.replace(path)
    return path


def load_window(
    path: Path,
    *,
    warmup_start_ms: int,
    measurement_start_ms: int,
    measurement_end_ms: int,
) -> list[TraceRequest]:
    """Select top-level requests only by start_ms; ignore trace end_ms entirely."""
    if not warmup_start_ms <= measurement_start_ms < measurement_end_ms:
        raise ValueError("expected warmup_start <= measurement_start < measurement_end")
    try:
        import zstandard
    except ImportError as error:
        raise RuntimeError(
            "FreeInference replay needs the `zstandard` trace dependency"
        ) from error

    requests = []
    trace_order = 0
    with path.open("rb") as compressed:
        reader = io.BufferedReader(
            zstandard.ZstdDecompressor().stream_reader(compressed)
        )
        while line := reader.readline():
            if not line.strip():
                continue
            session = json.loads(line)
            user_id = session.get("user_id")
            local_session_id = session.get("session_id")
            if not isinstance(user_id, str) or not isinstance(local_session_id, str):
                raise ValueError("FreeInference session row has no user/session key")
            session_id = hashlib.sha256(
                f"{user_id}\0{local_session_id}".encode()
            ).hexdigest()
            for request in session.get("requests", []):
                order = trace_order
                trace_order += 1
                start = request.get("start_ms")
                if type(start) is not int:
                    continue
                if not warmup_start_ms <= start < measurement_end_ms:
                    continue
                tokens = request.get("provider_tokens") or {}
                prompt = tokens.get("prompt")
                completion = tokens.get("completion")
                if type(prompt) is not int or type(completion) is not int:
                    raise ValueError(
                        f"request {order} is missing provider prompt/completion token counts"
                    )
                cached = tokens.get("cached", 0)
                ttft_ms = request.get("ttft_ms")
                requests.append(
                    TraceRequest(
                        invocation_id=f"{session_id}:{request.get('step', order)}:{order}",
                        user_id=user_id,
                        session_id=session_id,
                        started_at=start / 1000.0,
                        input_tokens=prompt,
                        output_tokens=completion,
                        cached_tokens=cached if type(cached) is int else 0,
                        source_ttft_seconds=(
                            ttft_ms / 1000
                            if type(ttft_ms) in (int, float) and ttft_ms >= 0
                            else None
                        ),
                        source_model=str(request.get("model") or "unknown"),
                        provider=str(request.get("provider") or "unknown"),
                        turn_index=(
                            request["turn_index"]
                            if type(request.get("turn_index")) is int
                            else 0
                        ),
                        trace_order=order,
                    )
                )
    requests.sort(key=lambda row: (row.started_at, row.trace_order))
    return requests


def select_dense_window(
    path: Path,
    *,
    w1_start_ms: int = W1_START_MS,
    w1_end_ms: int = W1_END_MS,
    warmup_ms: int = 300_000,
    measurement_ms: int = 600_000,
    step_ms: int = 60_000,
) -> tuple[list[TraceRequest], dict]:
    """Choose a dense 10-minute subwindow inside the audited W1 hour.

    Candidates are scored lexicographically by measurement user count, unique
    user/session count, then request count. Ties keep the earliest start. The
    five-minute warmup immediately before the selected measurement is included.
    """
    if min(warmup_ms, measurement_ms, step_ms) <= 0:
        raise ValueError("warmup, measurement and step durations must be positive")
    if w1_start_ms + measurement_ms > w1_end_ms:
        raise ValueError("measurement must fit inside the original W1 window")
    all_rows = load_window(
        path,
        warmup_start_ms=w1_start_ms - warmup_ms,
        measurement_start_ms=w1_start_ms,
        measurement_end_ms=w1_end_ms,
    )
    best = None
    candidates = []
    latest_start = w1_end_ms - measurement_ms
    for start_ms in range(w1_start_ms, latest_start + 1, step_ms):
        end_ms = start_ms + measurement_ms
        measured = [
            row for row in all_rows if start_ms <= row.started_at * 1000 < end_ms
        ]
        warmup = [
            row
            for row in all_rows
            if start_ms - warmup_ms <= row.started_at * 1000 < start_ms
        ]
        users = {row.tenant_id for row in measured}
        sessions = {row.session_id for row in measured}
        candidate = {
            "measurement_start_ms": start_ms,
            "measurement_end_ms": end_ms,
            "warmup_start_ms": start_ms - warmup_ms,
            "measurement_requests": len(measured),
            "measurement_users": len(users),
            "measurement_sessions": len(sessions),
            "warmup_requests": len(warmup),
            "warmup_users": len({row.tenant_id for row in warmup}),
            "warmup_sessions": len({row.session_id for row in warmup}),
        }
        candidate["score"] = (
            candidate["measurement_users"],
            candidate["measurement_sessions"],
            candidate["measurement_requests"],
        )
        candidates.append(candidate)
        if best is None or candidate["score"] > best["score"]:
            best = candidate

    if best is None or best["measurement_requests"] == 0:
        raise ValueError("original W1 time range contains no measurement requests")
    selected_start = best["measurement_start_ms"]
    selected_end = best["measurement_end_ms"]
    selected = [
        row
        for row in all_rows
        if best["warmup_start_ms"] <= row.started_at * 1000 < selected_end
    ]
    return selected, {
        **best,
        "score": list(best["score"]),
        "selection_rule": "maximize measurement users, then unique sessions, then request count; earliest start breaks ties",
        "candidate_count": len(candidates),
        "top_candidates": [
            {**candidate, "score": list(candidate["score"])}
            for candidate in sorted(
                candidates,
                key=lambda item: item["score"],
                reverse=True,
            )[:10]
        ],
        "measurement_request_ids": [
            row.invocation_id
            for row in selected
            if selected_start <= row.started_at * 1000 < selected_end
        ],
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()
