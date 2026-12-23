"""Streaming transport and start-time-faithful FreeInference replay."""

from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local

from synthetic import next_context, prefix_for_input
from workload import ReplayRequest

from memt_sglang.client.native import NativeClient


class StreamingTransport:
    """NativeClient transport that captures first-token and final Mem timings."""

    def __init__(self, base_url: str, *, timeout: float = 3600):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.local = local()

    def set_scheduled_arrival(self, timestamp: float):
        self.local.scheduled_arrival = timestamp

    def __call__(self, payload: dict) -> dict:
        request_started = time.monotonic()
        scheduled = getattr(self.local, "scheduled_arrival", request_started)
        body = dict(payload)
        body["stream"] = True
        body["sampling_params"] = {**body["sampling_params"], "ignore_eos": True}
        request = urllib.request.Request(
            self.base_url + "/generate",
            data=json.dumps(body, separators=(",", ":")).encode(),
            headers={"Content-Type": "application/json"},
        )
        first_token = None
        terminal = None
        terminal_event_monotonic = None
        terminal_event_unix_ns = None
        try:
            response = urllib.request.urlopen(request, timeout=self.timeout)
        except urllib.error.HTTPError as error:
            raise RuntimeError(error.read().decode(errors="replace")) from error

        with response:
            for raw in response:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(json.dumps(event["error"], ensure_ascii=False))
                token_ids = event.get("output_ids") or []
                if token_ids and first_token is None:
                    first_token = time.monotonic()
                if event.get("meta_info", {}).get("finish_reason") is not None:
                    terminal = event
                    # This terminal frame is emitted by our inference service
                    # after the request has completed. Keep its time as the
                    # request end and never use a trace end_ms.
                    terminal_event_monotonic = time.monotonic()
                    terminal_event_unix_ns = time.time_ns()

        if not isinstance(terminal, dict):
            raise RuntimeError("stream ended without a terminal event")
        terminal["_scheduled_arrival_monotonic"] = scheduled
        terminal["_request_started_monotonic"] = request_started
        terminal["_first_token_monotonic"] = first_token
        terminal["_service_completion_monotonic"] = terminal_event_monotonic
        terminal["_service_completion_unix_ns"] = terminal_event_unix_ns
        return terminal


def _record_result(
    request: ReplayRequest,
    result: dict | None,
    error: BaseException | None,
) -> dict:
    row = {
        "invocation_id": request.invocation_id,
        "tenant_id": request.tenant_id,
        "user_id": request.user_id,
        "session_id": request.session_id,
        "source_model": request.source_model,
        "provider": request.provider,
        "turn_id": request.turn_id,
        "is_measurement": request.is_measurement,
        "source_input_tokens": request.source_input_tokens,
        "source_output_tokens": request.source_output_tokens,
        "cached_tokens": request.cached_tokens,
        "source_ttft_seconds": request.source_ttft_seconds,
        "input_tokens_sent": request.input_tokens,
        "output_tokens_target": request.output_tokens,
        "context_clipped": request.context_clipped,
        "ok": error is None,
    }
    if error is not None:
        row["error"] = f"{type(error).__name__}: {error}"
        return row

    meta = result.get("meta_info", {})
    sent = result.get("_request_started_monotonic")
    first = result.get("_first_token_monotonic")
    scheduled = result.get("_scheduled_arrival_monotonic")
    completion = result.get("_service_completion_monotonic")
    row.update(
        server_ttft_seconds=None if first is None or sent is None else first - sent,
        ttft_seconds=None if first is None or scheduled is None else first - scheduled,
        client_queue_seconds=None
        if sent is None or scheduled is None
        else sent - scheduled,
        system_duration_seconds=None
        if completion is None or scheduled is None
        else completion - scheduled,
        system_service_seconds=None
        if completion is None or sent is None
        else completion - sent,
        completed_at_unix_ns=result.get("_service_completion_unix_ns"),
        completion_time_basis="inference_service_terminal_sse_event",
        response_tokens_actual=len(result.get("output_ids") or []),
        finish_reason=meta.get("finish_reason"),
        memt_mem=result.get("memt_mem", {}),
    )
    return row


def _reset_retained_kv(client: NativeClient, session: str) -> None:
    """Clear a retained native prefix while preserving the Mem session."""
    with client.lease(session) as lease:
        client.control(session, "kv_reset", lease=lease)


async def replay_open_loop(
    requests: list[ReplayRequest],
    *,
    client: NativeClient,
    transport: StreamingTransport,
    output_file: Path,
    synthetic_token_id: int,
    max_client_workers: int = 128,
    retain_kv: bool = False,
    progress=None,
) -> list[dict]:
    """Dispatch each request at its scaled arrival; serialize same-session use."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=max_client_workers)
    origin = loop.time()
    session_locks = defaultdict(asyncio.Lock)
    last_index = {}
    for index, request in enumerate(requests):
        last_index[request.session_id] = index
    created = set()
    contexts = {}
    results = [None] * len(requests)
    completed = 0
    last_update = time.monotonic()

    def do_query(request: ReplayRequest, scheduled: float, input_ids: list[int]):
        transport.set_scheduled_arrival(scheduled)
        return client.query(
            request.session_id,
            input_ids,
            max_new_tokens=request.output_tokens,
            sampling={"temperature": 0},
        )

    async def one(index: int, request: ReplayRequest):
        nonlocal completed, last_update
        await asyncio.sleep(max(0.0, origin + request.arrival_seconds - loop.time()))
        scheduled = origin + request.arrival_seconds
        async with session_locks[request.session_id]:
            result = None
            error = None
            prefix_clipped = 0
            prefix_missing = False
            try:
                if request.session_id not in created:
                    await asyncio.to_thread(
                        client.create_session,
                        request.session_id,
                        tenant_id=request.tenant_id,
                        retain_kv=retain_kv,
                    )
                    created.add(request.session_id)
                previous = contexts.get(request.session_id)
                prefix_missing = request.turn_id > 0 and previous is None
                input_ids, input_chunks, prefix_clipped = prefix_for_input(
                    previous,
                    input_tokens=request.input_tokens,
                    filler_token_id=synthetic_token_id,
                )
                if retain_kv and previous is not None:
                    previous_length = sum(
                        value if kind == "fill" else len(value)
                        for kind, value in previous
                    )
                    if request.input_tokens <= previous_length:
                        # The trace has one shrinking prompt. Clear the
                        # retained native context, then replay this request
                        # from a fresh synthetic prompt.
                        await asyncio.to_thread(
                            _reset_retained_kv, client, request.session_id
                        )
                        input_ids, input_chunks, prefix_clipped = prefix_for_input(
                            None,
                            input_tokens=request.input_tokens,
                            filler_token_id=synthetic_token_id,
                        )
                result = await loop.run_in_executor(
                    executor, do_query, request, scheduled, input_ids
                )
                contexts[request.session_id] = next_context(
                    input_chunks, result.get("output_ids", [])
                )
            except BaseException as exc:
                error = exc
            if (
                index == last_index[request.session_id]
                and request.session_id in created
            ):
                try:
                    await asyncio.to_thread(client.close, request.session_id)
                    created.remove(request.session_id)
                    contexts.pop(request.session_id, None)
                except BaseException as exc:
                    if error is None:
                        error = exc
            row = _record_result(request, result, error)
            row["synthetic_prefix_clipped_tokens"] = prefix_clipped
            row["synthetic_prefix_missing"] = prefix_missing
            results[index] = row
            with output_file.open("a", encoding="utf-8") as output:
                output.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
            completed += 1
            if progress and (
                completed % 100 == 0 or time.monotonic() - last_update >= 15
            ):
                progress({"completed": completed, "total": len(requests)})
                last_update = time.monotonic()

    try:
        await asyncio.gather(*(one(i, request) for i, request in enumerate(requests)))
    finally:
        executor.shutdown(wait=True, cancel_futures=False)
    return results


async def run_saturated_probe(
    session_rows,
    length_rows,
    *,
    client: NativeClient,
    transport: StreamingTransport,
    warmup_seconds: float,
    measurement_seconds: float,
    concurrency: int,
    output_file: Path,
    synthetic_token_id: int,
    progress=None,
) -> dict:
    """Measure saturated completion throughput with bounded outstanding work.

    The replay uses up to ``concurrency`` independent requests, no unbounded
    client-side backlog, and a round-robin queue over the source peak-live
    session cohort. Measurement throughput counts completions in its interval.
    """
    if not session_rows or not length_rows:
        raise ValueError("saturation probe needs sessions and length samples")
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=max(64, concurrency * 2))
    transport.set_scheduled_arrival(loop.time())
    queue = asyncio.Queue()
    for source in session_rows:
        await asyncio.to_thread(
            client.create_session,
            source.session_id,
            tenant_id=source.tenant_id,
        )
        await queue.put(source)

    output_rows = []
    stop_at = None
    measurement_start = None
    measurement_end = None
    completed_in_measurement = 0
    sample_buckets = []
    sample_completed = 0
    next_length = 0

    def do_query(source, sample, scheduled):
        transport.set_scheduled_arrival(scheduled)
        return client.query(
            source.session_id,
            [synthetic_token_id] * sample.input_tokens,
            max_new_tokens=sample.output_tokens,
            sampling={"temperature": 0},
        )

    async def worker(worker_id: int):
        nonlocal completed_in_measurement, sample_completed, next_length
        while True:
            now = loop.time()
            if stop_at is not None and now >= stop_at:
                return
            source = await queue.get()
            index = next_length
            next_length += 1
            sample = length_rows[index % len(length_rows)]
            scheduled = loop.time()
            try:
                result = await loop.run_in_executor(
                    executor, do_query, source, sample, scheduled
                )
                row = _record_result(sample, result, None)
                row.update(
                    invocation_id=f"calibration-{len(output_rows)}",
                    user_id=source.user_id,
                    session_id=source.session_id,
                    tenant_id=source.tenant_id,
                    calibration_sample_invocation_id=sample.invocation_id,
                )
                row["worker"] = worker_id
                completed = loop.time()
                if measurement_start is not None and completed >= measurement_start:
                    if completed < measurement_end:
                        completed_in_measurement += 1
                        sample_completed += 1
            except BaseException as error:
                row = _record_result(sample, None, error)
                completed = loop.time()
            output_rows.append(row)
            with output_file.open("a", encoding="utf-8") as output:
                output.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
            await queue.put(source)

    tasks = [asyncio.create_task(worker(i)) for i in range(concurrency)]
    run_start = loop.time()
    measurement_start = run_start + warmup_seconds
    measurement_end = measurement_start + measurement_seconds
    stop_at = measurement_end
    try:
        last_bucket = measurement_start
        while loop.time() < measurement_end:
            await asyncio.sleep(min(10, measurement_end - loop.time()))
            now = loop.time()
            if now - last_bucket >= 60:
                sample_buckets.append(
                    {
                        "start_seconds": last_bucket - measurement_start,
                        "end_seconds": min(60, now - last_bucket),
                        "completed": sample_completed,
                        "completion_rate_rps": sample_completed
                        / min(60, now - last_bucket),
                    }
                )
                sample_completed = 0
                last_bucket = now
                if progress:
                    progress(
                        {
                            "warmup_elapsed_seconds": max(
                                0, min(warmup_seconds, now - run_start)
                            ),
                            "measurement_elapsed_seconds": max(
                                0, min(measurement_seconds, now - measurement_start)
                            ),
                            "measurement_completions": completed_in_measurement,
                        }
                    )
        await asyncio.gather(*tasks)
    finally:
        for source in session_rows:
            try:
                await asyncio.to_thread(client.close, source.session_id)
            except Exception:
                pass
        executor.shutdown(wait=True, cancel_futures=False)

    successful = sum(row.get("ok", False) for row in output_rows)
    return {
        "warmup_seconds": warmup_seconds,
        "measurement_seconds": measurement_seconds,
        "completed_requests_in_measurement": completed_in_measurement,
        "sustainable_rate_rps": completed_in_measurement / measurement_seconds,
        "probe_total_completions_after_start": successful,
        "workers": concurrency,
        "source_peak_live_session_count": len(session_rows),
        "completion_rate_60s_buckets": sample_buckets,
    }
