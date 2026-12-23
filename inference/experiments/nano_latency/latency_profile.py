"""Experiment-local CUDA timing; production source files are not patched."""

import functools
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import torch

_current = threading.local()
_verified_uploads = set()


def emit(kind, **fields):
    directory = Path(os.environ["MEMT_LATENCY_PROFILE_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else None
    record = dict(
        kind=kind, pid=os.getpid(), rank=rank, time_ns=time.time_ns(), **fields
    )
    with (directory / f"rank-{rank}-pid-{os.getpid()}.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")


def events():
    return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def digest(state):
    result = hashlib.sha256()
    for layer, tensor in sorted(state.items()):
        result.update(str(layer).encode())
        result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def install():
    from memt_sglang.models.common.hooks import MemoryHooks
    from memt_sglang.runtime.executor import MemoryRuntime
    from memt_sglang.runtime.state import StatePool

    if getattr(MemoryHooks, "_latency_instrumented", False):
        return
    MemoryHooks._latency_instrumented = True
    original_forward = MemoryHooks.forward
    original_layer = MemoryRuntime.run_layer
    original_host = StatePool._host
    original_upload = StatePool._upload

    @functools.wraps(original_forward)
    def forward(
        self, native_forward, input_ids, positions, forward_batch, *args, **kwargs
    ):
        rids = list(forward_batch.rids or [])
        selected = [
            rid for rid in rids if rid.startswith("memt|lat_") and "|commit:" in rid
        ]
        if not selected:
            return original_forward(
                self,
                native_forward,
                input_ids,
                positions,
                forward_batch,
                *args,
                **kwargs,
            )
        start, end = events()
        layers = []
        _current.layers = layers
        started = time.perf_counter_ns()
        start.record()
        success = False
        try:
            result = original_forward(
                self,
                native_forward,
                input_ids,
                positions,
                forward_batch,
                *args,
                **kwargs,
            )
            success = True
            return result
        finally:
            end.record()
            end.synchronize()
            wall_ms = (time.perf_counter_ns() - started) / 1e6
            _current.layers = None
            emit(
                "commit_forward",
                rids=selected,
                tokens=len(input_ids),
                success=success,
                cuda_ms=start.elapsed_time(end),
                wall_ms=wall_ms,
                memory_cuda_ms=sum(a.elapsed_time(b) for _, a, b in layers),
                layers=[
                    dict(layer=layer, cuda_ms=a.elapsed_time(b))
                    for layer, a, b in layers
                ],
            )

    @functools.wraps(original_layer)
    def layer(self, index, hidden, output, compute):
        active = getattr(_current, "layers", None)
        if active is None:
            return original_layer(self, index, hidden, output, compute)
        start, end = events()
        start.record()
        try:
            return original_layer(self, index, hidden, output, compute)
        finally:
            end.record()
            active.append((index, start, end))

    @functools.wraps(original_host)
    def host(self, session):
        device = next(iter(self.storage.values())).device
        if device.type != "cuda":
            return original_host(self, session)
        dirty = not self.is_clean(session)
        torch.cuda.current_stream(device).synchronize()
        start, end = events()
        started = time.perf_counter_ns()
        start.record()
        result = original_host(self, session)
        end.record()
        end.synchronize()
        wall_ms = (time.perf_counter_ns() - started) / 1e6
        emit(
            "writeback_copy",
            session=session,
            dirty=dirty,
            nbytes=self.session_bytes,
            wall_ms=wall_ms,
            cuda_ms=start.elapsed_time(end),
            cpu_pinned=all(tensor.is_pinned() for tensor in result.values()),
        )
        return result

    @functools.wraps(original_upload)
    def upload(self, slot, state):
        device = next(iter(self.storage.values())).device
        if device.type != "cuda":
            return original_upload(self, slot, state)
        torch.cuda.current_stream(device).synchronize()
        start, end = events()
        started = time.perf_counter_ns()
        start.record()
        result = original_upload(self, slot, state)
        end.record()
        end.synchronize()
        wall_ms = (time.perf_counter_ns() - started) / 1e6
        fields = {}
        # Verify a real round trip once per TP worker, outside the measured span.
        if os.getpid() not in _verified_uploads:
            expected = digest(state)
            actual = digest(
                {layer: tensor[slot] for layer, tensor in self.storage.items()}
            )
            fields.update(
                expected_sha256=expected,
                actual_sha256=actual,
                verified=expected == actual,
            )
            if actual != expected:
                raise RuntimeError("Restored Mem state differs from its CPU backing")
            _verified_uploads.add(os.getpid())
        emit(
            "restore_copy",
            slot=slot,
            nbytes=self.session_bytes,
            wall_ms=wall_ms,
            cuda_ms=start.elapsed_time(end),
            cpu_pinned=all(tensor.is_pinned() for tensor in state.values()),
            **fields,
        )
        return result

    MemoryHooks.forward = forward
    MemoryRuntime.run_layer = layer
    StatePool._host = host
    StatePool._upload = upload
