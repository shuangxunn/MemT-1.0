"""Fixed FP32 slots for published memory and transaction candidates."""

from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from math import prod
from time import perf_counter

import torch

from memt_sglang.protocol import CapacityError, SessionError


def state_bytes_per_session(layer_shapes: Mapping[int, tuple[int, ...]]) -> int:
    """Validate model-provided state geometry and count its FP32 storage."""
    if not layer_shapes or any(
        type(layer) is not int
        or layer < 0
        or not isinstance(shape, (tuple, list))
        or not shape
        or any(type(size) is not int or size < 1 for size in shape)
        for layer, shape in layer_shapes.items()
    ):
        raise ValueError(
            "Each memory layer requires a nonnegative ID and positive state shape"
        )
    return sum(prod(shape) * torch.float32.itemsize for shape in layer_shapes.values())


@dataclass
class CleanTask:
    slot: int
    version: int
    host: dict
    event: object
    start_event: object
    started: float
    error: str | None = None


class StatePool:
    """Worker-local storage managed by the session controller."""

    def __init__(
        self,
        layer_shapes: Mapping[int, tuple[int, ...]],
        *,
        max_sessions_per_rank: int,
        max_inflight_commits_per_rank: int,
        max_cpu_state_bytes: int | None = None,
        device: torch.device | str,
    ):
        if any(
            type(size) is not int or size < 1
            for size in (max_sessions_per_rank, max_inflight_commits_per_rank)
        ):
            raise ValueError("Session and commit capacities must be positive integers")
        self.session_bytes = state_bytes_per_session(layer_shapes)
        self.max_sessions = max_sessions_per_rank
        self.max_commits = max_inflight_commits_per_rank
        if max_cpu_state_bytes is None:
            max_cpu_state_bytes = 16 * self.max_sessions * self.session_bytes
        if type(max_cpu_state_bytes) is not int or max_cpu_state_bytes < 0:
            raise ValueError("CPU state capacity must be a nonnegative integer")
        self.max_cpu_state_bytes = max_cpu_state_bytes
        # One published slot per session and one candidate slot per transaction.
        count = self.max_sessions + self.max_commits
        self.capacity = count
        self.storage = {
            layer: torch.zeros((count, *shape), dtype=torch.float32, device=device)
            for layer, shape in layer_shapes.items()
        }
        self.sessions: dict[str, int] = {}
        self.cpu_sessions: dict[str, dict[int, torch.Tensor]] = {}
        self.zero_sessions = set()
        self.versions = {}
        self.cpu_versions = {}
        self.transferring = set()
        self.cleaning = {}
        self.clean_stream = None
        self.reconcile = None
        self.last_clean_error = None
        self.agree = None
        self.transfer_observer = None
        self.metrics = Counter(writeback_bytes=0, restore_bytes=0, clean_evictions=0)
        self._free = list(reversed(range(count)))

    @property
    def nbytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size() for tensor in self.storage.values()
        )

    @property
    def free_slots(self) -> int:
        return len(self._free)

    @property
    def cpu_state_bytes(self) -> int:
        return len(self.cpu_sessions) * self.session_bytes

    @property
    def reserved_clean_bytes(self):
        return len(self.cleaning) * self.session_bytes

    def _consensus(self, value):
        return self.reconcile(value) if self.reconcile is not None else [value]

    def start_clean(self, session, *, source_stream=None):
        """Start a versioned D2H, reserving backing capacity on every TP rank."""
        possible = (
            session in self.sessions
            and session not in self.cleaning
            and session not in self.transferring
            and not self.is_clean(session)
            and self.cpu_state_bytes + self.reserved_clean_bytes + self.session_bytes
            <= self.max_cpu_state_bytes
        )
        if not all(self._consensus(possible)):
            return False
        slot = self.sessions[session]
        device = next(iter(self.storage.values())).device
        event = start = None
        host = None
        error = None
        started = perf_counter()
        try:
            host = {
                layer: torch.empty_like(
                    tensor[slot], device="cpu", pin_memory=device.type == "cuda"
                )
                for layer, tensor in self.storage.items()
            }
            if device.type == "cuda":
                if self.clean_stream is None:
                    self.clean_stream = torch.cuda.Stream(device=device, priority=0)
                ready = torch.cuda.Event()
                ready.record(source_stream or torch.cuda.current_stream(device))
                start = torch.cuda.Event(enable_timing=True)
                event = torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(self.clean_stream):
                    self.clean_stream.wait_event(ready)
                    start.record()
                    for layer, tensor in self.storage.items():
                        host[layer].copy_(tensor[slot], non_blocking=True)
                    event.record()
            else:
                for layer, tensor in self.storage.items():
                    host[layer].copy_(tensor[slot])
        except Exception as exc:
            error = str(exc)
        errors = self._consensus(error)
        if any(e is not None for e in errors):
            # A peer may have enqueued copies. Retain its pinned destination until
            # they are drained, even if another rank could not allocate a buffer.
            if self.clean_stream is not None:
                self.clean_stream.synchronize()
            self.last_clean_error = next(e for e in errors if e is not None)
            self.metrics["background_failures"] += 1
            return False
        self.cleaning[session] = CleanTask(
            slot, self.versions[session], host, event, start, started
        )
        self.metrics["background_started"] += 1
        self.metrics["clean_reserved_peak_bytes"] = max(
            self.metrics["clean_reserved_peak_bytes"], self.reserved_clean_bytes
        )
        return True

    def poll_cleaning(self, only=None):
        """Nonblocking poll; a clean backup is published only after TP consensus."""
        for session, task in list(self.cleaning.items()):
            if only is not None and session != only:
                continue
            error = task.error
            try:
                ready = error is not None or task.event is None or task.event.query()
            except Exception as exc:
                ready, error = True, str(exc)
                task.error = error
            statuses = self._consensus((ready, error))
            if not all(item[0] for item in statuses):
                continue
            errors = [item[1] for item in statuses if item[1] is not None]
            valid = (
                self.sessions.get(session) == task.slot
                and self.versions.get(session) == task.version
            )
            valid = all(self._consensus(valid))
            if errors:
                # Do not drop a peer's host buffer while its DMA may still run.
                if self.clean_stream is not None:
                    self.clean_stream.synchronize()
                self.last_clean_error = errors[0]
                self.metrics["background_failures"] += 1
            elif valid:
                self.cpu_sessions[session] = task.host
                self.cpu_versions[session] = task.version
                self._record_transfer(session, "writeback_bytes")
                self.metrics["background_writeback_bytes"] += self.session_bytes
                self.metrics["background_completed"] += 1
                self.metrics["background_seconds"] += perf_counter() - task.started
                if task.event is not None:
                    self.metrics["background_cuda_ms"] += task.start_event.elapsed_time(
                        task.event
                    )
            else:
                self.metrics["background_invalidated"] += 1
            del self.cleaning[session]

    def wait_clean(self, session):
        task = self.cleaning.get(session)
        if task is None:
            return
        started = perf_counter()
        if task.event is not None:
            try:
                task.event.synchronize()
            except Exception as exc:
                task.error = str(exc)
        self.poll_cleaning(only=session)
        self.metrics["writeback_seconds"] += perf_counter() - started
        self.metrics["foreground_clean_waits"] += 1

    def cleaning_snapshot(self):
        return {
            "inflight": {
                s: {"slot": t.slot, "version": t.version}
                for s, t in self.cleaning.items()
            },
            "reserved_bytes": self.reserved_clean_bytes,
            "last_error": self.last_clean_error,
            "stream_priority": self.clean_stream.priority
            if self.clean_stream is not None
            else None,
        }

    def take_slot(self) -> int:
        if not self._free:
            raise CapacityError("No free MemT state slot")
        return self._free.pop()

    def return_slot(self, slot: int) -> None:
        for session, task in list(self.cleaning.items()):
            if task.slot == slot:
                self.wait_clean(session)
        if slot in self._free:
            raise RuntimeError("MemT slot returned twice")
        for tensor in self.storage.values():
            tensor[slot].zero_()
        self._free.append(slot)

    def ensure(self, session: str, *, source: str | None = None) -> None:
        if self.exists(session):
            raise SessionError("Session already exists")
        if source is not None and not self.exists(source):
            raise SessionError("Source session does not exist")
        slot = self.take_slot()

        def copy():
            if source is not None:
                if source in self.sessions:
                    for tensor in self.storage.values():
                        tensor[slot].copy_(tensor[self.sessions[source]])
                elif source in self.cpu_sessions:
                    self._upload(slot, self.cpu_sessions[source])

        try:
            self._checked(copy)
        except BaseException:
            self.return_slot(slot)
            raise
        self.sessions[session] = slot
        self.versions[session] = 0
        if source in self.cpu_sessions:
            self._record_transfer(source, "restore_bytes")
        if source is None or source in self.zero_sessions:
            self.zero_sessions.add(session)

    def spill(self, session: str) -> None:
        with self._transfer(session):
            self._spill(session)

    def _spill(self, session: str) -> None:
        """Copy a resident session to CPU and return its GPU slot."""
        if session not in self.sessions:
            raise SessionError("Session is not resident on GPU")
        self.wait_clean(session)
        clean = self.is_clean(session)
        if not clean:
            self._backing_room(exclude=(session,))
        slot = self.sessions[session]
        host_state = self._checked(lambda: None if clean else self._host(session))
        if not clean:
            self.cpu_sessions[session] = host_state
            self.cpu_versions[session] = self.versions[session]
            self._record_transfer(session, "writeback_bytes")
        else:
            self.metrics["clean_evictions"] += 1
        del self.sessions[session]
        self.return_slot(slot)

    def restore(self, session: str) -> None:
        with self._transfer(session):
            self._restore(session)

    def _restore(self, session: str) -> None:
        """Restore a CPU-backed session when a GPU slot is already free."""
        if session in self.sessions:
            return
        host_state = self.cpu_sessions.get(session)
        if host_state is None and session not in self.zero_sessions:
            raise SessionError("Session has no CPU-backed state")

        slot = self.take_slot()
        try:
            self._checked(
                lambda: (
                    self._upload(slot, host_state) if host_state is not None else None
                )
            )
        except BaseException:
            self.return_slot(slot)
            raise
        self.sessions[session] = slot
        if host_state is not None:
            self._record_transfer(session, "restore_bytes")

    def swap(self, session: str, victim: str) -> None:
        with self._transfer(session, victim):
            self._swap(session, victim)

    def _swap(self, session: str, victim: str) -> None:
        """Exchange a CPU-backed session with a resident session in one slot."""
        if session in self.sessions or not self.exists(session):
            raise SessionError("Session has no CPU-backed state")
        if victim not in self.sessions:
            raise SessionError("Eviction victim is not resident on GPU")
        self.wait_clean(victim)
        clean = self.is_clean(victim)
        if not clean and session not in self.cpu_sessions:
            self._backing_room(exclude=(victim,))
        slot = self.sessions[victim]
        victim_state = (
            self.cpu_sessions.get(victim)
            if clean
            else self._checked(lambda: self._host(victim))
        )
        if not clean:
            self.metrics["foreground_scratch_peak_bytes"] = max(
                self.metrics["foreground_scratch_peak_bytes"], self.session_bytes
            )

        def upload():
            if session in self.cpu_sessions:
                self._upload(slot, self.cpu_sessions[session])
            else:
                for tensor in self.storage.values():
                    tensor[slot].zero_()

        try:
            self._checked(upload)
        except BaseException:
            self._checked(
                lambda: (
                    self._upload(slot, victim_state)
                    if victim_state is not None
                    else self._zero_slot(slot)
                )
            )
            raise

        del self.sessions[victim]
        self.sessions[session] = slot
        if session in self.cpu_sessions:
            self._record_transfer(session, "restore_bytes")
        if not clean:
            self._drop_backup(session)
            self.cpu_sessions[victim] = victim_state
            self.cpu_versions[victim] = self.versions[victim]
            self._record_transfer(victim, "writeback_bytes")
        else:
            self.metrics["clean_evictions"] += 1

    def zero(self, session: str) -> None:
        self.wait_clean(session)
        if session in self.sessions:
            slot = self.sessions[session]
            for tensor in self.storage.values():
                tensor[slot].zero_()
        elif not self.exists(session):
            raise SessionError("Unknown session")
        self.mark_dirty(session)
        self.zero_sessions.add(session)

    def release(self, session: str) -> None:
        self.wait_clean(session)
        slot = self.sessions.pop(session, None)
        if slot is not None:
            self.return_slot(slot)
        self._drop_backup(session)
        self.zero_sessions.discard(session)
        self.versions.pop(session, None)

    def exists(self, session):
        return (
            session in self.sessions
            or session in self.cpu_sessions
            or session in self.zero_sessions
        )

    def _record_transfer(self, session, direction):
        self.metrics[direction] += self.session_bytes
        if self.transfer_observer is not None:
            self.transfer_observer(session, direction, self.session_bytes)

    def is_clean(self, session):
        return session in self.zero_sessions or (
            session in self.cpu_sessions
            and self.cpu_versions.get(session) == self.versions.get(session)
        )

    def mark_dirty(self, session):
        self.wait_clean(session)
        self.versions[session] = self.versions.get(session, 0) + 1
        self.zero_sessions.discard(session)
        self._drop_backup(session)

    def _drop_backup(self, session):
        self.cpu_sessions.pop(session, None)
        self.cpu_versions.pop(session, None)

    def _backing_room(self, *, exclude=()):
        if (
            self.cpu_state_bytes + self.reserved_clean_bytes + self.session_bytes
            <= self.max_cpu_state_bytes
        ):
            return
        for session in sorted(self.cpu_sessions):
            if session in self.sessions and session not in exclude:
                self._drop_backup(session)
                if (
                    self.cpu_state_bytes
                    + self.reserved_clean_bytes
                    + self.session_bytes
                    <= self.max_cpu_state_bytes
                ):
                    return
        raise CapacityError("CPU MemT state capacity exhausted")

    def _host(self, session):
        slot = self.sessions[session]
        started = perf_counter()
        try:
            return {
                layer: tensor[slot].detach().to(device="cpu", copy=True)
                for layer, tensor in self.storage.items()
            }
        finally:
            self.metrics["writeback_seconds"] += perf_counter() - started

    def _upload(self, slot, state):
        started = perf_counter()
        try:
            for layer, tensor in self.storage.items():
                tensor[slot].copy_(state[layer])
        finally:
            self.metrics["restore_seconds"] += perf_counter() - started

    def _zero_slot(self, slot):
        for tensor in self.storage.values():
            tensor[slot].zero_()

    def _checked(self, operation):
        error = None
        result = None
        try:
            result = operation()
            device = next(iter(self.storage.values())).device
            if device.type == "cuda":
                torch.cuda.current_stream(device).synchronize()
        except Exception as exc:
            error = exc
        if self.agree is not None:
            self.agree(error)
        elif error is not None:
            raise error
        return result

    @contextmanager
    def _transfer(self, *sessions):
        if any(s in self.transferring for s in sessions):
            raise SessionError("MemT session already transferring")
        self.transferring.update(sessions)
        try:
            yield
        finally:
            self.transferring.difference_update(sessions)
