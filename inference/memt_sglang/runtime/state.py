"""Fixed FP32 slots for published memory and transaction candidates."""

from collections.abc import Mapping
from contextlib import contextmanager
from math import prod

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
        self.agree = None
        self.transfer_observer = None
        self.metrics = {"writeback_bytes": 0, "restore_bytes": 0, "clean_evictions": 0}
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

    def take_slot(self) -> int:
        if not self._free:
            raise CapacityError("No free MemT state slot")
        return self._free.pop()

    def return_slot(self, slot: int) -> None:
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
                    for layer, tensor in self.storage.items():
                        tensor[slot].copy_(self.cpu_sessions[source][layer])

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

        clean = self.is_clean(victim)
        if not clean and session not in self.cpu_sessions:
            self._backing_room(exclude=(victim,))
        slot = self.sessions[victim]
        victim_state = self._checked(lambda: self._host(victim))

        def upload():
            if session in self.cpu_sessions:
                self._upload(slot, self.cpu_sessions[session])
            else:
                for tensor in self.storage.values():
                    tensor[slot].zero_()

        try:
            self._checked(upload)
        except BaseException:
            self._checked(lambda: self._upload(slot, victim_state))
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
        if session in self.sessions:
            slot = self.sessions[session]
            for tensor in self.storage.values():
                tensor[slot].zero_()
        elif not self.exists(session):
            raise SessionError("Unknown session")
        self.mark_dirty(session)
        self.zero_sessions.add(session)

    def release(self, session: str) -> None:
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
        self.versions[session] = self.versions.get(session, 0) + 1
        self.zero_sessions.discard(session)
        self._drop_backup(session)

    def _drop_backup(self, session):
        self.cpu_sessions.pop(session, None)
        self.cpu_versions.pop(session, None)

    def _backing_room(self, *, exclude=()):
        if self.cpu_state_bytes + self.session_bytes <= self.max_cpu_state_bytes:
            return
        for session in sorted(self.cpu_sessions):
            if session in self.sessions and session not in exclude:
                self._drop_backup(session)
                if (
                    self.cpu_state_bytes + self.session_bytes
                    <= self.max_cpu_state_bytes
                ):
                    return
        raise CapacityError("CPU MemT state capacity exhausted")

    def _host(self, session):
        slot = self.sessions[session]
        return {
            layer: tensor[slot].detach().to(device="cpu", copy=True)
            for layer, tensor in self.storage.items()
        }

    def _upload(self, slot, state):
        for layer, tensor in self.storage.items():
            tensor[slot].copy_(state[layer])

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
