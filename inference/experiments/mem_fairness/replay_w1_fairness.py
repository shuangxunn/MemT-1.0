"""Replay the exact W1 trace segment using the Mem tenant admission policy."""

import argparse
import hashlib
import heapq
import io
import json
import math
import statistics
from collections import Counter, defaultdict, deque
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import zstandard

from memt_sglang.runtime.config import RuntimeConfig
from memt_sglang.runtime.fairness import MemFairness, SlotWait

BEIJING = ZoneInfo("Asia/Shanghai")
WARMUP_START_MS = int(datetime(2026, 6, 21, 18, 5, tzinfo=BEIJING).timestamp() * 1000)
WINDOW_START_MS = int(datetime(2026, 6, 21, 18, 35, tzinfo=BEIJING).timestamp() * 1000)
WINDOW_END_MS = int(datetime(2026, 6, 21, 19, 35, tzinfo=BEIJING).timestamp() * 1000)
EXPECTED_TRACE_SHA256 = (
    "6febe1f01df542cae13daa2e509d22d1a86b78b22bfad21ef4f44b027c549e53"
)


class ReplayPool:
    """Metadata-only pool: W1 supplies residency and pins, not tensor writes."""

    def __init__(self, replay):
        self.replay = replay
        self.capacity = replay.slots
        self.sessions = replay.resident
        self.transferring = set()

    @property
    def free_slots(self):
        return self.capacity - len(self.sessions)

    def is_clean(self, session):
        # Keep the original W1 LRU convention: no write/read operation or
        # backup-version labels are inferred from this trace.
        return False


class ReplaySessions:
    def __init__(self, replay):
        self.replay = replay
        self.pool = ReplayPool(replay)
        self.tenants = replay.tenants
        self.last_used = replay.last_used
        self.transactions = {}

    @property
    def requests(self):
        return {
            session: SimpleNamespace(request=SimpleNamespace(session=session))
            for session in self.replay.active
        }

    def has_active_request(self, session):
        return self.replay.active.get(session, 0) > 0


def percentile(values, fraction):
    values = sorted(v for v in values if v is not None)
    return values[max(0, math.ceil(fraction * len(values)) - 1)] if values else None


def session_key(account, session):
    return f"{account}\0{session}"


def collect_events(path):
    events = []
    first_seen = {}
    accounts = set()
    trace_order = 0
    with path.open("rb") as compressed:
        reader = io.BufferedReader(
            zstandard.ZstdDecompressor().stream_reader(compressed)
        )
        while line := reader.readline():
            if not line.strip():
                continue
            row = json.loads(line)
            account = str(row["user_id"])
            session = session_key(account, str(row["session_id"]))
            for request in row.get("requests", []):
                start_ms = request.get("start_ms")
                if type(start_ms) is not int or start_ms >= WINDOW_END_MS:
                    trace_order += 1
                    continue
                first_seen[session] = min(first_seen.get(session, start_ms), start_ms)
                if start_ms >= WARMUP_START_MS:
                    events.append(
                        {
                            "start_ms": start_ms,
                            "end_ms": request.get("end_ms"),
                            "account": account,
                            "session": session,
                            "trace_order": trace_order,
                        }
                    )
                    accounts.add(account)
                trace_order += 1

    account_names = {
        account: f"U{index + 1}"
        for index, account in enumerate(
            sorted(
                accounts, key=lambda value: hashlib.sha256(value.encode()).hexdigest()
            )
        )
    }
    # Keep account_names available for session to owner lookup while labeling events.
    reverse_names = dict(account_names)
    for event in events:
        account = event.pop("account")
        event["tenant"] = reverse_names[account]
        end_ms = event["end_ms"]
        event["duration_ms"] = (
            max(0, end_ms - event["start_ms"]) if type(end_ms) is int else 0
        )
    events.sort(key=lambda event: (event["start_ms"], event["trace_order"]))
    replay_sessions = {event["session"] for event in events}
    preexisting = {
        session
        for session, first_ms in first_seen.items()
        if session in replay_sessions and first_ms < WARMUP_START_MS
    }
    warmup = [event for event in events if event["start_ms"] < WINDOW_START_MS]
    measured = [event for event in events if event["start_ms"] >= WINDOW_START_MS]
    return warmup, measured, preexisting, reverse_names, first_seen


class Replay:
    def __init__(
        self,
        *,
        mode,
        slots,
        cpu_capacity,
        alpha=1.0,
        horizon_ms=120_000,
        quantum_ms=1_000,
    ):
        self.mode = mode
        self.slots = slots
        self.cpu_capacity = cpu_capacity
        self.alpha = alpha
        self.horizon_ms = horizon_ms
        self.quantum_ms = quantum_ms
        self.logical = set()
        self.cpu = set()
        self.resident = {}  # session -> admission/residency timestamp
        self.last_used = {}
        self.accessed = {}
        self.tenants = {}
        self.sequence = 0
        self.active = Counter()
        self.active_heap = []
        self.pending = []
        self.pending_sequence = 0
        self.now = WARMUP_START_MS
        self.history = deque()
        self.slot_seconds = Counter()
        self.counters = defaultdict(Counter)
        self.wait_ms = defaultdict(list)
        self.capacity_errors = []
        self.overlaps = 0
        self.serialized_arrivals = 0
        self.records = []
        self.transitions = []
        self.admitted = set()
        self.source_intervals = defaultdict(list)
        self.policy = None
        if mode == "fairness":
            self.policy = MemFairness(
                ReplaySessions(self),
                RuntimeConfig(
                    fairness_alpha=alpha,
                    active_window_seconds=horizon_ms / 1000,
                    min_residency_seconds=quantum_ms / 1000,
                ),
                clock=lambda: Fraction(self.now - WARMUP_START_MS, 1000),
            )

    def resident_counts(self):
        return Counter(self.tenants[session] for session in self.resident)

    def _integrate(self, until):
        if until <= self.now:
            return
        old_counts = self.resident_counts()
        if self.mode == "fairness":
            if self.history and self.history[-1][2] == old_counts:
                old_start, _, counts = self.history.pop()
                self.history.append((old_start, until, counts))
            else:
                self.history.append((self.now, until, old_counts))
            cutoff = until - self.horizon_ms
            while self.history and self.history[0][1] <= cutoff:
                self.history.popleft()
        left = max(self.now, WINDOW_START_MS)
        right = min(until, WINDOW_END_MS)
        if right > left:
            seconds = (right - left) / 1000
            for tenant, count in old_counts.items():
                self.slot_seconds[tenant] += seconds * count
        self.now = until
        if self.policy is not None:
            self.policy.account()

    def slot_time_window(self):
        if self.policy is not None:
            return self.policy.slot_times()
        cutoff = self.now - self.horizon_ms
        total = Counter()
        for start, end, counts in self.history:
            duration = end - max(start, cutoff)
            if duration > 0:
                for tenant, count in counts.items():
                    total[tenant] += duration * count
        return total

    @staticmethod
    def lru_victim(candidates, last_used):
        candidates = list(candidates)
        return (
            min(candidates, key=lambda session: (last_used[session], session))
            if candidates
            else None
        )

    def fairness_victim(self, requester):
        self._sync_policy()
        _, shares, bounds = self.policy.shares()
        counts = self.policy.counts()
        try:
            victim = self.policy.victims(requester, 1, time_share=True)[0]
        except SlotWait:
            return None, None
        donor = self.tenants[victim]
        reason = (
            "stale"
            if donor not in shares
            else "own_tenant"
            if donor == requester
            else "cross_tenant"
        )
        if donor != requester and donor in shares:
            assert counts[donor] - 1 >= bounds[donor]
        assert not self.active.get(victim, 0)
        assert self.now - self.resident[victim] >= self.quantum_ms
        return victim, reason

    def _sync_policy(self):
        self.policy.pending = {
            str(item["sequence"]): (item["tenant"], item["session"], False)
            for item in self.pending
        }
        self.policy.resident_since = {
            session: Fraction(at - WARMUP_START_MS, 1000)
            for session, at in self.resident.items()
        }

    def _account(self):
        if self.policy is not None:
            self.policy.account()
        assert len(self.resident) <= self.slots
        assert len(self.cpu) <= self.cpu_capacity
        assert not self.cpu.intersection(self.resident)
        assert self.logical == set(self.resident) | self.cpu
        assert set(self.active).issubset(self.resident)

    def _expire_active(self):
        while self.active_heap and self.active_heap[0][0] <= self.now:
            _, session, _ = heapq.heappop(self.active_heap)
            if self.active.get(session, 0):
                self.active[session] -= 1
                if not self.active[session]:
                    del self.active[session]
                if self.policy is not None:
                    # Match WorkerSessions.fence: completion is foreground
                    # activity; polling/status is not.
                    self._touch({"session": session, "tenant": self.tenants[session]})

    def _next_boundary(self, target=None):
        values = [target] if target is not None and target > self.now else []
        if self.active_heap:
            values.append(self.active_heap[0][0])
        if self.mode == "fairness":
            values.extend(
                resident_at + self.quantum_ms
                for resident_at in self.resident.values()
                if resident_at + self.quantum_ms > self.now
            )
            cutoff = self.now - self.horizon_ms
            values.extend(
                at + self.horizon_ms for at in self.accessed.values() if at > cutoff
            )
        return min(values) if values else None

    def _admit(self, item, victim=None, reason=None):
        session = item["session"]
        tenant = item["tenant"]
        actual_outcome = (
            "hit"
            if session in self.resident
            else "miss"
            if session in self.logical
            else "allocation"
        )
        if victim is not None:
            if len(self.cpu) >= self.cpu_capacity and session not in self.cpu:
                return False
            del self.resident[victim]
            self.cpu.discard(session)
            self.cpu.add(victim)
            if item["measured"]:
                self.counters[self.tenants[victim]]["evictions"] += 1
                self.counters[self.tenants[victim]][f"evictions_{reason}"] += 1

        outcome = item["arrival_outcome"]
        if session in self.cpu:
            self.cpu.remove(session)
        if session not in self.logical:
            self.logical.add(session)
        if session not in self.resident:
            self.resident[session] = self.now
        self._touch(item)
        if item["measured"]:
            self.counters[tenant][outcome] += 1
            self.wait_ms[tenant].append(self.now - item["arrival_ms"])
            self.counters[tenant]["actual_" + actual_outcome] += 1
        if item["duration_ms"] > 0:
            self.active[session] += 1
            self.pending_sequence += 1
            heapq.heappush(
                self.active_heap,
                (self.now + item["duration_ms"], session, self.pending_sequence),
            )
        record = {
            "trace_order": item["trace_order"],
            "tenant": tenant,
            "session": session,
            "arrival_ms": item["arrival_ms"],
            "source_end_ms": item["end_ms"],
            "service_duration_ms": item["duration_ms"],
            "admitted_ms": self.now,
            "completion_ms": self.now + item["duration_ms"],
            "admission_wait_ms": self.now - item["arrival_ms"],
            "arrival_outcome": outcome,
            "actual_outcome": actual_outcome,
            "measured": item["measured"],
            "victim": victim,
            "reason": reason,
            "resident_counts_after": dict(self.resident_counts()),
        }
        self.records.append(record)
        assert item["trace_order"] not in self.admitted
        self.admitted.add(item["trace_order"])
        self._account()
        return True

    def _try_item(self, item):
        session = item["session"]
        tenant = item["tenant"]
        if self.active.get(session, 0):
            return False
        if session in self.resident:
            return self._admit(item)
        if len(self.resident) < self.slots:
            return self._admit(item)
        victim, reason = self.fairness_victim(tenant)
        if victim is None:
            return False
        return self._admit(item, victim=victim, reason=reason)

    def _drain(self):
        if self.mode != "fairness":
            return
        while self.pending:
            self._sync_policy()
            tickets = {str(item["sequence"]): item for item in self.pending}
            ordered = [tickets[ticket] for ticket in self.policy.order(tickets)]
            admitted = None
            blocked_tenants = set()
            for item in ordered:
                if item["tenant"] in blocked_tenants:
                    continue
                if self._try_item(item):
                    admitted = item
                    break
                blocked_tenants.add(item["tenant"])
            if admitted is None:
                return
            self.pending.remove(admitted)
            self._sync_policy()

    def _touch(self, event):
        session = event["session"]
        self.tenants[session] = event["tenant"]
        self.accessed[session] = self.now
        self.sequence += 1
        self.last_used[session] = self.sequence
        if self.policy is not None:
            self.policy.touch(session)

    def _legacy_access(self, event, *, measured):
        session = event["session"]
        tenant = event["tenant"]
        if self.active.get(session, 0):
            self.overlaps += 1
            if measured:
                self.counters[tenant]["overlap"] += 1
            return
        if session not in self.logical:
            outcome = "allocation"
        elif session not in self.resident:
            outcome = "miss"
        else:
            outcome = "hit"

        victim = None
        if session not in self.resident and len(self.resident) >= self.slots:
            victim = self.lru_victim(
                (s for s in self.resident if not self.active.get(s, 0)), self.last_used
            )
            if victim is None or len(self.cpu) >= self.cpu_capacity:
                self._capacity_error(event, measured)
                return
            del self.resident[victim]
            self.cpu.add(victim)
            if measured:
                self.counters[self.tenants[victim]]["evictions"] += 1

        self._touch(event)
        self.logical.add(session)
        self.cpu.discard(session)
        self.resident[session] = self.now
        if measured:
            self.counters[tenant][outcome] += 1
        end = event.get("end_ms")
        if type(end) is int and end > self.now:
            self.active[session] += 1
            self.pending_sequence += 1
            heapq.heappush(self.active_heap, (end, session, self.pending_sequence))

    def _capacity_error(self, event, measured):
        if measured:
            self.counters[event["tenant"]]["capacity_error"] += 1
        self.capacity_errors.append(
            {
                "tenant": event["tenant"],
                "start_ms": event["start_ms"],
                "session": event["session"],
                "resident_sessions": sorted(self.resident),
                "cpu_backed_sessions": len(self.cpu),
            }
        )

    def access(self, event, *, measured):
        if self.mode == "legacy":
            self._legacy_access(event, measured=measured)
            return

        session = event["session"]
        was_active = self.active.get(session, 0) > 0
        outcome = (
            "hit"
            if session in self.resident
            else "miss"
            if session in self.logical
            else "allocation"
        )
        self._touch(event)
        item = {
            **event,
            "arrival_ms": self.now,
            "arrival_outcome": outcome,
            "measured": measured,
            "sequence": self.pending_sequence + 1,
        }
        if was_active or session not in self.resident:
            self.pending_sequence += 1
            item["sequence"] = self.pending_sequence
            self.pending.append(item)
            if measured:
                self.counters[event["tenant"]]["queued_requests"] += 1
            self._drain()
        else:
            self._admit(item)
        if was_active:
            self.serialized_arrivals += 1
            if measured:
                self.counters[event["tenant"]]["serialized_arrivals"] += 1

    def advance_to(self, target):
        self._expire_active()
        self._drain()
        while self.now < target:
            boundary = self._next_boundary(target)
            if boundary is None:
                self._integrate(target)
                break
            self._integrate(boundary)
            self._expire_active()
            self._drain()
        if self.now == target:
            self._expire_active()
            self._drain()

    def _measured_users(self, users):
        result = {}
        total_slot_seconds = sum(self.slot_seconds.values())
        for tenant in sorted(users.values()):
            values = self.counters[tenant]
            denominator = values["hit"] + values["miss"]
            waits = self.wait_ms[tenant]
            result[tenant] = {
                "requests": sum(
                    values[k] for k in ("hit", "miss", "allocation", "capacity_error")
                ),
                "hits": values["hit"],
                "restoration_misses": values["miss"],
                "first_touch_allocations": values["allocation"],
                "capacity_errors": values["capacity_error"],
                "overlapping_session_requests": values["overlap"],
                "restored_state_hit_rate": values["hit"] / denominator
                if denominator
                else None,
                "slot_seconds": self.slot_seconds[tenant],
                "slot_time_share": self.slot_seconds[tenant] / total_slot_seconds
                if total_slot_seconds
                else None,
                "admission_queue_entries": values["queued_requests"],
                "admission_wait_ms_total": sum(waits),
                "admission_wait_positive_requests": sum(wait > 0 for wait in waits),
                "admission_wait_ms_max": max(waits) if waits else None,
                "admission_wait_ms_p50": statistics.median(waits) if waits else None,
                "admission_wait_ms_p95": percentile(waits, 0.95),
                "evictions": values["evictions"],
                "stale_evictions": values["evictions_stale"],
                "cross_tenant_evictions": values["evictions_cross_tenant"],
                "own_tenant_evictions": values["evictions_own_tenant"],
                "serialized_arrivals": values["serialized_arrivals"],
                "actual_admission_hits": values["actual_hit"],
                "actual_restorations": values["actual_miss"],
                "actual_allocations": values["actual_allocation"],
            }
        return result


def replay_trace(args, mode):
    trace = Path(args.trace)
    digest = hashlib.sha256(trace.read_bytes()).hexdigest()
    if digest != EXPECTED_TRACE_SHA256:
        raise ValueError(f"Trace SHA-256 mismatch: {digest}")
    warmup, measured, preexisting, users, first_seen = collect_events(trace)
    replay = Replay(
        mode=mode,
        slots=6 if mode == "legacy" else args.slots,
        cpu_capacity=args.cpu_capacity,
        alpha=args.alpha,
        horizon_ms=args.horizon_seconds * 1000,
        quantum_ms=args.quantum_seconds * 1000,
    )
    replay.logical.update(preexisting)
    replay.cpu.update(preexisting)

    for event in warmup:
        replay.advance_to(event["start_ms"])
        replay.access(event, measured=False)
    replay.advance_to(WINDOW_START_MS)

    for event in measured:
        replay.advance_to(event["start_ms"])
        replay.access(event, measured=True)

    if mode == "fairness":
        while replay.pending:
            boundary = replay._next_boundary()
            if boundary is None:
                raise RuntimeError(
                    "Queued W1 requests made no progress after all H/Q/completion boundaries"
                )
            replay.advance_to(boundary)
    replay.advance_to(WINDOW_END_MS)
    if mode == "fairness":
        assert len(replay.records) == len(warmup) + len(measured)
        assert len(replay.admitted) == len(warmup) + len(measured)
        assert {r["trace_order"] for r in replay.records} == {
            e["trace_order"] for e in warmup + measured
        }
        replay._account()

    requested = Counter(event["tenant"] for event in measured)
    for tenant, count in requested.items():
        measured_count = sum(
            replay.counters[tenant][key]
            for key in ("hit", "miss", "allocation", "capacity_error", "overlap")
        )
        if measured_count != count:
            raise AssertionError(
                f"{tenant} request accounting mismatch: {measured_count} != {count}"
            )

    return {
        "trace_sha256": digest,
        "timezone": "Asia/Shanghai",
        "warmup_start": datetime.fromtimestamp(
            WARMUP_START_MS / 1000, BEIJING
        ).isoformat(),
        "measurement_start": datetime.fromtimestamp(
            WINDOW_START_MS / 1000, BEIJING
        ).isoformat(),
        "measurement_end": datetime.fromtimestamp(
            WINDOW_END_MS / 1000, BEIJING
        ).isoformat(),
        "warmup_requests": len(warmup),
        "measurement_requests": len(measured),
        "measurement_users": len(users),
        "measurement_sessions": len({event["session"] for event in measured}),
        "preexisting_sessions_at_warmup_start": len(preexisting),
        "daily_shard_unique_sessions": len(first_seen),
        "logical_sessions_in_replay_windows": len(
            {event["session"] for event in warmup + measured}
        ),
        "gpu_slots": replay.slots,
        "cpu_state_capacity_sessions": args.cpu_capacity,
        "max_cpu_state_bytes": args.cpu_capacity * 40 * 1024 * 1024,
        "source_policy_module": "memt_sglang.runtime.fairness.MemFairness",
        "source_policy_sha256": hashlib.sha256(
            Path(__file__)
            .resolve()
            .parents[2]
            .joinpath("memt_sglang/runtime/fairness.py")
            .read_bytes()
        ).hexdigest(),
        "replay_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "policy": (
            {
                "name": "MemFairness_equal_weight_W1",
                "alpha": args.alpha,
                "active_window_seconds": args.horizon_seconds,
                "minimum_residency_seconds": args.quantum_seconds,
                "tenant_weights": {tenant: 1 for tenant in sorted(users.values())},
                "slot_count_M": args.slots,
            }
            if mode == "fairness"
            else {
                "name": "legacy_global_lru",
                "alpha": None,
                "active_window_seconds": None,
                "minimum_residency_seconds": 0,
                "slot_count_M": 6,
            }
        ),
        "global_capacity_errors": sum(
            replay.counters[u]["capacity_error"] for u in users.values()
        ),
        "global_capacity_error_events": replay.capacity_errors,
        "global_overlapping_session_requests": replay.overlaps,
        "global_serialized_arrivals": replay.serialized_arrivals,
        "global_admission_queue_entries": sum(
            replay.counters[u]["queued_requests"] for u in users.values()
        ),
        "global_admission_wait_ms_total": sum(
            sum(replay.wait_ms[u]) for u in users.values()
        ),
        "global_admission_wait_positive_requests": sum(
            wait > 0 for waits in replay.wait_ms.values() for wait in waits
        ),
        "request_accounting_verified": True,
        "request_records": replay.records,
        "users": replay._measured_users(users),
        "method": (
            "Offline chronological replay of the same W1 warmup and measurement segment. "
            "Each original request start_ms/end_ms duration and account/session ownership is preserved; "
            "if capacity admission waits, execution starts at admission and the original service duration "
            "is added, so later completion pins shift by the admission wait. Outstanding request intervals "
            "pin their Mem slot. Admission uses free slots, stale-tenant victims, weighted entitlement "
            "donors, then same-tenant LRU, and otherwise queues. Donors retain their integer guarantee. "
            "Victims must be resident for Q. MemFairness.victims and MemFairness.order are used directly; "
            "waiters follow least H-window slot-time/weight and per-tenant FIFO. Request admission and "
            "completion count as foreground activity as in WorkerSessions; hits do not restart Q. "
            "The source trace has no Mem mutation classification; to match the W1 replay method, this run "
            "applies LRU within the chosen tenant and does not infer clean/dirty status or estimate TTFT. "
            "No commit/candidate demand, physical transfer time, restore-bandwidth contention, "
            "native compute queue, or control timeout is simulated. "
            "This is an offline policy replay, not live service telemetry."
        ),
    }


def verify_legacy(got, expected):
    for field in (
        "trace_sha256",
        "warmup_requests",
        "measurement_requests",
        "measurement_users",
        "measurement_sessions",
        "preexisting_sessions_at_warmup_start",
        "global_capacity_errors",
    ):
        if got[field] != expected[field]:
            raise AssertionError(
                f"Legacy replay {field}: {got[field]} != {expected[field]}"
            )
    for tenant, old in expected["users"].items():
        current = got["users"].get(tenant)
        if current is None:
            raise AssertionError(f"Legacy replay missing tenant {tenant}")
        for field in (
            "requests",
            "hits",
            "restoration_misses",
            "first_touch_allocations",
            "capacity_errors",
            "overlapping_session_requests",
        ):
            if current[field] != old[field]:
                raise AssertionError(
                    f"Legacy replay {tenant}.{field}: {current[field]} != {old[field]}"
                )
        if not math.isclose(
            current["slot_seconds"], old["slot_seconds"], rel_tol=0, abs_tol=1e-7
        ):
            raise AssertionError(
                f"Legacy replay {tenant}.slot_seconds differs from W1 result"
            )
    return {"matches_saved_w1_result": True, "trace_sha256": got["trace_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace",
        type=Path,
        default=Path("/home/zh/rq2-prevalidation/2026-06-21.jsonl.zst"),
    )
    parser.add_argument(
        "--legacy-reference",
        type=Path,
        default=Path("/home/zh/rq2-prevalidation/w1_replay_20261214.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "/workspace/inference/experiments/mem_fairness/results/w1_alpha1_h120_q1_m6.json"
        ),
    )
    parser.add_argument("--slots", type=int, default=6)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--horizon-seconds", type=int, default=120)
    parser.add_argument("--quantum-seconds", type=int, default=1)
    parser.add_argument("--cpu-capacity", type=int, default=96)
    args = parser.parse_args()

    legacy = replay_trace(args, "legacy")
    reference = json.loads(args.legacy_reference.read_text(encoding="utf-8"))
    baseline_check = verify_legacy(legacy, reference)
    result = replay_trace(args, "fairness")
    result["baseline_reproduction_check"] = baseline_check
    result["legacy_capacity_errors"] = legacy["global_capacity_errors"]
    result["legacy_users"] = legacy["users"]
    result["executed_at"] = datetime.now(BEIJING).isoformat()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "trace_sha256": result["trace_sha256"],
                "warmup_requests": result["warmup_requests"],
                "measurement_requests": result["measurement_requests"],
                "policy": result["policy"],
                "baseline_reproduction_check": baseline_check,
                "global_capacity_errors": result["global_capacity_errors"],
                "global_admission_queue_entries": result[
                    "global_admission_queue_entries"
                ],
                "users": result["users"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
