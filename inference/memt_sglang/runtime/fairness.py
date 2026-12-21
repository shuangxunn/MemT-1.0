"""Per-compute-group Mem policy. No CUDA or native scheduler dependency."""

from collections import Counter, defaultdict, deque
from math import ceil, floor
from time import monotonic

from memt_sglang.protocol import CapacityError
from memt_sglang.runtime.config import RuntimeConfig


class SlotWait(CapacityError):
    """Transient pressure: retain the control request for later admission."""


class MemFairness:
    def __init__(self, sessions, config=None, *, clock=monotonic):
        self.sessions = sessions
        self.config = config or RuntimeConfig()
        self.clock = clock
        self.fixed_time = None
        self.accessed = {}
        self.resident_since = {}
        self.pending = {}  # ticket -> (tenant, session, needs_candidate)
        self.history = deque()
        self.previous_time = self.now()
        self.previous_counts = Counter()
        self.deficits = Counter()
        self.drr_cursor = 0
        self.metrics = Counter()
        self.tenant_metrics = defaultdict(Counter)

    def now(self):
        return self.clock() if self.fixed_time is None else self.fixed_time

    def weight(self, tenant):
        return self.config.tenant_weights.get(tenant, 1.0)

    def touch(self, session):
        self.accessed[session] = self.now()

    def counts(self):
        s = self.sessions
        return Counter(s.tenants[x] for x in s.pool.sessions) + Counter(
            s.tenants[x] for x in s.transactions
        )

    def account(self):
        """Integrate actual occupancy; merge adjacent equal-count intervals."""
        now = self.now()
        if now > self.previous_time:
            item = (self.previous_time, now, self.previous_counts.copy())
            if self.history and self.history[-1][2] == item[2]:
                start, _, counts = self.history.pop()
                item = (start, now, counts)
            self.history.append(item)
        self.previous_time = now
        self.previous_counts = self.counts()
        cutoff = now - self.config.active_window_seconds
        while self.history and self.history[0][1] <= cutoff:
            self.history.popleft()

    def slot_times(self):
        self.account()
        cutoff = self.now() - self.config.active_window_seconds
        totals = Counter()
        for start, end, counts in self.history:
            for tenant, count in counts.items():
                totals[tenant] += (end - max(start, cutoff)) * count
        return totals

    def shares(self):
        s = self.sessions
        cutoff = self.now() - self.config.active_window_seconds
        demanded = {
            x
            for x, accessed in self.accessed.items()
            if accessed > cutoff and x in s.tenants
        }
        demanded.update(r.request.session for r in s.requests.values())
        demanded.update(s.transactions)
        demand = Counter(s.tenants[x] for x in demanded)
        # One distinct pending session, irrespective of duplicate control IDs.
        pending_sessions = {(t, x) for t, x, _ in self.pending.values()}
        for tenant, session in pending_sessions:
            if session not in demanded:
                demand[tenant] += 1
        for session in s.transactions:
            demand[s.tenants[session]] += 1
        candidate_sessions = {
            (t, x) for t, x, candidate in self.pending.values() if candidate
        }
        for tenant, session in candidate_sessions:
            if session not in s.transactions:
                demand[tenant] += 1
        weight_sum = sum(self.weight(t) for t in demand)
        fractions = {t: self.weight(t) / weight_sum for t in demand}
        capacity = s.pool.capacity
        bounds = {
            t: min(d, floor(self.config.fairness_alpha * fractions[t] * capacity))
            for t, d in demand.items()
        }
        return demand, fractions, bounds

    def eligible(self, session, exclude):
        s = self.sessions
        return (
            session not in exclude
            and session not in s.transactions
            and not s.has_active_request(session)
            and session not in s.pool.transferring
            and self.now() - self.resident_since.get(session, self.now())
            >= self.config.min_residency_seconds
        )

    def victims(self, tenant, needed, *, exclude=(), time_share=False):
        """Preflight the entire allocation before pinning a transaction."""
        s = self.sessions
        counts = self.counts()
        _, fractions, bounds = self.shares()
        candidates = {x for x in s.pool.sessions if self.eligible(x, set(exclude))}
        selected = []
        free = s.pool.free_slots
        counts[tenant] += min(free, needed)
        while free < needed:
            stale = {x for x in candidates if s.tenants[x] not in fractions}
            donor = None
            if stale:
                donor = min(
                    {s.tenants[x] for x in stale},
                    key=lambda t: (-counts[t] / self.weight(t), t),
                )
            elif counts[tenant] < bounds.get(tenant, 0) or (
                time_share and bounds.get(tenant, 0) == 0
            ):
                donors = {
                    s.tenants[x]
                    for x in candidates
                    if s.tenants[x] != tenant
                    and counts[s.tenants[x]] - 1 >= bounds.get(s.tenants[x], 0)
                }
                if donors:
                    donor = min(donors, key=lambda t: (-counts[t] / self.weight(t), t))
            if donor is None and any(s.tenants[x] == tenant for x in candidates):
                donor = tenant
            if donor is None:
                raise SlotWait("No idle MemT session is eligible; waiting for a slot")
            owned = [x for x in candidates if s.tenants[x] == donor]
            victim = min(
                owned, key=lambda x: (not s.pool.is_clean(x), s.last_used[x], x)
            )
            selected.append(victim)
            candidates.remove(victim)
            counts[donor] -= 1
            counts[tenant] += 1
            free += 1
        return selected

    def order(self, tickets):
        """Least recent normalized slot-time first; FIFO within each tenant."""
        times = self.slot_times()
        return sorted(
            tickets,
            key=lambda key: (
                times[self.pending[key][0]] / self.weight(self.pending[key][0]),
                tickets[key]["sequence"],
            ),
        )

    def restore_turn(self, tenants):
        """Byte DRR, including fractional quanta for whole-state transfers."""
        if not tenants:
            return None
        _, fractions, _ = self.shares()
        tenants = sorted(set(tenants))
        for tenant in list(self.deficits):
            if tenant not in tenants:
                del self.deficits[tenant]
        cost = self.sessions.pool.session_bytes
        # Jump complete empty rounds instead of spinning once per tiny weight.
        if not any(self.deficits[t] + cost * 1e-12 >= cost for t in tenants):
            rounds = min(
                max(
                    1,
                    ceil(
                        (cost - self.deficits[t] - cost * 1e-12) / (fractions[t] * cost)
                    ),
                )
                for t in tenants
            )
            for tenant in tenants:
                self.deficits[tenant] += rounds * fractions[tenant] * cost
        for offset in range(len(tenants)):
            index = (self.drr_cursor + offset) % len(tenants)
            tenant = tenants[index]
            if self.deficits[tenant] + cost * 1e-12 >= cost:
                self.deficits[tenant] -= cost
                self.drr_cursor = index + 1
                return tenant
        return None

    def snapshot(self):
        times = self.slot_times()
        demand, fractions, bounds = self.shares()
        counts = self.counts()
        return {
            "capacity_slots": self.sessions.pool.capacity,
            "free_slots": self.sessions.pool.free_slots,
            "cpu_state_bytes": self.sessions.pool.cpu_state_bytes,
            "queued": len(self.pending),
            "tenants": {
                t: {
                    "weight": self.weight(t),
                    "demand": demand.get(t, 0),
                    "share": fractions.get(t, 0),
                    "guarantee": bounds.get(t, 0),
                    "occupied": counts[t],
                    "slot_seconds": times[t],
                    "counters": dict(self.tenant_metrics[t]),
                }
                for t in sorted(set(demand) | set(counts))
            },
            "counters": dict(self.metrics),
        }
