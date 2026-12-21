"""Continuous shadow-cache feedback and wall-clock eviction values (CPU-safe)."""

from collections import Counter, OrderedDict, defaultdict, deque
from math import exp, floor
from time import monotonic

from memt_sglang.protocol import CapacityError
from memt_sglang.runtime.config import RuntimeConfig


class SlotWait(CapacityError):
    """Transient slot/transaction pressure; retain the exact admission ticket."""


class MemFairness:
    VERSION = "imr-v1"

    def __init__(self, sessions, config=None, *, clock=monotonic):
        self.sessions = sessions
        self.config = config or RuntimeConfig()
        self.clock = clock
        self.fixed_time = None
        self.idle_since = {}
        self.accessed = {}
        self.tenant_last_access = {}
        self.stacks = defaultdict(OrderedDict)
        self.samples = defaultdict(deque)
        self.sample_totals = defaultdict(Counter)
        self.pending = {}  # ticket -> (tenant, session, new candidate)
        self.queue_items = {}
        self.metrics = Counter()
        self.tenant_metrics = defaultdict(Counter)
        self.path_records = deque(maxlen=256)
        self.previous_time = self.now()
        self.previous_counts = Counter()
        self.occupied_seconds = Counter()

    def now(self):
        return self.clock() if self.fixed_time is None else self.fixed_time

    def weight(self, tenant):
        return self.config.tenant_weights.get(tenant, 1.0)

    def touch(self, session):
        # A lifecycle timestamp is not an IMR sample or a shadow-stack access.
        self.idle_since[session] = self.now()

    def counts(self):
        s = self.sessions
        return Counter(s.tenants[x] for x in s.pool.sessions) + Counter(
            s.tenants[x] for x in s.transactions
        )

    def account(self):
        now = self.now()
        for tenant, count in self.previous_counts.items():
            self.occupied_seconds[tenant] += max(0, now - self.previous_time) * count
        self.previous_time = now
        self.previous_counts = self.counts()

    def references(self, extra=()):
        cutoff = self.now() - self.config.imr_window_seconds
        tenants = set(self.counts()) | {t for t, _, _ in self.pending.values()}
        tenants.update(t for t, when in self.accessed.values() if when > cutoff)
        tenants.update(
            t for t, when in self.tenant_last_access.items() if when > cutoff
        )
        tenants.update(extra)
        # All TP processes must use identical floating-point reduction order.
        ordered = sorted(tenants)
        scale = max((self.weight(t) for t in ordered), default=1.0)
        total = sum(self.weight(t) / scale for t in ordered)
        return {
            t: self.sessions.pool.capacity * (self.weight(t) / scale) / total
            for t in ordered
        }

    @staticmethod
    def shadow_hit(depth, capacity):
        k = floor(capacity)
        if depth <= k:
            return 1.0
        return capacity - k if depth == k + 1 else 0.0

    def preview_access(self, session):
        """Preview BEFORE the successful attempt allocates/evicts; no writes."""
        tenant = self.sessions.tenants[session]
        stack = self.stacks.get(tenant, {})
        depth = next((i + 1 for i, key in enumerate(stack) if key == session), None)
        reference = self.references((tenant,))[tenant]
        hit = 0.0 if depth is None else self.shadow_hit(depth, reference)
        return {
            "tenant": tenant,
            "session": session,
            "actual_miss": int(session not in self.sessions.pool.sessions),
            "base_miss": 1.0 - hit,
            "reference_slots": reference,
            "stack_depth": depth,
        }

    def record_access(self, sample):
        tenant, session = sample["tenant"], sample["session"]
        self.samples[tenant].append(
            (self.now(), sample["actual_miss"], sample["base_miss"])
        )
        self.sample_totals[tenant]["actual"] += sample["actual_miss"]
        self.sample_totals[tenant]["base"] += sample["base_miss"]
        stack = self.stacks[tenant]
        stack[session] = None
        stack.move_to_end(session, last=False)
        self.accessed[session] = (tenant, self.now())
        self.tenant_last_access[tenant] = self.now()
        self.metrics["accesses"] += 1
        self.tenant_metrics[tenant]["accesses"] += 1
        self.tenant_metrics[tenant]["actual_misses"] += sample["actual_miss"]

    def summary(self, tenant):
        events = self.samples.get(tenant, ())
        cutoff = self.now() - self.config.imr_window_seconds
        totals = self.sample_totals[tenant]
        while events and events[0][0] <= cutoff:
            _, actual, base = events.popleft()
            totals["actual"] -= actual
            totals["base"] -= base
        if not events:
            totals.clear()
        n = len(events)
        actual = totals["actual"]
        base = max(0.0, totals["base"])
        denominator = n + self.config.imr_smoothing_count
        return {
            "samples": n,
            "actual_misses": actual,
            "base_expected_misses": base,
            "actual_miss_rate": actual / denominator if denominator else 0.0,
            "base_miss_rate": base / denominator if denominator else 0.0,
            "imr": max(0.0, (actual - base) / denominator) if denominator else 0.0,
        }

    def value(self, session, *, dirty=True):
        tenant = self.sessions.tenants[session]
        imr = self.summary(tenant)["imr"]
        idle = max(0.0, self.now() - self.idle_since.get(session, self.now()))
        value = self.weight(tenant) * (
            1 + self.config.imr_gain * imr**self.config.imr_power
        )
        value *= exp(-idle / self.config.age_tau_seconds)
        if dirty and not self.sessions.pool.is_clean(session):
            value += self.config.dirty_penalty
        return value

    def eligible(self, session, exclude=()):
        s = self.sessions
        return (
            session not in exclude
            and session not in s.transactions
            and not s.has_active_request(session)
            and session not in s.pool.transferring
        )

    def victims(self, tenant, needed, *, exclude=()):
        """Preflight the entire working set; never partially pin a transaction."""
        s = self.sessions
        count = max(0, needed - s.pool.free_slots)
        candidates = {x for x in s.pool.sessions if self.eligible(x, exclude)}
        if len(candidates) < count:
            raise SlotWait(
                "slots_locked: insufficient idle slots for complete working set"
            )
        counts = self.counts()
        result = []
        for _ in range(count):
            victim = min(
                candidates,
                key=lambda x: (
                    self.value(x),
                    -counts[s.tenants[x]] / self.weight(s.tenants[x]),
                    self.idle_since.get(x, self.now()),
                    x,
                ),
            )
            candidates.remove(victim)
            counts[s.tenants[victim]] -= 1
            result.append(victim)
        return result

    def clean_candidates(self):
        pool = self.sessions.pool
        return sorted(
            (
                x
                for x in pool.sessions
                if self.eligible(x) and not pool.is_clean(x) and x not in pool.cleaning
            ),
            key=lambda x: (self.value(x, dirty=False), x),
        )

    def order(self, tickets):
        now = self.now()
        return sorted(
            tickets,
            key=lambda key: (
                -max(0, now - tickets[key]["started"])
                / self.weight(self.pending[key][0]),
                tickets[key]["sequence"],
            ),
        )

    def forget(self, session):
        for stack in self.stacks.values():
            stack.pop(session, None)
        self.accessed.pop(session, None)
        self.idle_since.pop(session, None)

    def snapshot(self):
        self.account()
        refs, counts = self.references(), self.counts()
        tenants = set(refs) | set(self.samples) | set(self.tenant_metrics)
        return {
            "policy_version": self.VERSION,
            "queue_order": "waiting_seconds / tenant_weight descending; FIFO ties",
            "capacity_slots": self.sessions.pool.capacity,
            "free_slots": self.sessions.pool.free_slots,
            "cpu_state_bytes": self.sessions.pool.cpu_state_bytes,
            "queued": len(self.pending),
            "queue": [
                {
                    "ticket": ticket,
                    "action": item["envelope"]["action"],
                    "session": item["envelope"]["session"],
                    "wait_seconds": max(0, self.now() - item["started"]),
                    "blocked_reason": item.get("blocked_reason"),
                }
                for ticket, item in list(self.queue_items.items())[:64]
            ],
            "tenants": {
                t: {
                    "weight": self.weight(t),
                    "reference_slots": refs.get(t, 0.0),
                    "occupied": counts[t],
                    "slot_seconds": self.occupied_seconds[t],
                    **self.summary(t),
                    "counters": dict(self.tenant_metrics[t]),
                }
                for t in sorted(tenants)
            },
            "recent_admissions": list(self.path_records),
            "counters": dict(self.metrics),
        }
