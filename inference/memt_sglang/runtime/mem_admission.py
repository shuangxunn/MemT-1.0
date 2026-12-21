"""Deferred worker control: waiting never blocks the native forward loop."""

from memt_sglang.protocol import SessionError
from memt_sglang.runtime.control import WorkerControl
from memt_sglang.runtime.fairness import SlotWait

ALLOCATING_ACTIONS = {"create", "begin", "prepare", "export"}


class MemAdmission:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.control = WorkerControl(scheduler)
        self.sessions = self.control.sessions
        self.policy = self.sessions.fairness
        self.pending = {}
        self.sequence = 0

    def enqueue(self, request, envelope):
        session = envelope["session"]
        tenant = self.sessions.tenants.get(
            session, envelope.get("tenant_id", "default")
        )
        self.sequence += 1
        self.pending[envelope["id"]] = {
            "request": request,
            "envelope": envelope,
            "sequence": self.sequence,
            "started": self.policy.now(),
        }
        self.policy.pending[envelope["id"]] = (
            tenant,
            session,
            envelope["action"] == "begin",
        )
        self.policy.metrics["submitted"] += 1
        self.policy.tenant_metrics[tenant]["submitted"] += 1

    def cancel(self, ticket):
        item = self.pending.pop(ticket, None)
        self.policy.pending.pop(ticket, None)
        if item:
            self.policy.metrics["cancelled"] += 1
            tenant = self.sessions.tenants.get(
                item["envelope"]["session"],
                item["envelope"].get("tenant_id", "default"),
            )
            self.policy.tenant_metrics[tenant]["cancelled"] += 1
        return item

    def cancel_session(self, session, rid=None):
        cancelled = []
        for ticket, item in list(self.pending.items()):
            env = item["envelope"]
            if env["session"] == session and (
                rid is None or env.get("request_id") == rid
            ):
                cancelled.append(self.cancel(ticket))
        return cancelled

    def _restore_ready(self, item):
        env = item["envelope"]
        session = env["session"]
        s = self.sessions
        if env["action"] == "create":
            source = env.get("source")
            if source not in s.pool.cpu_sessions:
                return False
            tenant = self.policy.pending[env["id"]][0]
            try:
                self.policy.victims(tenant, 1, exclude=(source,), time_share=True)
            except SlotWait:
                return False
            return True
        if session in s.pool.sessions or session not in s.pool.cpu_sessions:
            return False
        if env["action"] == "begin" and len(s.transactions) >= s.pool.max_commits:
            return False
        needed = 1 + int(env["action"] == "begin")
        try:
            self.policy.victims(
                s.tenants[session], needed, exclude=(session,), time_share=True
            )
        except SlotWait:
            return False
        return True

    def drain(self, execute):
        """execute returns the consensus reply; only successful work is charged."""
        if not self.pending:
            return []
        ready = {
            ticket for ticket, item in self.pending.items() if self._restore_ready(item)
        }
        saved_deficits = self.policy.deficits.copy()
        saved_cursor = self.policy.drr_cursor
        restore_tenant = self.policy.restore_turn(
            [self.policy.pending[t][0] for t in ready]
        )
        restored = False
        completed = []
        blocked_tenants = set()
        for ticket in self.policy.order(self.pending):
            item = self.pending[ticket]
            tenant = self.policy.pending[ticket][0]
            if tenant in blocked_tenants:
                continue
            # Earlier admissions can evict a previously resident session. Its
            # newly required upload must participate in the next DRR selection.
            if ticket not in ready and self._restore_ready(item):
                blocked_tenants.add(tenant)
                continue
            if ticket in ready and (restored or tenant != restore_tenant):
                blocked_tenants.add(tenant)
                continue
            self.sessions.time_share = True
            try:
                result = execute(item["envelope"])
            finally:
                self.sessions.time_share = False
            if result.get("error_type") == "SlotWait":
                blocked_tenants.add(tenant)
                continue
            self.cancel(ticket)
            # cancel() also performs cleanup; this was completion, not cancellation.
            self.policy.metrics["cancelled"] -= 1
            self.policy.tenant_metrics[tenant]["cancelled"] -= 1
            self.policy.metrics["completed"] += 1
            self.policy.tenant_metrics[tenant]["completed"] += 1
            self.policy.metrics["wait_seconds"] += self.policy.now() - item["started"]
            self.policy.tenant_metrics[tenant]["wait_seconds"] += (
                self.policy.now() - item["started"]
            )
            if ticket in ready and result["ok"]:
                restored = True
            completed.append((item["request"], result))
        if not restored:
            self.policy.deficits = saved_deficits
            self.policy.drr_cursor = saved_cursor
        return completed


def execute_control(scheduler, envelope):
    """Uniform error envelope, including a transient SlotWait reply for queueing."""
    result = {"rank": scheduler.ps.dp_rank or 0, "ok": True, "result": None}
    try:
        result["result"] = WorkerControl(scheduler).dispatch(envelope)
    except (ValueError, SessionError, OSError, RuntimeError) as error:
        result.update(ok=False, error=str(error), error_type=type(error).__name__)
    return result
