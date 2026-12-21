"""One waiting/weight queue; established transactions never re-enter it."""

from time import perf_counter

from memt_sglang.protocol import MemoryRequest, SessionError
from memt_sglang.runtime.control import WorkerControl

ALLOCATING_ACTIONS = {"create", "begin", "prepare", "export"}


def needs_admission(envelope, sessions=None):
    if envelope["action"] not in ALLOCATING_ACTIONS:
        return False
    if envelope["action"] == "begin" and sessions is not None:
        existing = sessions.transactions.get(envelope["session"])
        if existing is not None and existing.id == envelope.get("transaction"):
            return False
    if envelope["action"] == "prepare":
        # Malformed RIDs are dispatched for the normal validation/error reply.
        try:
            return MemoryRequest.from_rid(envelope["request_id"]).operation != "commit"
        except (KeyError, ValueError):
            return False
    return True


class MemAdmission:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.control = WorkerControl(scheduler)
        self.sessions = self.control.sessions
        self.policy = self.sessions.fairness
        self.pending = {}
        self.policy.queue_items = self.pending
        self.sequence = 0

    def enqueue(self, request, envelope):
        if envelope["id"] in self.pending:
            return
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
            "wall_started": perf_counter(),
            "writeback_seconds": 0.0,
            "restore_seconds": 0.0,
        }
        self.policy.pending[envelope["id"]] = (
            tenant,
            session,
            envelope["action"] == "begin",
        )
        self.policy.metrics["submitted"] += 1
        self.policy.tenant_metrics[tenant]["submitted"] += 1

    def cancel(self, ticket, *, cancelled=True):
        item = self.pending.pop(ticket, None)
        identity = self.policy.pending.pop(ticket, None)
        if item is not None and cancelled:
            self.policy.metrics["cancelled"] += 1
            self.policy.tenant_metrics[identity[0]]["cancelled"] += 1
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

    def drain(self, execute):
        completed = []
        for ticket in self.policy.order(self.pending):
            item = self.pending[ticket]
            tenant = self.policy.pending[ticket][0]
            pool = self.sessions.pool
            before = dict(pool.metrics)
            result = execute(item["envelope"])
            for key in ("writeback_seconds", "restore_seconds"):
                item[key] += max(0.0, pool.metrics.get(key, 0.0) - before.get(key, 0.0))
            if result.get("error_type") == "SlotWait":
                item["blocked_reason"] = result.get("error")
                break  # No ordinary hot query can renew a lock past this head.
            self.cancel(ticket, cancelled=False)
            total = max(0.0, perf_counter() - item["wall_started"])
            wb, restore = item["writeback_seconds"], item["restore_seconds"]
            record = {
                "ticket": ticket,
                "session": item["envelope"]["session"],
                "tenant_id": tenant,
                "action": item["envelope"]["action"],
                "ok": result["ok"],
                "O_seconds": total,
                "W_admit_seconds": max(0.0, total - wb - restore),
                "T_wb_seconds": wb,
                "T_restore_seconds": restore,
                "timing_scope": "worker queue to Mem ready; local TP rank",
            }
            timings = pool._consensus(
                {
                    key: record[key]
                    for key in (
                        "O_seconds",
                        "W_admit_seconds",
                        "T_wb_seconds",
                        "T_restore_seconds",
                    )
                }
            )
            record["tp_rank_timings"] = timings
            record["group_critical_path"] = max(
                timings, key=lambda value: value["O_seconds"]
            )
            self.policy.path_records.append(record)
            counter = "completed" if result["ok"] else "failed"
            for counts in (self.policy.metrics, self.policy.tenant_metrics[tenant]):
                counts[counter] += 1
                counts["wait_seconds"] += record["W_admit_seconds"]
            if isinstance(result.get("result"), dict):
                result["result"]["mem_admission"] = record
            completed.append((item["request"], result))
        return completed


def execute_control(scheduler, envelope):
    result = {"rank": scheduler.ps.dp_rank or 0, "ok": True, "result": None}
    try:
        result["result"] = WorkerControl(scheduler).dispatch(envelope)
    except (ValueError, SessionError, OSError, RuntimeError) as error:
        result.update(ok=False, error=str(error), error_type=type(error).__name__)
    return result
