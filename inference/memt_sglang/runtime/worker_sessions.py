"""Worker control operations run between forwards, after the forward stream fence.

Tokenizer admission validates external input. Forward consumes prepared records;
unknown/retired request IDs are inert, including requests still being aborted by
the native scheduler. Published state is never a writer's destination: a commit
writes its final state back into its transaction's private candidate slot.
"""

from dataclasses import dataclass, field

from memt_sglang.protocol import (
    CapacityError,
    MemoryRequest,
    ReceiptStatus,
    SessionError,
    TransactionStatus,
    UnknownSessionError,
)
from memt_sglang.runtime.config import MAX_TRANSACTION_RECEIPTS, validate_tenant_id
from memt_sglang.runtime.fairness import MemFairness, SlotWait


@dataclass
class Transaction:
    id: str
    slot: int
    receipts: dict = field(default_factory=dict)
    has_memory: bool = False


@dataclass
class PreparedRequest:
    request: MemoryRequest
    slot: int  # Query: the published slot. Commit: the transaction slot.
    complete: bool = False
    receipt: str | None = None


class WorkerSessions:
    def __init__(self, pool, config=None, **policy_options):
        self.pool = pool
        self.transactions = {}
        self.requests = {}
        self.latest = {}
        self.memory_read = {}
        self.has_memory = {}
        self.last_used = {}
        self.tenants = {}
        self._access_order = 0
        self.fairness = MemFairness(self, config, **policy_options)
        self.pool.transfer_observer = self._transfer_stat
        self.time_share = False

    def _transfer_stat(self, session, direction, nbytes):
        self.fairness.tenant_metrics[self.tenants[session]][direction] += nbytes

    def _touch(self, session):
        self._access_order += 1
        self.last_used[session] = self._access_order
        self.fairness.touch(session)

    def _make_room(self, tenant, needed=1, *, exclude=()):
        victims = self.fairness.victims(
            tenant, needed, exclude=exclude, time_share=self.time_share
        )
        for victim in victims:
            self.pool.spill(victim)
            self.fairness.resident_since.pop(victim, None)
            self.fairness.metrics["evictions"] += 1
            self.fairness.tenant_metrics[self.tenants[victim]]["evictions"] += 1
            self.fairness.account()
        return victims

    def ensure_resident(self, session):
        self.require(session)
        self._touch(session)
        if session in self.pool.sessions:
            return
        if not self.pool.exists(session):
            raise UnknownSessionError("Session state is unavailable")
        if self.pool.free_slots:
            self.pool.restore(session)
        else:
            victim = self.fairness.victims(
                self.tenants[session], 1, exclude=(session,), time_share=self.time_share
            )[0]
            self.pool.swap(session, victim)
            self.fairness.resident_since.pop(victim, None)
            self.fairness.metrics["evictions"] += 1
            self.fairness.tenant_metrics[self.tenants[victim]]["evictions"] += 1
        self.fairness.resident_since[session] = self.fairness.now()
        self.fairness.metrics["restorations"] += 1
        self.fairness.account()
        self._touch(session)

    def create(self, session, source=None, *, memory_read=True, tenant_id=None):
        if session in self.memory_read:
            raise SessionError("Session already exists")
        if source is not None:
            self.require(source)
        tenant = validate_tenant_id(
            tenant_id
            if tenant_id is not None
            else (self.tenants[source] if source is not None else "default")
        )
        if source is not None and tenant != self.tenants[source]:
            raise SessionError("Clones must inherit the source tenant")
        # Temporary demand participates in the guarantee before registration.
        self.fairness.pending["direct-create"] = (tenant, session, False)
        try:
            self._make_room(tenant, exclude=(() if source is None else (source,)))
        finally:
            self.fairness.pending.pop("direct-create", None)
        self.pool.ensure(session, source=source)
        self.tenants[session] = tenant
        self.memory_read[session] = memory_read
        self.has_memory[session] = (
            self.has_memory[source] if source is not None else False
        )
        if source is not None:
            self._touch(source)
        self._touch(session)
        self.fairness.resident_since[session] = self.fairness.now()
        self.fairness.account()

    def require(self, session):
        if session not in self.memory_read:
            # Distinct class: the service drops its tokenizer entry only for
            # this error, so it must not be reported for a session that exists.
            raise UnknownSessionError("Unknown session; create_session first")

    def has_active_request(self, session):
        return any(
            record.request.session == session for record in self.requests.values()
        )

    def set_memory_read(self, session, enabled):
        self.require(session)
        if session in self.transactions or self.has_active_request(session):
            raise SessionError("Reading policy requires an idle session")
        self.memory_read[session] = enabled
        self._touch(session)

    def _copy(self, source, destination):
        for storage in self.pool.storage.values():
            storage[destination].copy_(storage[source])

    def begin(self, session, transaction):
        self.require(session)
        if session in self.transactions:
            if self.transactions[session].id == transaction:
                self._touch(session)
                return
            raise SessionError("Session already has a transaction")
        if len(self.transactions) >= self.pool.max_commits:
            raise SlotWait("Transaction capacity exhausted; waiting")
        self._touch(session)
        needed = 1 + int(session not in self.pool.sessions)
        self.fairness.pending["direct-begin"] = (self.tenants[session], session, True)
        try:
            victims = self.fairness.victims(
                self.tenants[session],
                needed,
                exclude=(session,),
                time_share=self.time_share,
            )
            # Restore first through a swap at a full CPU budget, after preflight.
            if session not in self.pool.sessions and not self.pool.free_slots:
                victim = victims.pop(0)
                self.pool.swap(session, victim)
                self.fairness.metrics["evictions"] += 1
                self.fairness.tenant_metrics[self.tenants[victim]]["evictions"] += 1
                self.fairness.resident_since.pop(victim, None)
                self.fairness.resident_since[session] = self.fairness.now()
                self.fairness.account()
            for victim in victims:
                self.pool.spill(victim)
                self.fairness.metrics["evictions"] += 1
                self.fairness.tenant_metrics[self.tenants[victim]]["evictions"] += 1
                self.fairness.resident_since.pop(victim, None)
                self.fairness.account()
        finally:
            self.fairness.pending.pop("direct-begin", None)
        self.ensure_resident(session)
        slot = self.pool.take_slot()
        try:
            self.pool._checked(lambda: self._copy(self.pool.sessions[session], slot))
        except BaseException:
            self.pool.return_slot(slot)
            raise
        self.transactions[session] = Transaction(
            transaction, slot, has_memory=self.has_memory[session]
        )
        self._touch(session)
        self.fairness.account()

    def transaction(self, session, transaction):
        self.require(session)
        value = self.transactions.get(session)
        if value is None or value.id != transaction:
            raise SessionError("Unknown transaction")
        return value

    def prepare(self, rid, transaction=None, *, receipt=None):
        request = MemoryRequest.from_rid(rid)
        receipt = receipt or request.nonce
        self.require(request.session)
        if self.has_active_request(request.session):
            raise SessionError("Session has an active request")
        transaction_state = None
        if request.operation == "commit":
            transaction_state = self.transaction(request.session, transaction)
            if len(transaction_state.receipts) >= MAX_TRANSACTION_RECEIPTS:
                raise CapacityError(
                    f"Publish or abort after {MAX_TRANSACTION_RECEIPTS} requests"
                )
            if receipt in transaction_state.receipts:
                raise SessionError(
                    "Commit nonce already used; inspect transaction status"
                )
        self.ensure_resident(request.session)
        slot = self.pool.sessions[request.session]
        if transaction_state is not None:
            slot = transaction_state.slot
            transaction_state.receipts[receipt] = ReceiptStatus.PENDING
        self.requests[rid] = PreparedRequest(request, slot, receipt=receipt)

    def advance(self, rid, count):
        """Record a commit whose forward already wrote the transaction slot."""
        record = self.requests[rid]
        if record.complete or count != record.request.length:
            raise RuntimeError("Commit must finish in exactly one forward")
        record.complete = True
        transaction_state = self.transactions[record.request.session]
        transaction_state.receipts[record.receipt] = ReceiptStatus.APPLIED
        transaction_state.has_memory = True

    def fence(self, session, rid=None):
        """Retire exact IDs; late native steps become no-ops.

        A commit retired before its forward never wrote the transaction slot. Its
        receipt becomes aborted, so the transaction can no longer be published.
        """
        retired = False
        for key, record in list(self.requests.items()):
            if record.request.session != session or (rid is not None and key != rid):
                continue
            del self.requests[key]
            retired = True
            if record.request.operation == "commit" and not record.complete:
                self.transactions[session].receipts[record.receipt] = (
                    ReceiptStatus.ABORTED
                )
        if retired:
            self._touch(session)

    def publish(self, session, transaction):
        transaction_state = self.transaction(session, transaction)
        if self.has_active_request(session):
            raise SessionError("Fence completed requests before publishing")
        if any(
            value != ReceiptStatus.APPLIED
            for value in transaction_state.receipts.values()
        ):
            raise SessionError("Transaction has incomplete/aborted requests")
        old = self.pool.sessions[session]
        self.pool.sessions[session] = transaction_state.slot
        self.has_memory[session] = transaction_state.has_memory
        self.pool.mark_dirty(session)
        self.pool.return_slot(old)
        self.latest[session] = {
            "transaction": transaction_state.id,
            "status": TransactionStatus.PUBLISHED,
            "receipts": dict(transaction_state.receipts),
        }
        del self.transactions[session]
        self._touch(session)
        self.fairness.resident_since[session] = self.fairness.now()
        self.fairness.account()

    def abort(self, session, transaction):
        transaction_state = self.transaction(session, transaction)
        self.fence(session)
        self.pool.return_slot(transaction_state.slot)
        self.latest[session] = {
            "transaction": transaction_state.id,
            "status": TransactionStatus.ABORTED,
            "receipts": dict(transaction_state.receipts),
        }
        del self.transactions[session]
        self._touch(session)
        self.fairness.account()

    def status(self, session):
        self.require(session)
        transaction_state = self.transactions.get(session)
        if transaction_state is not None:
            result = {
                "transaction": transaction_state.id,
                "status": TransactionStatus.OPEN,
                "receipts": dict(transaction_state.receipts),
                "has_memory": self.has_memory[session],
            }
        else:
            result = {
                **self.latest.get(session, {"status": TransactionStatus.IDLE}),
                "has_memory": self.has_memory[session],
            }
        return {
            **result,
            "tenant_id": self.tenants[session],
            "resident": session in self.pool.sessions,
            "mem_fairness": {
                **self.fairness.snapshot(),
                "transfers": dict(self.pool.metrics),
            },
        }

    def reset(self, session, *, close=False):
        if close and session not in self.memory_read:
            # A close whose acknowledgement was lost is retried against a worker
            # that already applied it. Repeating the request must reach the same
            # state, not raise: the tokenizer cannot distinguish "never applied"
            # from "applied, reply dropped", and refusing here left the session
            # unrecoverable and its slot reserved for the process lifetime.
            return
        self.require(session)
        self.fence(session)
        if session in self.transactions:
            self.abort(session, self.transactions[session].id)
        self.pool.zero(session)
        self.latest.pop(session, None)
        self.has_memory[session] = False
        if close:
            self.pool.release(session)
            self.memory_read.pop(session, None)
            self.has_memory.pop(session, None)
            self.last_used.pop(session, None)
            self.tenants.pop(session, None)
            self.fairness.accessed.pop(session, None)
            self.fairness.resident_since.pop(session, None)
        else:
            self._touch(session)
        self.fairness.account()
