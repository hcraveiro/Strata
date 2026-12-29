"""Pure, inactive model lifecycle coordinator for MLR-02A.

This module has no runtime, process, filesystem, HTTP, or engine integration.
Callers must execute returned effects outside the coordinator and report their
results with the matching operation and generation identifiers.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from threading import RLock
from typing import Callable


class ServiceAvailability(Enum):
    READY = "ready"
    STOPPING = "stopping"
    FAILED = "failed"
    UNKNOWN = "unknown"


class Residency(Enum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    LOADED = "loaded"
    UNLOADING = "unloading"
    UNKNOWN = "unknown"


class Admission(Enum):
    OPEN = "open"
    CLOSED = "closed"
    UNKNOWN = "unknown"


class ResourceState(Enum):
    NOT_OWNED = "not_owned"
    ACQUIRING = "acquiring"
    OWNED = "owned"
    RELEASING = "releasing"
    UNKNOWN = "unknown"


class RecoveryState(Enum):
    RECONCILED = "reconciled"
    RECOVERING = "recovering"
    FENCED = "fenced"
    UNKNOWN = "unknown"


class TicketState(Enum):
    QUEUED = "queued"
    ADMITTED = "admitted"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    COMPLETED = "completed"
    FAILED = "failed"
    UNCERTAIN = "uncertain"


class ResultCode(Enum):
    OK = "ok"
    CONFLICT = "conflict"
    REFUSED = "refused"
    FULL = "full"
    NOT_FOUND = "not_found"
    STALE = "stale"
    PENDING = "pending"
    FAILED = "failed"


@dataclass(frozen=True)
class Fence:
    """A true value means the named local startup fence is satisfied."""

    thermal_ok: bool = True
    preflight_ok: bool = True


@dataclass(frozen=True)
class Limits:
    max_tickets: int
    max_bytes: int
    max_in_flight: int = 1

    def __post_init__(self) -> None:
        if self.max_tickets < 1 or self.max_bytes < 1 or self.max_in_flight < 1:
            raise ValueError("queue and in-flight limits must be positive")


@dataclass
class Ticket:
    ticket_id: str
    size_bytes: int
    deadline: float
    sequence: int
    state: TicketState = TicketState.QUEUED
    generation: int | None = None
    cancel_requested: bool = False


@dataclass(frozen=True)
class Effect:
    kind: str
    operation_id: str
    generation: int
    ticket_ids: tuple[str, ...] = ()
    resource: str | None = None


@dataclass(frozen=True)
class Result:
    code: ResultCode
    message: str = ""
    effects: tuple[Effect, ...] = ()
    ticket_id: str | None = None
    operation_id: str | None = None


@dataclass
class Operation:
    operation_id: str
    kind: str
    generation: int
    phase: str
    explicit: bool = False
    requested: list[str] = field(default_factory=list)
    pending_resources: set[str] = field(default_factory=set)
    failures: list[str] = field(default_factory=list)
    crossed_hold: bool = False


class LifecycleCoordinator:
    """Thread-safe pure state machine; all returned effects are caller-run work.

    ``clock`` must be a pure, fast monotonic read; it is the only injected callable
    invoked while the state lock is held. Returned effects are provisional until
    their explicit authorization method accepts them.
    """

    def __init__(
        self,
        *,
        limits: Limits,
        clock: Callable[[], float],
        service: ServiceAvailability = ServiceAvailability.READY,
        residency: Residency = Residency.UNLOADED,
        admission: Admission = Admission.OPEN,
        manual_hold: bool = False,
        resource: ResourceState = ResourceState.NOT_OWNED,
        recovery: RecoveryState = RecoveryState.RECONCILED,
        fence: Fence = Fence(),
        engine_generation: int = 0,
    ) -> None:
        self.limits = limits
        self._clock = clock
        self._lock = RLock()
        self.service = service
        self.residency = residency
        self.admission = admission
        self.manual_hold = manual_hold
        self.resource = resource
        self.recovery = recovery
        self.fence = fence
        self.engine_generation = engine_generation
        self.operation: Operation | None = None
        self.tickets: dict[str, Ticket] = {}
        self._sequence = 0
        self._next_operation = 1
        self._completed_effects: deque[tuple[str, int, str, str | None]] = deque(
            maxlen=limits.max_tickets + limits.max_in_flight
        )
        self._check()

    @property
    def queued_bytes(self) -> int:
        with self._lock:
            return sum(t.size_bytes for t in self.tickets.values() if t.state is TicketState.QUEUED)

    @property
    def queued_count(self) -> int:
        with self._lock:
            return sum(t.state is TicketState.QUEUED for t in self.tickets.values())

    @property
    def in_flight(self) -> int:
        with self._lock:
            return sum(t.state is TicketState.ADMITTED for t in self.tickets.values())

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "service": self.service,
                "residency": self.residency,
                "admission": self.admission,
                "manual_hold": self.manual_hold,
                "resource": self.resource,
                "recovery": self.recovery,
                "fence": self.fence,
                "engine_generation": self.engine_generation,
                "operation": None if self.operation is None else self.operation.operation_id,
                "queued": self.queued_count,
                "queued_bytes": self.queued_bytes,
                "in_flight": self.in_flight,
            }

    def _new_operation(self, kind: str, phase: str, *, explicit: bool = False) -> Operation:
        op_id = f"mlr-{self._next_operation}"
        self._next_operation += 1
        op = Operation(op_id, kind, self.engine_generation, phase, explicit=explicit)
        self.operation = op
        return op

    @staticmethod
    def _effect_key(effect: Effect) -> tuple[str, int, str, str | None]:
        return effect.operation_id, effect.generation, effect.kind, effect.resource

    def _result(self, code: ResultCode, message: str = "", *, effects=(), ticket_id=None, op=None) -> Result:
        self._check()
        return Result(code, message, tuple(effects), ticket_id, None if op is None else op.operation_id)

    def _dispatch_allowed(self) -> bool:
        return (
            self.service is ServiceAvailability.READY
            and self.residency is Residency.LOADED
            and self.resource is ResourceState.OWNED
            and self.admission is Admission.OPEN
            and not self.manual_hold
            and self.recovery is RecoveryState.RECONCILED
            and self.fence.thermal_ok
            and self.fence.preflight_ok
            and self.operation is None
        )

    def _safe_to_load(self) -> bool:
        return (
            self.service is ServiceAvailability.READY
            and self.residency is Residency.UNLOADED
            and self.admission is Admission.OPEN
            and not self.manual_hold
            and self.resource is ResourceState.NOT_OWNED
            and self.recovery is RecoveryState.RECONCILED
            and self.fence.thermal_ok
            and self.fence.preflight_ok
            and self.operation is None
        )

    def _valid_queued(self) -> list[Ticket]:
        now = self._clock()
        return sorted(
            (t for t in self.tickets.values() if t.state is TicketState.QUEUED and t.deadline > now),
            key=lambda t: t.sequence,
        )

    def _expire_locked(self) -> None:
        now = self._clock()
        for ticket in self.tickets.values():
            if ticket.state is TicketState.QUEUED and ticket.deadline <= now:
                ticket.state = TicketState.EXPIRED

    def _issue_load_locked(self, *, explicit: bool) -> Result:
        self._expire_locked()
        if self.manual_hold:
            return self._result(ResultCode.REFUSED, "manual hold is active")
        if self.admission is not Admission.OPEN:
            return self._result(ResultCode.REFUSED, "admission is not reconciled and open")
        if self.recovery is not RecoveryState.RECONCILED or self.service is not ServiceAvailability.READY:
            return self._result(ResultCode.REFUSED, "service or recovery state is not reconciled")
        if not self.fence.thermal_ok or not self.fence.preflight_ok:
            return self._result(ResultCode.REFUSED, "thermal or preflight fence is closed")
        if self.residency is Residency.LOADING and self.operation and self.operation.kind == "load":
            if explicit:
                self.operation.explicit = True
            return self._result(ResultCode.PENDING, "load is already in progress", op=self.operation)
        if self.residency is Residency.LOADED and self.resource is ResourceState.OWNED:
            return self._result(ResultCode.OK, "already loaded")
        if self.residency is not Residency.UNLOADED or self.resource is not ResourceState.NOT_OWNED:
            return self._result(ResultCode.REFUSED, "residency or resource state is not safely unloaded")
        if self.operation is not None:
            return self._result(ResultCode.CONFLICT, "another lifecycle operation is active", op=self.operation)
        demand = self._valid_queued() if not explicit else []
        if not explicit and not demand:
            return self._result(ResultCode.REFUSED, "no valid queued demand")
        op = self._new_operation("load", "issued", explicit=explicit)
        op.requested = [t.ticket_id for t in demand]
        self.residency = Residency.LOADING
        self.resource = ResourceState.ACQUIRING
        effects = (Effect("spawn", op.operation_id, op.generation, tuple(op.requested)),)
        return self._result(ResultCode.PENDING, "spawn effect issued", effects=effects, op=op)

    def request(self, ticket_id: str, size_bytes: int, deadline: float) -> Result:
        with self._lock:
            self._expire_locked()
            if ticket_id in self.tickets:
                return self._result(ResultCode.CONFLICT, "ticket identity already exists", ticket_id=ticket_id)
            if size_bytes < 1 or deadline <= self._clock():
                return self._result(ResultCode.REFUSED, "ticket size or deadline is invalid", ticket_id=ticket_id)
            if self.service is not ServiceAvailability.READY:
                return self._result(ResultCode.REFUSED, "service is not ready", ticket_id=ticket_id)
            if self.queued_count >= self.limits.max_tickets or self.queued_bytes + size_bytes > self.limits.max_bytes:
                return self._result(ResultCode.FULL, "queue capacity exceeded", ticket_id=ticket_id)
            had_queued = bool(self._valid_queued())
            self._sequence += 1
            ticket = Ticket(ticket_id, size_bytes, deadline, self._sequence)
            self.tickets[ticket_id] = ticket
            if self.manual_hold or self.admission is not Admission.OPEN:
                return self._result(ResultCode.PENDING, "ticket parked", ticket_id=ticket_id)
            if self._dispatch_allowed() and self.in_flight < self.limits.max_in_flight and not had_queued:
                ticket.state = TicketState.ADMITTED
                ticket.generation = self.engine_generation
                return self._result(ResultCode.OK, "ticket admitted", ticket_id=ticket_id)
            load = self._issue_load_locked(explicit=False)
            return self._result(ResultCode.PENDING, "ticket queued", effects=load.effects, ticket_id=ticket_id, op=self.operation)

    def admit_next(self) -> Result:
        with self._lock:
            self._expire_locked()
            if self.manual_hold or self.admission is not Admission.OPEN:
                return self._result(ResultCode.REFUSED, "admission is closed")
            if not self._dispatch_allowed():
                return self._result(ResultCode.REFUSED, "engine or a lifecycle fence is not available for admission")
            if self.in_flight >= self.limits.max_in_flight:
                return self._result(ResultCode.FULL, "in-flight capacity exceeded")
            queued = self._valid_queued()
            if not queued:
                return self._result(ResultCode.REFUSED, "no valid queued ticket")
            ticket = queued[0]
            ticket.state = TicketState.ADMITTED
            ticket.generation = self.engine_generation
            return self._result(ResultCode.OK, "ticket admitted", ticket_id=ticket.ticket_id)

    def complete_ticket(self, ticket_id: str, *, generation: int, success: bool,
                        uncertain: bool = False, cancelled: bool = False) -> Result:
        with self._lock:
            ticket = self.tickets.get(ticket_id)
            if ticket is None:
                return self._result(ResultCode.NOT_FOUND, "ticket does not exist")
            if ticket.state is not TicketState.ADMITTED:
                return self._result(ResultCode.CONFLICT, "ticket is not admitted", ticket_id=ticket_id)
            if ticket.generation != generation or generation != self.engine_generation:
                ticket.state = TicketState.UNCERTAIN
                self.recovery = RecoveryState.FENCED
                self.admission = Admission.CLOSED
                return self._result(ResultCode.STALE, "ticket completion generation mismatch; execution is uncertain", ticket_id=ticket_id)
            ticket.state = TicketState.UNCERTAIN if uncertain else (
                TicketState.CANCELLED if cancelled else (TicketState.COMPLETED if success else TicketState.FAILED)
            )
            return self._result(ResultCode.OK, "ticket terminal", ticket_id=ticket_id)

    def cancel(self, ticket_id: str) -> Result:
        with self._lock:
            ticket = self.tickets.get(ticket_id)
            if ticket is None:
                return self._result(ResultCode.NOT_FOUND, "ticket does not exist")
            if ticket.state is TicketState.ADMITTED:
                if ticket.cancel_requested:
                    return self._result(ResultCode.PENDING, "cancellation is already requested", ticket_id=ticket_id)
                ticket.cancel_requested = True
                return self._result(ResultCode.PENDING, "cancellation requested; ticket remains in flight", ticket_id=ticket_id)
            if ticket.state is not TicketState.QUEUED:
                return self._result(ResultCode.CONFLICT, "ticket is already terminal", ticket_id=ticket_id)
            ticket.state = TicketState.CANCELLED
            effects = self._cancel_unissued_demand_load_locked()
            return self._result(ResultCode.OK, "ticket cancelled", effects=effects, ticket_id=ticket_id)

    def expire(self) -> Result:
        with self._lock:
            self._expire_locked()
            effects = self._cancel_unissued_demand_load_locked()
            return self._result(ResultCode.OK, "expired tickets reconciled", effects=effects)

    def _cancel_unissued_demand_load_locked(self) -> tuple[Effect, ...]:
        op = self.operation
        if op is None or op.kind != "load" or op.explicit or op.phase != "issued":
            return ()
        valid = {t.ticket_id for t in self._valid_queued()}
        if valid:
            op.requested = sorted(valid)
            return ()
        # The spawn effect was emitted: its physical outcome must still be reconciled.
        # A caller that has not executed it must use cancel_before_effect instead.
        return ()

    def authorize_spawn(self, effect: Effect) -> Result:
        """Revalidate load permission immediately before the caller emits spawn."""
        with self._lock:
            op = self.operation
            if op is None or op.operation_id != effect.operation_id or op.kind != "load":
                return self._result(ResultCode.STALE, "load operation is no longer current")
            if op.generation != effect.generation or effect.generation != self.engine_generation:
                self.residency = Residency.UNKNOWN
                self.resource = ResourceState.UNKNOWN
                self.recovery = RecoveryState.FENCED
                return self._result(ResultCode.STALE, "generation mismatch fenced spawn")
            self._expire_locked()
            if self.manual_hold or self.recovery is not RecoveryState.RECONCILED or not self.fence.thermal_ok or not self.fence.preflight_ok:
                self.residency = Residency.UNLOADED
                self.resource = ResourceState.NOT_OWNED
                self.operation = None
                return self._result(ResultCode.REFUSED, "load fence changed before spawn")
            if not op.explicit and not self._valid_queued():
                self.residency = Residency.UNLOADED
                self.resource = ResourceState.NOT_OWNED
                self.operation = None
                return self._result(ResultCode.OK, "demand load cancelled before spawn")
            op.phase = "spawn_emitted"
            return self._result(ResultCode.PENDING, "spawn authorized", op=op)

    def spawn_complete(self, effect: Effect, *, success: bool, resource_acquired: bool) -> Result:
        with self._lock:
            op = self.operation
            if op is None or op.operation_id != effect.operation_id or op.kind != "load":
                if self._effect_key(effect) in self._completed_effects:
                    return self._result(ResultCode.CONFLICT, "duplicate spawn completion")
                self.residency = Residency.UNKNOWN
                self.resource = ResourceState.UNKNOWN
                self.recovery = RecoveryState.FENCED
                return self._result(ResultCode.STALE, "stale spawn evidence fenced resources")
            if op.generation != effect.generation or effect.generation != self.engine_generation:
                self.residency = Residency.UNKNOWN
                self.resource = ResourceState.UNKNOWN
                self.recovery = RecoveryState.FENCED
                return self._result(ResultCode.STALE, "generation mismatch fenced resources", op=op)
            if op.phase != "spawn_emitted":
                return self._result(ResultCode.CONFLICT, "spawn was not authorized or already completed", op=op)
            self._completed_effects.append(self._effect_key(effect))
            if not success:
                if resource_acquired:
                    self.residency = Residency.UNKNOWN
                    self.resource = ResourceState.UNKNOWN
                    self.recovery = RecoveryState.FENCED
                else:
                    self.residency = Residency.UNLOADED
                    self.resource = ResourceState.NOT_OWNED
                self.operation = None
                return self._result(ResultCode.FAILED, "spawn failed; no ticket replayed")
            if not resource_acquired:
                self.residency = Residency.UNKNOWN
                self.resource = ResourceState.UNKNOWN
                self.recovery = RecoveryState.FENCED
                self.operation = None
                return self._result(ResultCode.FAILED, "spawn outcome lacks resource ownership evidence")
            crossed_hold = op.crossed_hold or self.manual_hold
            self.residency = Residency.LOADED
            self.resource = ResourceState.OWNED
            self.operation = None
            safe_to_admit = (
                not crossed_hold
                and self.service is ServiceAvailability.READY
                and self.recovery is RecoveryState.RECONCILED
                and self.fence.thermal_ok
                and self.fence.preflight_ok
            )
            self.admission = Admission.OPEN if safe_to_admit else Admission.CLOSED
            if not safe_to_admit:
                return self._result(ResultCode.OK, "spawn reconciled behind a hold or safety fence")
            return self._result(ResultCode.OK, "loaded; queued tickets remain parked until admission")

    def cancel_before_effect(self, operation_id: str) -> Result:
        """Atomically cancel a reserved load before the caller emits its spawn effect.

        The caller must obtain this decision immediately before effect execution. Once
        it returns PENDING, the effect is considered emitted and needs completion.
        """
        with self._lock:
            op = self.operation
            if op is None or op.operation_id != operation_id or op.kind != "load":
                return self._result(ResultCode.STALE, "load operation is no longer current")
            self._expire_locked()
            if op.explicit or self._valid_queued():
                return self._result(ResultCode.PENDING, "load remains authorized", op=op)
            self.residency = Residency.UNLOADED
            self.resource = ResourceState.NOT_OWNED
            self.operation = None
            return self._result(ResultCode.OK, "unissued demand load cancelled")

    def load(self) -> Result:
        with self._lock:
            return self._issue_load_locked(explicit=True)

    def lock(self) -> Result:
        with self._lock:
            if self.operation is not None and self.operation.kind == "lock_drain_unload":
                return self._result(ResultCode.CONFLICT, "combined operation is active", op=self.operation)
            self.manual_hold = True
            self.admission = Admission.CLOSED
            op = self.operation
            if op is not None and op.kind == "load":
                op.crossed_hold = True
            return self._result(ResultCode.OK, "manual hold active")

    def unlock(self) -> Result:
        with self._lock:
            if self.operation is not None and self.operation.kind == "lock_drain_unload":
                return self._result(ResultCode.CONFLICT, "combined operation is active", op=self.operation)
            self.manual_hold = False
            self.admission = Admission.OPEN if self.recovery is RecoveryState.RECONCILED and self.fence.thermal_ok and self.fence.preflight_ok else Admission.CLOSED
            if self.residency is Residency.UNLOADED and self._valid_queued():
                return self._issue_load_locked(explicit=False)
            return self._result(ResultCode.OK, "manual hold cleared")

    def unload(self) -> Result:
        with self._lock:
            if self.operation is not None:
                return self._result(ResultCode.CONFLICT, "another lifecycle operation is active", op=self.operation)
            if self.in_flight:
                return self._result(ResultCode.CONFLICT, "admitted work is still in flight")
            if self.residency is Residency.UNLOADED and self.resource is ResourceState.NOT_OWNED:
                return self._result(ResultCode.OK, "already unloaded")
            if self.residency is not Residency.LOADED or self.resource is not ResourceState.OWNED:
                return self._result(ResultCode.REFUSED, "residency or resource state is unknown")
            self.admission = Admission.CLOSED
            self.residency = Residency.UNLOADING
            self.resource = ResourceState.RELEASING
            op = self._new_operation("unload", "engine", explicit=False)
            op.pending_resources = {"engine", "vision"}
            effects = tuple(Effect("teardown", op.operation_id, op.generation, resource=r) for r in ("engine", "vision"))
            return self._result(ResultCode.PENDING, "unload effects issued", effects=effects, op=op)

    def lock_drain_unload(self) -> Result:
        with self._lock:
            if self.operation is not None:
                return self._result(ResultCode.CONFLICT, "another lifecycle operation is active", op=self.operation)
            self.manual_hold = True
            self.admission = Admission.CLOSED
            if self.residency is Residency.UNKNOWN or self.resource is ResourceState.UNKNOWN:
                self.recovery = RecoveryState.FENCED
                return self._result(ResultCode.REFUSED, "unknown resource state; hold retained")
            op = self._new_operation("lock_drain_unload", "draining")
            op.pending_resources = set()
            if self.in_flight:
                return self._result(ResultCode.PENDING, "draining admitted tickets", op=op)
            return self._begin_combined_teardown_locked(op)

    def _begin_combined_teardown_locked(self, op: Operation) -> Result:
        if self.residency is Residency.UNLOADED and self.resource is ResourceState.NOT_OWNED:
            op.phase = "done"
            self.operation = None
            return self._result(ResultCode.OK, "hold active; already unloaded")
        if self.residency is not Residency.LOADED or self.resource is not ResourceState.OWNED:
            op.phase = "failed"
            self.residency = Residency.UNKNOWN
            self.resource = ResourceState.UNKNOWN
            self.recovery = RecoveryState.FENCED
            return self._result(ResultCode.FAILED, "teardown state is unknown; hold retained", op=op)
        self.residency = Residency.UNLOADING
        self.resource = ResourceState.RELEASING
        op.phase = "teardown"
        op.pending_resources = {"engine", "vision"}
        effects = tuple(Effect("teardown", op.operation_id, op.generation, resource=r) for r in ("engine", "vision"))
        return self._result(ResultCode.PENDING, "teardown effects issued", effects=effects, op=op)

    def drain_progress(self) -> Result:
        with self._lock:
            op = self.operation
            if op is None or op.kind != "lock_drain_unload" or op.phase != "draining":
                return self._result(ResultCode.CONFLICT, "no combined drain is active")
            if self.in_flight:
                return self._result(ResultCode.PENDING, "admitted tickets remain", op=op)
            return self._begin_combined_teardown_locked(op)

    def drain_timeout(self, operation_id: str) -> Result:
        with self._lock:
            op = self.operation
            if op is None or op.operation_id != operation_id or op.kind != "lock_drain_unload":
                return self._result(ResultCode.STALE, "drain operation is no longer current")
            if op.phase != "draining":
                return self._result(ResultCode.CONFLICT, "operation is no longer draining", op=op)
            op.phase = "failed"
            self.operation = None
            self.manual_hold = True
            self.admission = Admission.CLOSED
            return self._result(ResultCode.FAILED, "drain timed out; hold retained")

    def teardown_complete(self, effect: Effect, *, success: bool, resource_released: bool) -> Result:
        with self._lock:
            op = self.operation
            if op is None or op.operation_id != effect.operation_id:
                if self._effect_key(effect) in self._completed_effects:
                    return self._result(ResultCode.CONFLICT, "duplicate teardown completion")
                # Preserve uncertainty: a late success/failure can be evidence of a process
                # whose ownership is no longer represented by the current operation.
                self.residency = Residency.UNKNOWN
                self.resource = ResourceState.UNKNOWN
                self.recovery = RecoveryState.FENCED
                return self._result(ResultCode.STALE, "stale teardown evidence fenced resources")
            if op.generation != effect.generation or effect.generation != self.engine_generation:
                self.residency = Residency.UNKNOWN
                self.resource = ResourceState.UNKNOWN
                self.recovery = RecoveryState.FENCED
                return self._result(ResultCode.STALE, "generation mismatch fenced resources", op=op)
            if op.kind not in ("unload", "lock_drain_unload") or effect.resource not in op.pending_resources:
                return self._result(ResultCode.CONFLICT, "unexpected or duplicate teardown completion", op=op)
            op.pending_resources.remove(effect.resource)
            self._completed_effects.append(self._effect_key(effect))
            if not success or not resource_released:
                op.failures.append(effect.resource)
                self.residency = Residency.UNKNOWN
                self.resource = ResourceState.UNKNOWN
                self.recovery = RecoveryState.FENCED
            if op.pending_resources:
                return self._result(ResultCode.PENDING, "teardown is incomplete", op=op)
            if op.failures:
                op.phase = "failed"
                self.operation = None
                self.admission = Admission.CLOSED
                return self._result(ResultCode.FAILED, "partial or failed teardown; recovery required")
            self.residency = Residency.UNLOADED
            self.resource = ResourceState.NOT_OWNED
            self.engine_generation += 1
            kind = op.kind
            self.operation = None
            if kind == "unload":
                self.admission = Admission.OPEN if not self.manual_hold and self.recovery is RecoveryState.RECONCILED and self.fence.thermal_ok and self.fence.preflight_ok else Admission.CLOSED
                if self.admission is Admission.OPEN and self._valid_queued():
                    load_result = self._issue_load_locked(explicit=False)
                    return self._result(ResultCode.OK, "unloaded; queued demand scheduled", effects=load_result.effects, op=self.operation)
                return self._result(ResultCode.OK, "unloaded; manual hold unchanged")
            self.manual_hold = True
            self.admission = Admission.CLOSED
            return self._result(ResultCode.OK, "locked, drained, and unloaded")

    def set_fences(self, *, fence: Fence | None = None, recovery: RecoveryState | None = None) -> Result:
        with self._lock:
            if fence is not None:
                self.fence = fence
            if recovery is not None:
                self.recovery = recovery
            safe = self.recovery is RecoveryState.RECONCILED and self.fence.thermal_ok and self.fence.preflight_ok
            if self.manual_hold or not safe or self.service is not ServiceAvailability.READY:
                self.admission = Admission.CLOSED
            elif self.residency is Residency.LOADED and self.resource is ResourceState.OWNED and self.operation is None:
                self.admission = Admission.OPEN
            return self._result(ResultCode.OK, "fences updated")

    def reconcile(self, *, manual_hold: bool, residency: Residency, resource: ResourceState,
                  recovery: RecoveryState, engine_generation: int) -> Result:
        with self._lock:
            self.manual_hold = manual_hold
            self.residency = residency
            self.resource = resource
            self.recovery = recovery
            self.engine_generation = engine_generation
            self.operation = None
            admission_safe = (
                not manual_hold
                and recovery is RecoveryState.RECONCILED
                and self.service is ServiceAvailability.READY
                and ((residency is Residency.UNLOADED and resource is ResourceState.NOT_OWNED)
                     or (residency is Residency.LOADED and resource is ResourceState.OWNED))
            )
            self.admission = Admission.OPEN if admission_safe else Admission.CLOSED
            return self._result(ResultCode.OK, "snapshot reconciled" if recovery is RecoveryState.RECONCILED else "recovery fenced")

    def _check(self) -> None:
        assert self.queued_count >= 0
        assert self.queued_bytes >= 0
        assert self.in_flight >= 0
        assert self.queued_count <= self.limits.max_tickets
        assert self.queued_bytes <= self.limits.max_bytes
        if self.manual_hold:
            assert self.admission is not Admission.OPEN
        if self.residency is Residency.UNKNOWN or self.resource is ResourceState.UNKNOWN:
            assert self.recovery in (RecoveryState.FENCED, RecoveryState.UNKNOWN)
        if self.operation is not None and self.operation.kind == "lock_drain_unload":
            assert self.manual_hold and self.admission is Admission.CLOSED
        for ticket in self.tickets.values():
            assert ticket.size_bytes > 0
            assert ticket.state is not TicketState.QUEUED or ticket.deadline > float("-inf")
