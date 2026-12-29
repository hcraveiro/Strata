"""Pure, inactive model lifecycle coordinator for MLR-02A.

This module has no runtime, process, filesystem, HTTP, or engine integration.
Callers must execute authorized effects outside the coordinator and report their
results with the matching operation and generation identifiers.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
from enum import Enum
import math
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


class OperationPhase(Enum):
    DRAINING = "draining"
    RESERVED = "reserved"
    AUTHORIZED = "authorized"
    PHYSICAL_STARTED = "physical_started"
    TEARDOWN = "teardown"


class EffectPhase(Enum):
    RESERVED = "reserved"
    AUTHORIZED = "authorized"
    PHYSICAL_STARTED = "physical_started"
    COMPLETED = "completed"


class ResultCode(Enum):
    OK = "ok"
    CONFLICT = "conflict"
    REFUSED = "refused"
    FULL = "full"
    NOT_FOUND = "not_found"
    STALE = "stale"
    PENDING = "pending"
    FAILED = "failed"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class Fence:
    """A true value means the named local startup fence is satisfied."""

    thermal_ok: bool = True
    preflight_ok: bool = True


@dataclass(frozen=True)
class Limits:
    """Explicit queue and receipt bounds; none are production defaults.

    A ticket ID conflicts while active or present in the terminal receipt window.
    After receipt eviction it may be reused; this in-memory model does not promise
    exactly-once identity across eviction or process restart.
    """

    max_tickets: int
    max_bytes: int
    max_in_flight: int = 1
    max_ticket_receipts: int = 64
    max_operation_receipts: int = 64

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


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
class EffectReceipt:
    effect: Effect
    success: bool
    resource_released: bool | None


@dataclass(frozen=True)
class Result:
    code: ResultCode
    message: str = ""
    effects: tuple[Effect, ...] = ()
    ticket_id: str | None = None
    operation_id: str | None = None
    follow_up_operation_id: str | None = None
    cancel_ticket_ids: tuple[str, ...] = ()


@dataclass
class Operation:
    operation_id: str
    kind: str
    generation: int
    phase: OperationPhase
    explicit: bool = False
    requested: tuple[str, ...] = ()
    effects: dict[str, Effect] = field(default_factory=dict)
    effect_phases: dict[str, EffectPhase] = field(default_factory=dict)
    receipts: dict[str, EffectReceipt] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)
    crossed_hold: bool = False


class LifecycleCoordinator:
    """Thread-safe pure state machine with a single linearization lock.

    ``clock`` must be a pure, fast monotonic read; it is the only injected callable
    invoked while the state lock is held. Returned effects are reservations only.
    A caller must win the corresponding one-shot authorization transition before
    it may start physical work.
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
        if isinstance(engine_generation, bool) or not isinstance(engine_generation, int) or engine_generation < 0:
            raise ValueError("engine_generation must be a non-negative integer")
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
        self._active_tickets: dict[str, Ticket] = {}
        self._ticket_receipts: OrderedDict[str, Ticket] = OrderedDict()
        self._operation_receipts: OrderedDict[str, Result] = OrderedDict()
        self._effect_receipts: OrderedDict[tuple, EffectReceipt] = OrderedDict()
        self._unresolved_effects: dict[tuple, Effect] = {}
        self._unresolved_overflow = False
        self._sequence = 0
        self._next_operation = 1
        self._check()

    @property
    def tickets(self) -> dict[str, Ticket]:
        """Bounded compatibility snapshot of active tickets and retained receipts."""
        with self._lock:
            tickets = {**self._ticket_receipts, **self._active_tickets}
            return {ticket_id: replace(ticket) for ticket_id, ticket in tickets.items()}

    @property
    def queued_bytes(self) -> int:
        with self._lock:
            return sum(t.size_bytes for t in self._active_tickets.values() if t.state is TicketState.QUEUED)

    @property
    def queued_count(self) -> int:
        with self._lock:
            return sum(t.state is TicketState.QUEUED for t in self._active_tickets.values())

    @property
    def in_flight(self) -> int:
        with self._lock:
            return sum(t.state is TicketState.ADMITTED for t in self._active_tickets.values())

    @property
    def active_ticket_count(self) -> int:
        with self._lock:
            return len(self._active_tickets)

    @property
    def unresolved_effect_count(self) -> int:
        with self._lock:
            return len(self._unresolved_effects) + int(self._unresolved_overflow)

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
                "active_tickets": len(self._active_tickets),
                "ticket_receipts": len(self._ticket_receipts),
                "operation_receipts": len(self._operation_receipts),
                "unresolved_effects": self.unresolved_effect_count,
                "unresolved_overflow": self._unresolved_overflow,
            }

    def _new_operation(self, kind: str, phase: OperationPhase, *, explicit: bool = False) -> Operation:
        op_id = f"mlr-{self._next_operation}"
        self._next_operation += 1
        op = Operation(op_id, kind, self.engine_generation, phase, explicit=explicit)
        self.operation = op
        return op

    @staticmethod
    def _valid_effect(effect: Effect) -> bool:
        return (
            isinstance(effect, Effect)
            and isinstance(effect.kind, str) and bool(effect.kind)
            and isinstance(effect.operation_id, str) and bool(effect.operation_id)
            and type(effect.generation) is int and effect.generation >= 0
            and isinstance(effect.ticket_ids, tuple)
            and all(isinstance(ticket_id, str) and ticket_id for ticket_id in effect.ticket_ids)
            and (effect.resource is None or (isinstance(effect.resource, str) and bool(effect.resource)))
        )

    @staticmethod
    def _effect_key(effect: Effect) -> tuple:
        return effect.operation_id, effect.generation, effect.kind, effect.resource, effect.ticket_ids

    def _has_unresolved_locked(self) -> bool:
        return bool(self._unresolved_effects) or self._unresolved_overflow

    def _retain_unresolved_locked(self, effect: Effect) -> None:
        if not self._valid_effect(effect):
            self._unresolved_overflow = True
            return
        key = self._effect_key(effect)
        if key in self._unresolved_effects:
            return
        if len(self._unresolved_effects) < self.limits.max_operation_receipts:
            self._unresolved_effects[key] = effect
        else:
            # Keep memory bounded without forgetting that unrecorded uncertainty exists.
            self._unresolved_overflow = True

    def _result(self, code: ResultCode, message: str = "", *, effects=(), ticket_id=None,
                operation_id=None, op=None, follow_up_operation_id=None, cancel_ticket_ids=()) -> Result:
        if op is not None:
            operation_id = op.operation_id
        self._check()
        return Result(code, message, tuple(effects), ticket_id, operation_id,
                      follow_up_operation_id, tuple(cancel_ticket_ids))

    def _remember_ticket(self, ticket: Ticket) -> None:
        self._active_tickets.pop(ticket.ticket_id, None)
        self._ticket_receipts[ticket.ticket_id] = ticket
        self._ticket_receipts.move_to_end(ticket.ticket_id)
        while len(self._ticket_receipts) > self.limits.max_ticket_receipts:
            self._ticket_receipts.popitem(last=False)

    def _remember_operation(self, op: Operation, result: Result) -> None:
        self._operation_receipts[op.operation_id] = result
        self._operation_receipts.move_to_end(op.operation_id)
        while len(self._operation_receipts) > self.limits.max_operation_receipts:
            self._operation_receipts.popitem(last=False)

    def operation_result(self, operation_id: str) -> Result | None:
        with self._lock:
            return self._operation_receipts.get(operation_id)

    def _dispatch_allowed(self) -> bool:
        return (
            self.service is ServiceAvailability.READY
            and self.residency is Residency.LOADED
            and self.resource is ResourceState.OWNED
            and self.admission is Admission.OPEN
            and not self.manual_hold
            and self.recovery is RecoveryState.RECONCILED
            and not self._has_unresolved_locked()
            and self.fence.thermal_ok
            and self.fence.preflight_ok
            and self.operation is None
        )

    def _valid_queued(self) -> list[Ticket]:
        now = self._clock()
        return sorted(
            (t for t in self._active_tickets.values() if t.state is TicketState.QUEUED and t.deadline > now),
            key=lambda t: t.sequence,
        )

    def _expire_locked(self) -> tuple[str, ...]:
        now = self._clock()
        cancel_ids: list[str] = []
        for ticket in tuple(self._active_tickets.values()):
            if ticket.deadline > now:
                continue
            if ticket.state is TicketState.QUEUED:
                ticket.state = TicketState.EXPIRED
                self._remember_ticket(ticket)
            elif ticket.state is TicketState.ADMITTED and not ticket.cancel_requested:
                ticket.cancel_requested = True
                cancel_ids.append(ticket.ticket_id)
        return tuple(cancel_ids)

    def _issue_load_locked(self, *, explicit: bool) -> Result:
        cancel_ids = self._expire_locked()
        if self.manual_hold:
            return self._result(ResultCode.REFUSED, "manual hold is active", cancel_ticket_ids=cancel_ids)
        if self.recovery is not RecoveryState.RECONCILED or self._has_unresolved_locked():
            return self._result(ResultCode.REFUSED, "recovery or resource ownership is unresolved", cancel_ticket_ids=cancel_ids)
        if self.service is not ServiceAvailability.READY:
            return self._result(ResultCode.REFUSED, "service is not ready", cancel_ticket_ids=cancel_ids)
        if not self.fence.thermal_ok or not self.fence.preflight_ok:
            return self._result(ResultCode.REFUSED, "thermal or preflight fence is closed", cancel_ticket_ids=cancel_ids)
        if self.residency is Residency.LOADING and self.operation and self.operation.kind == "load":
            if explicit:
                self.operation.explicit = True
            return self._result(ResultCode.PENDING, "load is already in progress", op=self.operation,
                                cancel_ticket_ids=cancel_ids)
        if self.residency is Residency.LOADED and self.resource is ResourceState.OWNED:
            return self._result(ResultCode.OK, "already loaded", cancel_ticket_ids=cancel_ids)
        if self.residency is not Residency.UNLOADED or self.resource is not ResourceState.NOT_OWNED:
            return self._result(ResultCode.REFUSED, "residency or resource state is not safely unloaded",
                                cancel_ticket_ids=cancel_ids)
        if self.operation is not None:
            return self._result(ResultCode.CONFLICT, "another lifecycle operation is active", op=self.operation,
                                cancel_ticket_ids=cancel_ids)
        demand = self._valid_queued() if not explicit else []
        if not explicit and not demand:
            return self._result(ResultCode.REFUSED, "no valid queued demand", cancel_ticket_ids=cancel_ids)
        op = self._new_operation("load", OperationPhase.RESERVED, explicit=explicit)
        op.requested = tuple(t.ticket_id for t in demand)
        effect = Effect("spawn", op.operation_id, op.generation, op.requested, None)
        op.effects["spawn"] = effect
        op.effect_phases["spawn"] = EffectPhase.RESERVED
        self.residency = Residency.LOADING
        self.resource = ResourceState.ACQUIRING
        return self._result(ResultCode.PENDING, "spawn reserved; authorization required", effects=(effect,), op=op,
                            cancel_ticket_ids=cancel_ids)

    def request(self, ticket_id: str, size_bytes: int, deadline: float) -> Result:
        with self._lock:
            cancel_ids = self._expire_locked()
            if not isinstance(ticket_id, str) or not ticket_id:
                return self._result(ResultCode.REFUSED, "ticket_id must be a non-empty string", cancel_ticket_ids=cancel_ids)
            if ticket_id in self._active_tickets or ticket_id in self._ticket_receipts:
                return self._result(ResultCode.CONFLICT, "ticket identity is active or retained", ticket_id=ticket_id,
                                    cancel_ticket_ids=cancel_ids)
            if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes <= 0:
                return self._result(ResultCode.REFUSED, "size_bytes must be a positive integer", ticket_id=ticket_id,
                                    cancel_ticket_ids=cancel_ids)
            if isinstance(deadline, bool) or not isinstance(deadline, (float, int)) or not math.isfinite(deadline):
                return self._result(ResultCode.REFUSED, "deadline must be finite", ticket_id=ticket_id,
                                    cancel_ticket_ids=cancel_ids)
            if deadline <= self._clock():
                return self._result(ResultCode.REFUSED, "deadline has expired", ticket_id=ticket_id,
                                    cancel_ticket_ids=cancel_ids)
            if self.service is not ServiceAvailability.READY:
                return self._result(ResultCode.REFUSED, "service is not ready", ticket_id=ticket_id,
                                    cancel_ticket_ids=cancel_ids)
            if self.queued_count >= self.limits.max_tickets or self.queued_bytes + size_bytes > self.limits.max_bytes:
                return self._result(ResultCode.FULL, "queue capacity exceeded", ticket_id=ticket_id,
                                    cancel_ticket_ids=cancel_ids)
            had_queued = bool(self._valid_queued())
            self._sequence += 1
            ticket = Ticket(ticket_id, size_bytes, float(deadline), self._sequence)
            self._active_tickets[ticket_id] = ticket
            if self.manual_hold or self.admission is not Admission.OPEN:
                return self._result(ResultCode.PENDING, "ticket parked", ticket_id=ticket_id,
                                    cancel_ticket_ids=cancel_ids)
            if self._dispatch_allowed() and self.in_flight < self.limits.max_in_flight and not had_queued:
                ticket.state = TicketState.ADMITTED
                ticket.generation = self.engine_generation
                return self._result(ResultCode.OK, "ticket admitted", ticket_id=ticket_id,
                                    cancel_ticket_ids=cancel_ids)
            load = self._issue_load_locked(explicit=False)
            return self._result(ResultCode.PENDING, "ticket queued", effects=load.effects, ticket_id=ticket_id,
                                op=self.operation, cancel_ticket_ids=cancel_ids + load.cancel_ticket_ids)

    def admit_next(self) -> Result:
        with self._lock:
            cancel_ids = self._expire_locked()
            if self.manual_hold or self.admission is not Admission.OPEN:
                return self._result(ResultCode.REFUSED, "admission is closed", cancel_ticket_ids=cancel_ids)
            if not self._dispatch_allowed():
                return self._result(ResultCode.REFUSED, "engine or a lifecycle fence is unavailable",
                                    cancel_ticket_ids=cancel_ids)
            if self.in_flight >= self.limits.max_in_flight:
                return self._result(ResultCode.FULL, "in-flight capacity exceeded", cancel_ticket_ids=cancel_ids)
            queued = self._valid_queued()
            if not queued:
                return self._result(ResultCode.REFUSED, "no valid queued ticket", cancel_ticket_ids=cancel_ids)
            ticket = queued[0]
            ticket.state = TicketState.ADMITTED
            ticket.generation = self.engine_generation
            return self._result(ResultCode.OK, "ticket admitted", ticket_id=ticket.ticket_id,
                                cancel_ticket_ids=cancel_ids)

    def complete_ticket(self, ticket_id: str, *, generation: int, success: bool,
                        uncertain: bool = False, cancelled: bool = False) -> Result:
        with self._lock:
            ticket = self._active_tickets.get(ticket_id)
            if ticket is None:
                return self._result(ResultCode.NOT_FOUND, "ticket is not active", ticket_id=ticket_id)
            if ticket.state is not TicketState.ADMITTED:
                return self._result(ResultCode.CONFLICT, "ticket is not admitted", ticket_id=ticket_id)
            if ticket.generation != generation or generation != self.engine_generation:
                ticket.state = TicketState.UNCERTAIN
                self._remember_ticket(ticket)
                self.recovery = RecoveryState.FENCED
                self.admission = Admission.CLOSED
                return self._result(ResultCode.STALE, "ticket generation mismatch; execution is uncertain",
                                    ticket_id=ticket_id)
            ticket.state = TicketState.UNCERTAIN if uncertain else (
                TicketState.CANCELLED if cancelled else (TicketState.COMPLETED if success else TicketState.FAILED)
            )
            self._remember_ticket(ticket)
            return self._result(ResultCode.OK, "ticket terminal", ticket_id=ticket_id)

    def cancel(self, ticket_id: str) -> Result:
        with self._lock:
            ticket = self._active_tickets.get(ticket_id)
            if ticket is None:
                return self._result(ResultCode.NOT_FOUND, "ticket is not active", ticket_id=ticket_id)
            if ticket.state is TicketState.ADMITTED:
                if ticket.cancel_requested:
                    return self._result(ResultCode.PENDING, "cancellation is already requested", ticket_id=ticket_id)
                ticket.cancel_requested = True
                return self._result(ResultCode.PENDING, "cancellation requested; ticket remains in flight", ticket_id=ticket_id)
            if ticket.state is not TicketState.QUEUED:
                return self._result(ResultCode.CONFLICT, "ticket is already terminal", ticket_id=ticket_id)
            ticket.state = TicketState.CANCELLED
            self._remember_ticket(ticket)
            self._cancel_unissued_demand_load_locked()
            return self._result(ResultCode.OK, "ticket cancelled", ticket_id=ticket_id)

    def expire(self) -> Result:
        with self._lock:
            cancel_ids = self._expire_locked()
            self._cancel_unissued_demand_load_locked()
            return self._result(ResultCode.OK, "expired tickets reconciled", cancel_ticket_ids=cancel_ids)

    def _cancel_unissued_demand_load_locked(self) -> None:
        op = self.operation
        if op is None or op.kind != "load" or op.explicit or op.phase is not OperationPhase.RESERVED:
            return
        if not self._valid_queued():
            self._cancel_reserved_load_locked(op, "all demand expired or cancelled before authorization")

    def _cancel_reserved_load_locked(self, op: Operation, message: str) -> Result:
        if self.operation is not op or op.phase is not OperationPhase.RESERVED:
            return self._result(ResultCode.CONFLICT, "load effect is no longer reserved", op=op)
        if self._has_unresolved_locked():
            self.residency = Residency.UNKNOWN
            self.resource = ResourceState.UNKNOWN
            self.recovery = RecoveryState.FENCED
            self.admission = Admission.CLOSED
            self.operation = None
            result = self._result(ResultCode.UNCERTAIN, "reserved load cancelled but stale physical evidence remains",
                                  operation_id=op.operation_id)
        else:
            self.residency = Residency.UNLOADED
            self.resource = ResourceState.NOT_OWNED
            self.operation = None
            result = self._result(ResultCode.OK, message, operation_id=op.operation_id)
        self._remember_operation(op, result)
        return result

    def _validate_effect(self, op: Operation, effect: Effect, *, kind: str, resource: str | None) -> str | None:
        if not self._valid_effect(effect):
            return "effect identity is malformed"
        expected = op.effects.get(resource or kind)
        if expected is None or effect != expected:
            return "effect identity, kind, resource, generation, or ticket identity mismatch"
        if (effect.kind != kind or effect.operation_id != op.operation_id
                or effect.generation != op.generation or effect.generation != self.engine_generation):
            return "effect identity mismatch"
        if effect.resource != resource:
            return "effect resource mismatch"
        return None

    def authorize_spawn(self, effect: Effect) -> Result:
        """Win the one-shot RESERVED -> AUTHORIZED transition for the exact spawn effect."""
        with self._lock:
            op = self.operation
            if op is None or op.kind != "load":
                return self._stale_effect_locked(effect, "no matching load operation")
            mismatch = self._validate_effect(op, effect, kind="spawn", resource=None)
            if mismatch:
                return self._stale_effect_locked(effect, mismatch, op=op)
            if op.phase is not OperationPhase.RESERVED or op.effect_phases.get("spawn") is not EffectPhase.RESERVED:
                return self._result(ResultCode.CONFLICT, "spawn authorization is one-shot", op=op)
            cancel_ids = self._expire_locked()
            if (self.manual_hold or self.recovery is not RecoveryState.RECONCILED or self._has_unresolved_locked()
                    or not self.fence.thermal_ok or not self.fence.preflight_ok
                    or self.service is not ServiceAvailability.READY):
                result = self._cancel_reserved_load_locked(op, "load fence changed before authorization")
                refused = self._result(ResultCode.REFUSED, result.message, operation_id=op.operation_id,
                                       cancel_ticket_ids=cancel_ids)
                self._remember_operation(op, refused)
                return refused
            if not op.explicit and not self._valid_queued():
                result = self._cancel_reserved_load_locked(op, "no valid demand remains before authorization")
                return self._result(result.code, result.message, operation_id=op.operation_id,
                                    cancel_ticket_ids=cancel_ids)
            op.phase = OperationPhase.AUTHORIZED
            op.effect_phases["spawn"] = EffectPhase.AUTHORIZED
            return self._result(ResultCode.PENDING, "spawn authorized once", op=op, cancel_ticket_ids=cancel_ids)

    def cancel_before_effect(self, operation_id: str) -> Result:
        """Cancel only a RESERVED load. AUTHORIZED effects can no longer be rolled back."""
        with self._lock:
            op = self.operation
            if op is None or op.operation_id != operation_id or op.kind != "load":
                return self._result(ResultCode.STALE, "load operation is no longer current", operation_id=operation_id)
            if op.phase is not OperationPhase.RESERVED:
                return self._result(ResultCode.CONFLICT, "authorized or started effect cannot be cancelled as unissued", op=op)
            cancel_ids = self._expire_locked()
            if op.explicit or self._valid_queued():
                return self._result(ResultCode.PENDING, "reserved load remains eligible; authorization is still required",
                                    op=op, cancel_ticket_ids=cancel_ids)
            return self._cancel_reserved_load_locked(op, "reserved demand load cancelled before authorization")

    def spawn_started(self, effect: Effect) -> Result:
        with self._lock:
            op = self.operation
            if op is None or op.kind != "load":
                return self._stale_effect_locked(effect, "no matching load operation")
            mismatch = self._validate_effect(op, effect, kind="spawn", resource=None)
            if mismatch:
                return self._stale_effect_locked(effect, mismatch, op=op)
            if op.phase is not OperationPhase.AUTHORIZED or op.effect_phases.get("spawn") is not EffectPhase.AUTHORIZED:
                return self._result(ResultCode.CONFLICT, "spawn is not authorized or already started", op=op)
            op.phase = OperationPhase.PHYSICAL_STARTED
            op.effect_phases["spawn"] = EffectPhase.PHYSICAL_STARTED
            return self._result(ResultCode.PENDING, "physical spawn started", op=op)

    def spawn_complete(self, effect: Effect, *, success: bool, resource_acquired: bool) -> Result:
        with self._lock:
            if type(success) is not bool or type(resource_acquired) is not bool:
                self._stale_effect_locked(effect, "malformed spawn completion outcome")
                return self._result(ResultCode.UNCERTAIN, "malformed spawn outcome retained as uncertainty",
                                    operation_id=getattr(effect, "operation_id", None))
            op = self.operation
            if op is None or op.kind != "load":
                return self._complete_effect_without_operation(effect, success=success,
                                                               resource_released=resource_acquired)
            mismatch = self._validate_effect(op, effect, kind="spawn", resource=None)
            if mismatch:
                return self._complete_effect_without_operation(effect, success=success,
                                                               resource_released=resource_acquired)
            if op.phase is not OperationPhase.PHYSICAL_STARTED:
                return self._result(ResultCode.CONFLICT, "spawn completion requires physical-start evidence", op=op)
            receipt = EffectReceipt(effect, success, resource_acquired)
            if not self._accept_effect_receipt_locked(receipt):
                return self._result(ResultCode.CONFLICT, "duplicate or conflicting spawn receipt", op=op)
            self._unresolved_effects.pop(self._effect_key(effect), None)
            if not success or not resource_acquired:
                if resource_acquired:
                    self._set_unknown_locked(effect)
                    result = self._finish_operation_locked(op, ResultCode.UNCERTAIN,
                                                           "spawn failure has uncertain resource ownership")
                else:
                    self.residency = Residency.UNLOADED
                    self.resource = ResourceState.NOT_OWNED
                    self.recovery = RecoveryState.RECOVERING
                    self.admission = Admission.CLOSED
                    result = self._finish_operation_locked(op, ResultCode.FAILED,
                                                           "spawn failed; explicit reconciliation required; tickets were not replayed")
                return result
            held_or_fenced = (
                self.manual_hold or op.crossed_hold or self.recovery is not RecoveryState.RECONCILED
                or self._has_unresolved_locked() or not self.fence.thermal_ok or not self.fence.preflight_ok
                or self.service is not ServiceAvailability.READY
            )
            if held_or_fenced:
                physically_uncertain = self._has_unresolved_locked()
                self.residency = Residency.UNKNOWN if physically_uncertain else Residency.LOADED
                self.resource = ResourceState.UNKNOWN if physically_uncertain else ResourceState.OWNED
                self.admission = Admission.CLOSED
                code = ResultCode.UNCERTAIN if physically_uncertain else ResultCode.OK
            else:
                self.residency = Residency.LOADED
                self.resource = ResourceState.OWNED
                self.admission = Admission.OPEN
                code = ResultCode.OK
            return self._finish_operation_locked(
                op, code,
                "spawn remains physically uncertain behind stale evidence" if self._has_unresolved_locked()
                else "spawn reconciled behind hold or fence" if held_or_fenced else "model loaded",
            )

    def _stale_effect_locked(self, effect: Effect, reason: str, *, op: Operation | None = None) -> Result:
        if isinstance(effect, Effect):
            self._retain_unresolved_locked(effect)
            self.recovery = RecoveryState.FENCED
            self.residency = Residency.UNKNOWN
            self.resource = ResourceState.UNKNOWN
            self.admission = Admission.CLOSED
        return self._result(ResultCode.STALE, reason, operation_id=op.operation_id if op else getattr(effect, "operation_id", None))

    def _accept_effect_receipt_locked(self, receipt: EffectReceipt) -> bool:
        key = self._effect_key(receipt.effect)
        previous = self._effect_receipts.get(key)
        if previous is not None:
            if previous != receipt:
                self._retain_unresolved_locked(receipt.effect)
                self.recovery = RecoveryState.FENCED
                self.residency = Residency.UNKNOWN
                self.resource = ResourceState.UNKNOWN
                self.admission = Admission.CLOSED
            return False
        self._effect_receipts[key] = receipt
        self._effect_receipts.move_to_end(key)
        while len(self._effect_receipts) > self.limits.max_operation_receipts:
            self._effect_receipts.popitem(last=False)
        return True

    def _complete_effect_without_operation(self, effect: Effect, *, success: bool,
                                           resource_released: bool | None) -> Result:
        if not self._valid_effect(effect):
            return self._stale_effect_locked(effect, "malformed completion effect")
        key = self._effect_key(effect)
        receipt = EffectReceipt(effect, success, resource_released)
        previous = self._effect_receipts.get(key)
        if previous is not None:
            if previous != receipt:
                self._retain_unresolved_locked(effect)
                self.recovery = RecoveryState.FENCED
                self.residency = Residency.UNKNOWN
                self.resource = ResourceState.UNKNOWN
                self.admission = Admission.CLOSED
                return self._result(ResultCode.UNCERTAIN, "conflicting duplicate receipt fenced resources",
                                    operation_id=effect.operation_id)
            return self._result(ResultCode.CONFLICT, "duplicate completion receipt", operation_id=effect.operation_id)
        self._effect_receipts[key] = receipt
        self._effect_receipts.move_to_end(key)
        while len(self._effect_receipts) > self.limits.max_operation_receipts:
            self._effect_receipts.popitem(last=False)
        self._retain_unresolved_locked(effect)
        self.recovery = RecoveryState.FENCED
        self.residency = Residency.UNKNOWN
        self.resource = ResourceState.UNKNOWN
        self.admission = Admission.CLOSED
        return self._result(ResultCode.STALE, "stale completion retained as unresolved evidence",
                            operation_id=effect.operation_id)

    def _set_unknown_locked(self, effect: Effect) -> None:
        self._retain_unresolved_locked(effect)
        self.recovery = RecoveryState.FENCED
        self.residency = Residency.UNKNOWN
        self.resource = ResourceState.UNKNOWN
        self.admission = Admission.CLOSED

    def _finish_operation_locked(self, op: Operation, code: ResultCode, message: str, *,
                                 effects=(), follow_up_operation_id=None) -> Result:
        self.operation = None
        result = self._result(code, message, effects=effects, operation_id=op.operation_id,
                              follow_up_operation_id=follow_up_operation_id)
        self._remember_operation(op, result)
        return result

    def load(self) -> Result:
        with self._lock:
            return self._issue_load_locked(explicit=True)

    def lock(self) -> Result:
        with self._lock:
            if self.operation is not None and self.operation.kind == "lock_drain_unload":
                return self._result(ResultCode.CONFLICT, "combined operation is active", op=self.operation)
            self.manual_hold = True
            self.admission = Admission.CLOSED
            if self.operation is not None and self.operation.kind == "load":
                self.operation.crossed_hold = True
            return self._result(ResultCode.OK, "manual hold active")

    def unlock(self) -> Result:
        with self._lock:
            if self.operation is not None and self.operation.kind == "lock_drain_unload":
                return self._result(ResultCode.CONFLICT, "combined operation is active", op=self.operation)
            self.manual_hold = False
            safe = (self.recovery is RecoveryState.RECONCILED and not self._has_unresolved_locked()
                    and self.fence.thermal_ok and self.fence.preflight_ok
                    and self.service is ServiceAvailability.READY)
            if self.operation is not None and self.operation.kind == "load" and safe:
                self.operation.crossed_hold = False
            self.admission = Admission.OPEN if safe else Admission.CLOSED
            if self.residency is Residency.UNLOADED and self._valid_queued() and safe:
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
            op = self._new_operation("unload", OperationPhase.TEARDOWN)
            self._reserve_teardown_effects(op)
            return self._result(ResultCode.PENDING, "teardown effects reserved", effects=tuple(op.effects.values()), op=op)

    def _reserve_teardown_effects(self, op: Operation) -> None:
        for resource_name in ("engine", "vision"):
            effect = Effect("teardown", op.operation_id, op.generation, (), resource_name)
            op.effects[resource_name] = effect
            op.effect_phases[resource_name] = EffectPhase.RESERVED

    def authorize_teardown(self, effect: Effect) -> Result:
        with self._lock:
            op = self.operation
            if op is None or op.kind not in ("unload", "lock_drain_unload"):
                return self._stale_effect_locked(effect, "no matching teardown operation")
            mismatch = self._validate_effect(op, effect, kind="teardown", resource=getattr(effect, "resource", None))
            if mismatch:
                return self._stale_effect_locked(effect, mismatch, op=op)
            name = effect.resource
            if op.effect_phases.get(name) is not EffectPhase.RESERVED:
                return self._result(ResultCode.CONFLICT, "teardown authorization is one-shot", op=op)
            op.effect_phases[name] = EffectPhase.AUTHORIZED
            return self._result(ResultCode.PENDING, "teardown effect authorized once", op=op)

    def teardown_started(self, effect: Effect) -> Result:
        with self._lock:
            op = self.operation
            if op is None or op.kind not in ("unload", "lock_drain_unload"):
                return self._stale_effect_locked(effect, "no matching teardown operation")
            mismatch = self._validate_effect(op, effect, kind="teardown", resource=getattr(effect, "resource", None))
            if mismatch:
                return self._stale_effect_locked(effect, mismatch, op=op)
            name = effect.resource
            if op.effect_phases.get(name) is not EffectPhase.AUTHORIZED:
                return self._result(ResultCode.CONFLICT, "teardown is not authorized or already started", op=op)
            op.effect_phases[name] = EffectPhase.PHYSICAL_STARTED
            return self._result(ResultCode.PENDING, "physical teardown started", op=op)

    def lock_drain_unload(self) -> Result:
        with self._lock:
            if self.operation is not None:
                return self._result(ResultCode.CONFLICT, "another lifecycle operation is active", op=self.operation)
            self.manual_hold = True
            self.admission = Admission.CLOSED
            if self.residency is Residency.UNKNOWN or self.resource is ResourceState.UNKNOWN or self._has_unresolved_locked():
                self.recovery = RecoveryState.FENCED
                return self._result(ResultCode.REFUSED, "unknown resource state; hold retained")
            op = self._new_operation("lock_drain_unload", OperationPhase.DRAINING)
            if self.in_flight:
                return self._result(ResultCode.PENDING, "draining admitted tickets", op=op)
            return self._begin_combined_teardown_locked(op)

    def _begin_combined_teardown_locked(self, op: Operation) -> Result:
        if self.residency is Residency.UNLOADED and self.resource is ResourceState.NOT_OWNED:
            return self._finish_operation_locked(op, ResultCode.OK, "hold active; already unloaded")
        if self.residency is not Residency.LOADED or self.resource is not ResourceState.OWNED:
            self.residency = Residency.UNKNOWN
            self.resource = ResourceState.UNKNOWN
            self.recovery = RecoveryState.FENCED
            return self._finish_operation_locked(op, ResultCode.UNCERTAIN, "teardown state unknown; hold retained")
        self.residency = Residency.UNLOADING
        self.resource = ResourceState.RELEASING
        op.phase = OperationPhase.TEARDOWN
        self._reserve_teardown_effects(op)
        return self._result(ResultCode.PENDING, "teardown effects reserved", effects=tuple(op.effects.values()), op=op)

    def drain_progress(self) -> Result:
        with self._lock:
            op = self.operation
            if op is None or op.kind != "lock_drain_unload" or op.phase is not OperationPhase.DRAINING:
                return self._result(ResultCode.CONFLICT, "no combined drain is active")
            if self.in_flight:
                return self._result(ResultCode.PENDING, "admitted tickets remain", op=op)
            return self._begin_combined_teardown_locked(op)

    def drain_timeout(self, operation_id: str) -> Result:
        with self._lock:
            op = self.operation
            if op is None or op.operation_id != operation_id or op.kind != "lock_drain_unload":
                return self._result(ResultCode.STALE, "drain operation is no longer current", operation_id=operation_id)
            if op.phase is not OperationPhase.DRAINING:
                return self._result(ResultCode.CONFLICT, "operation is no longer draining", op=op)
            result = self._finish_operation_locked(op, ResultCode.FAILED, "drain timed out; hold retained")
            self.manual_hold = True
            self.admission = Admission.CLOSED
            return result

    def teardown_complete(self, effect: Effect, *, success: bool, resource_released: bool) -> Result:
        with self._lock:
            if type(success) is not bool or type(resource_released) is not bool:
                self._stale_effect_locked(effect, "malformed teardown completion outcome")
                return self._result(ResultCode.UNCERTAIN, "malformed teardown outcome retained as uncertainty",
                                    operation_id=getattr(effect, "operation_id", None))
            op = self.operation
            if op is None or op.kind not in ("unload", "lock_drain_unload"):
                return self._complete_effect_without_operation(effect, success=success,
                                                               resource_released=resource_released)
            mismatch = self._validate_effect(op, effect, kind="teardown", resource=getattr(effect, "resource", None))
            if mismatch:
                return self._complete_effect_without_operation(effect, success=success,
                                                               resource_released=resource_released)
            name = effect.resource
            if op.effect_phases.get(name) is not EffectPhase.PHYSICAL_STARTED:
                return self._result(ResultCode.CONFLICT, "teardown completion requires physical-start evidence", op=op)
            receipt = EffectReceipt(effect, success, resource_released)
            if not self._accept_effect_receipt_locked(receipt):
                return self._result(ResultCode.CONFLICT, "duplicate or conflicting teardown receipt", op=op)
            op.effect_phases[name] = EffectPhase.COMPLETED
            op.receipts[name] = receipt
            if not success or not resource_released:
                op.failures.append(name)
                self._set_unknown_locked(effect)
            if len(op.receipts) < 2:
                return self._result(ResultCode.PENDING, "teardown is incomplete", op=op)
            if op.failures or self._has_unresolved_locked():
                result = self._finish_operation_locked(op, ResultCode.UNCERTAIN,
                                                       "partial or unresolved teardown; recovery required")
                self.manual_hold = self.manual_hold or op.kind == "lock_drain_unload"
                self.admission = Admission.CLOSED
                return result
            original_kind = op.kind
            original_id = op.operation_id
            self.residency = Residency.UNLOADED
            self.resource = ResourceState.NOT_OWNED
            self.engine_generation += 1
            self.manual_hold = self.manual_hold or original_kind == "lock_drain_unload"
            self.admission = Admission.CLOSED if self.manual_hold else Admission.OPEN
            base = self._finish_operation_locked(op, ResultCode.OK,
                                                 "locked, drained, and unloaded" if self.manual_hold else "unloaded")
            if original_kind == "unload" and self.admission is Admission.OPEN and self._valid_queued():
                load_result = self._issue_load_locked(explicit=False)
                follow = self.operation.operation_id if self.operation is not None else None
                final = self._result(ResultCode.OK, base.message, effects=load_result.effects,
                                     operation_id=original_id, follow_up_operation_id=follow)
                self._remember_operation(op, final)
                return final
            return base

    def operation_timeout(self, operation_id: str) -> Result:
        with self._lock:
            op = self.operation
            if op is None or op.operation_id != operation_id:
                return self._result(ResultCode.STALE, "operation is no longer active", operation_id=operation_id)
            if op.phase is OperationPhase.DRAINING:
                return self.drain_timeout(operation_id)
            if op.kind == "load":
                if op.phase is OperationPhase.RESERVED:
                    self.residency = Residency.UNLOADED
                    self.resource = ResourceState.NOT_OWNED
                    return self._finish_operation_locked(op, ResultCode.FAILED,
                                                         "load timed out before authorization; no spawn was issued")
                effect = op.effects["spawn"]
                self._set_unknown_locked(effect)
                return self._finish_operation_locked(op, ResultCode.UNCERTAIN,
                                                     "load timed out after authorization; physical state unknown")
            started = any(phase in (EffectPhase.AUTHORIZED, EffectPhase.PHYSICAL_STARTED, EffectPhase.COMPLETED)
                          for phase in op.effect_phases.values())
            if started:
                for effect in op.effects.values():
                    self._retain_unresolved_locked(effect)
                self.residency = Residency.UNKNOWN
                self.resource = ResourceState.UNKNOWN
                self.recovery = RecoveryState.FENCED
                self.admission = Admission.CLOSED
                return self._finish_operation_locked(op, ResultCode.UNCERTAIN,
                                                     "teardown timed out after authorization; physical state unknown")
            if op.kind in ("unload", "lock_drain_unload"):
                self.residency = Residency.LOADED
                self.resource = ResourceState.OWNED
                self.admission = Admission.CLOSED if self.manual_hold else Admission.OPEN
            result = self._finish_operation_locked(op, ResultCode.FAILED,
                                                   "teardown cancelled before any effect authorization")
            return result

    def set_fences(self, *, fence: Fence | None = None, recovery: RecoveryState | None = None) -> Result:
        with self._lock:
            if recovery is not None and recovery is not self.recovery:
                return self._result(ResultCode.REFUSED, "only explicit reconciliation may change recovery state")
            if fence is not None:
                self.fence = fence
            safe = (self.recovery is RecoveryState.RECONCILED and not self._has_unresolved_locked()
                    and self.fence.thermal_ok and self.fence.preflight_ok
                    and self.service is ServiceAvailability.READY)
            if self.manual_hold or not safe:
                self.admission = Admission.CLOSED
                return self._result(ResultCode.OK, "fences updated; admission remains closed")
            if self.operation is not None and self.operation.kind == "load":
                return self._result(ResultCode.PENDING, "fences are open; existing load remains coalesced", op=self.operation)
            if self.residency is Residency.LOADED and self.resource is ResourceState.OWNED and self.operation is None:
                self.admission = Admission.OPEN
                return self._result(ResultCode.OK, "fences updated; loaded model admission reopened")
            if self.residency is Residency.UNLOADED and self.resource is ResourceState.NOT_OWNED and self.operation is None:
                self.admission = Admission.OPEN
                if self._valid_queued():
                    load_result = self._issue_load_locked(explicit=False)
                    return self._result(load_result.code, "fences updated; queued demand progressed",
                                        effects=load_result.effects, op=self.operation,
                                        follow_up_operation_id=self.operation.operation_id if self.operation else None)
                return self._result(ResultCode.OK, "fences updated; no valid queued demand")
            self.admission = Admission.CLOSED
            return self._result(ResultCode.REFUSED, "resource or operation state requires explicit reconciliation")

    def reconcile(
        self,
        *,
        manual_hold: bool,
        residency: Residency,
        resource: ResourceState,
        recovery: RecoveryState,
        engine_generation: int,
        quiescence_proven: bool = False,
        all_effects_resolved: bool = False,
        resolved_effects: tuple[EffectReceipt, ...] = (),
        terminal_tickets: tuple[tuple[str, TicketState], ...] = (),
    ) -> Result:
        """Apply a verified snapshot without silently dropping unresolved work.

        Outstanding physical effects require quiescence proof and exact effect
        identities. Admitted tickets require explicit terminal evidence. A caller
        cannot clear UNKNOWN/FENCED by merely setting thermal or preflight state.
        """
        with self._lock:
            if (isinstance(engine_generation, bool) or not isinstance(engine_generation, int)
                    or engine_generation < self.engine_generation):
                return self._result(ResultCode.REFUSED, "engine generation regression is forbidden")
            needs_quiescence = (
                self._has_unresolved_locked()
                or self.residency is Residency.UNKNOWN
                or self.resource is ResourceState.UNKNOWN
                or self.recovery in (RecoveryState.FENCED, RecoveryState.UNKNOWN)
            )
            if (needs_quiescence or all_effects_resolved) and not quiescence_proven:
                return self._result(ResultCode.REFUSED, "unknown physical state requires verified quiescence")
            if any(not isinstance(receipt, EffectReceipt) or not self._valid_effect(receipt.effect)
                   or type(receipt.success) is not bool
                   or (receipt.resource_released is not None and type(receipt.resource_released) is not bool)
                   for receipt in resolved_effects):
                return self._result(ResultCode.REFUSED, "resolved effects require typed terminal receipts")
            resolved_keys = {self._effect_key(receipt.effect) for receipt in resolved_effects}
            if not all_effects_resolved and not set(self._unresolved_effects).issubset(resolved_keys):
                return self._result(ResultCode.REFUSED, "reconciliation does not identify every unresolved effect")
            if self._unresolved_overflow and not (quiescence_proven and all_effects_resolved):
                return self._result(ResultCode.REFUSED, "overflow uncertainty requires global quiescence proof")
            active_op = self.operation
            if active_op is not None:
                outstanding = {
                    self._effect_key(effect)
                    for name, effect in active_op.effects.items()
                    if active_op.effect_phases.get(name) in (EffectPhase.AUTHORIZED, EffectPhase.PHYSICAL_STARTED)
                    and name not in active_op.receipts
                }
                if outstanding and (not quiescence_proven or (not all_effects_resolved and not outstanding.issubset(resolved_keys))):
                    return self._result(ResultCode.REFUSED, "active physical effects remain unresolved", op=active_op)
                # Reserved effects are cancelled by reconciliation: they never crossed
                # the one-shot authorization boundary and therefore cannot be physical.
            admitted = {key for key, ticket in self._active_tickets.items() if ticket.state is TicketState.ADMITTED}
            terminal_map = dict(terminal_tickets)
            if not admitted.issubset(terminal_map):
                return self._result(ResultCode.REFUSED, "admitted tickets require terminal evidence")
            for ticket_id in admitted:
                state = terminal_map[ticket_id]
                if state not in (TicketState.COMPLETED, TicketState.FAILED, TicketState.CANCELLED, TicketState.UNCERTAIN):
                    return self._result(ResultCode.REFUSED, "invalid terminal ticket evidence")
            for ticket_id in admitted:
                ticket = self._active_tickets[ticket_id]
                ticket.state = terminal_map[ticket_id]
                self._remember_ticket(ticket)
            for receipt in resolved_effects:
                key = self._effect_key(receipt.effect)
                self._effect_receipts[key] = receipt
                self._effect_receipts.move_to_end(key)
                self._unresolved_effects.pop(key, None)
            if all_effects_resolved:
                self._unresolved_effects.clear()
                self._unresolved_overflow = False
            while len(self._effect_receipts) > self.limits.max_operation_receipts:
                self._effect_receipts.popitem(last=False)
            if self.operation is not None:
                self._remember_operation(self.operation, Result(ResultCode.UNCERTAIN, "operation resolved by reconciliation",
                                                                 operation_id=self.operation.operation_id))
            self.operation = None
            self.manual_hold = manual_hold
            self.residency = residency
            self.resource = resource
            self.recovery = recovery
            self.engine_generation = engine_generation
            admission_safe = (
                not manual_hold and recovery is RecoveryState.RECONCILED and not self._has_unresolved_locked()
                and self.service is ServiceAvailability.READY
                and ((residency is Residency.UNLOADED and resource is ResourceState.NOT_OWNED)
                     or (residency is Residency.LOADED and resource is ResourceState.OWNED))
            )
            self.admission = Admission.OPEN if admission_safe else Admission.CLOSED
            if residency is Residency.UNKNOWN or resource is ResourceState.UNKNOWN:
                self.recovery = RecoveryState.FENCED
                self.admission = Admission.CLOSED
                return self._result(ResultCode.UNCERTAIN, "snapshot remains physically unknown")
            if self._has_unresolved_locked():
                self.recovery = RecoveryState.FENCED
                self.admission = Admission.CLOSED
                return self._result(ResultCode.UNCERTAIN, "unresolved stale evidence remains")
            if not manual_hold and residency is Residency.UNLOADED and self.admission is Admission.OPEN and self._valid_queued():
                load_result = self._issue_load_locked(explicit=False)
                return self._result(load_result.code, "reconciled snapshot; queued demand progressed",
                                    effects=load_result.effects, follow_up_operation_id=(
                                        self.operation.operation_id if self.operation else None))
            return self._result(ResultCode.OK, "snapshot reconciled")

    def _check(self) -> None:
        queued = sum(t.state is TicketState.QUEUED for t in self._active_tickets.values())
        queued_bytes = sum(t.size_bytes for t in self._active_tickets.values() if t.state is TicketState.QUEUED)
        in_flight = sum(t.state is TicketState.ADMITTED for t in self._active_tickets.values())
        assert 0 <= queued <= self.limits.max_tickets
        assert 0 <= queued_bytes <= self.limits.max_bytes
        assert 0 <= in_flight <= self.limits.max_in_flight
        assert len(self._ticket_receipts) <= self.limits.max_ticket_receipts
        assert len(self._operation_receipts) <= self.limits.max_operation_receipts
        assert len(self._effect_receipts) <= self.limits.max_operation_receipts
        assert len(self._unresolved_effects) <= self.limits.max_operation_receipts
        if self.manual_hold:
            assert self.admission is not Admission.OPEN
        if self.residency is Residency.UNKNOWN or self.resource is ResourceState.UNKNOWN:
            assert self.recovery in (RecoveryState.FENCED, RecoveryState.UNKNOWN)
        if self.operation is not None and self.operation.kind == "lock_drain_unload":
            assert self.manual_hold and self.admission is Admission.CLOSED
        for ticket in self._active_tickets.values():
            assert type(ticket.size_bytes) is int and ticket.size_bytes > 0
            assert math.isfinite(ticket.deadline)
