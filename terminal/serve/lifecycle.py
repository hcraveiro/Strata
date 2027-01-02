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
from uuid import uuid4

from .lifecycle_evidence import (
    EffectEvidence, ProcessObservation, RecoveryEvidence, classify_effect, verified_unloaded_recovery,
)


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
    DISPATCH_COMMITTED = "dispatch_committed"
    TEARDOWN = "teardown"


class EffectPhase(Enum):
    RESERVED = "reserved"
    AUTHORIZED = "authorized"
    DISPATCH_COMMITTED = "dispatch_committed"
    COMPLETED = "completed"


class ResultCode(Enum):
    OK = "ok"
    CONFLICT = "conflict"
    REFUSED = "refused"
    FULL = "full"
    NOT_FOUND = "not_found"
    EXPIRED = "expired"
    STALE = "stale"
    PENDING = "pending"
    FAILED = "failed"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class Fence:
    """A true value means the named local startup fence is satisfied."""

    thermal_ok: bool = True
    preflight_ok: bool = True

    def __post_init__(self) -> None:
        if type(self.thermal_ok) is not bool or type(self.preflight_ok) is not bool:
            raise ValueError("fences require boolean evidence")


@dataclass(frozen=True)
class Limits:
    """Explicit queue and receipt bounds; none are production defaults.

    A ticket ID conflicts while active or present in the terminal receipt window.
    After receipt eviction it may be reused, but the coordinator assigns a new
    execution ID. Client correlation IDs never authorize completion or cancellation.
    No durable exactly-once guarantee is made across eviction or process restart.
    """

    max_tickets: int
    max_bytes: int
    max_in_flight: int = 1
    max_ticket_receipts: int = 64
    max_operation_receipts: int = 64

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


@dataclass
class Ticket:
    ticket_id: str
    size_bytes: int
    deadline: float
    sequence: int
    execution_id: str
    state: TicketState = TicketState.QUEUED
    generation: int | None = None
    cancel_requested: bool = False
    invocation_claimed: bool = False


@dataclass(frozen=True)
class TerminalTicketEvidence:
    """An exact attempt with verified physical completion, not just a logical result."""

    ticket_id: str
    execution_id: str
    generation: int
    state: TicketState
    physical_finished: bool


@dataclass(frozen=True)
class NativeRecoveryCheckpoint:
    """Exact drained recovery boundary; this is not physical evidence."""

    incarnation: str
    seal: object
    generation: int
    scopes: tuple[tuple[str, str], ...]
    admitted: tuple[tuple[str, str, int], ...]


@dataclass(frozen=True)
class Effect:
    """Reservation identity; ticket_ids contains execution IDs, not client IDs."""

    kind: str
    operation_id: str
    generation: int
    ticket_ids: tuple[str, ...] = ()
    resource: str | None = None


@dataclass(frozen=True)
class EffectReceipt:
    """Physical evidence: the resource flag means acquisition for spawn, release for teardown."""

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
    cancel_ticket_ids: tuple[str, ...] = ()  # Correlation hints, not execution authority.
    execution_id: str | None = None
    cancellations: tuple[tuple[str, str], ...] = ()
    ticket_generation: int | None = None
    invocation_deadline: float | None = None  # Only an exact invocation claim.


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


class LifecycleCoordinator:
    """Thread-safe pure state machine with a single linearization lock.

    ``clock`` must be a pure, fast monotonic read; it is the only injected callable
    invoked while the state lock is held. Returned effects are reservations only.
    Authorization is the one-shot commitment to physical work. The executor must
    consume that grant at most once, immediately before dispatch; *_started records
    logical dispatch commitment, not physical-start proof or a second grant. An
    intervening hold/fence blocks new grants and admission, not committed work.
    Reconciliation must quiesce both
    outstanding grants and physical work, not merely observe absent processes.
    No OS spawn is made atomic by this lock. Public state is observation-only;
    integrations must use methods and returned identities, not mutate attributes.
    Cancellation intents are level-triggered until a verified terminal result.
    """

    def __init__(
        self,
        *,
        limits: Limits,
        clock: Callable[[], float],
        service: ServiceAvailability = ServiceAvailability.READY,
        residency: Residency = Residency.UNLOADED,
        manual_hold: bool = False,
        resource: ResourceState = ResourceState.NOT_OWNED,
        recovery: RecoveryState = RecoveryState.RECONCILED,
        fence: Fence = Fence(),
        engine_generation: int = 0,
    ) -> None:
        if type(engine_generation) is not int or engine_generation < 0:
            raise ValueError("engine_generation must be a non-negative integer")
        if (type(manual_hold) is not bool or not isinstance(service, ServiceAvailability)
                or not isinstance(recovery, RecoveryState) or not isinstance(fence, Fence)
                or not self._stable_pair(residency, resource)):
            raise ValueError("initial snapshot is invalid")
        self._incarnation = uuid4().hex
        self.limits = limits
        self._clock = clock
        self._lock = RLock()
        self.service = service
        self.residency = residency
        self.admission = Admission.CLOSED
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
        self._managed_dispatch = False
        self._physical_evidence_required = False
        self._physical_scopes: dict[str, str] = {}
        self._physical_processes: dict[str, ProcessObservation] = {}
        self._unmanaged_grant_issued = False
        self._invocations: dict[object, Effect] = {}
        self._invocation_grants: set[object] = set()
        self._invocation_dispatches: set[object] = set()
        self._native_invocation: tuple[object, str, str, int] | None = None
        self._recovery_owner: object | None = None
        self._recovery_seal: object | None = None
        if residency is Residency.UNKNOWN:
            self.recovery = RecoveryState.FENCED
        self._project_admission_locked()
        self._check()

    @classmethod
    def for_physical_evidence(cls, *, limits: Limits, clock: Callable[[], float]) -> LifecycleCoordinator:
        """Offline strict construction: replacement starts fenced and held.

        No runtime path constructs this instance. A future host recovery layer
        must contain old incarnations and recover durable hold independently.
        This conservative boundary only reconciles to a verified unloaded state.
        """
        coordinator = cls(limits=limits, clock=clock, residency=Residency.UNKNOWN,
                          resource=ResourceState.UNKNOWN, recovery=RecoveryState.FENCED,
                          manual_hold=True)
        coordinator._physical_evidence_required = True
        coordinator._managed_dispatch = True
        return coordinator

    @property
    def incarnation(self) -> str:
        return self._incarnation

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
                "incarnation": self.incarnation,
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
                "managed_dispatch": self._managed_dispatch,
                "physical_evidence_required": self._physical_evidence_required,
                "active_invocations": len(self._invocations),
                "active_native_invocations": int(self._native_invocation is not None),
                "effect_recovery_closed": self._recovery_owner is not None,
            }

    def _enable_managed_dispatch_locked(self) -> None:
        # Pure model tests may use the low-level API. A coordinator that has
        # ever issued an untracked grant cannot be adopted by a managed executor.
        if self._unmanaged_grant_issued:
            raise RuntimeError("untracked effect grants require a separate recovery boundary")
        self._managed_dispatch = True

    def begin_effect_invocation(self, effect: Effect) -> object:
        """Register a caller before authorization; no grant is issued here."""
        with self._lock:
            if not self._valid_effect(effect):
                raise ValueError("invalid effect invocation identity")
            if self._recovery_owner is not None:
                raise RuntimeError("effect recovery is closed to new invocations")
            if len(self._invocations) >= self.limits.max_operation_receipts + 2:
                raise RuntimeError("effect invocation capacity exceeded")
            self._enable_managed_dispatch_locked()
            token = object()
            self._invocations[token] = effect
            return token

    def claim_effect_dispatch(self, effect: Effect, *, invocation: object) -> bool:
        """Consume the exact committed invocation at the native backend boundary.

        This does not issue a new lifecycle grant or prove physical start.
        Refuse stale/unstarted invocations, including a timed-out operation.
        Existing offline backends retain their original dispatch contract.
        """
        with self._lock:
            op = self.operation
            if (not self._physical_evidence_required or type(effect) is not Effect
                    or not self._invocation_allowed_locked(effect, invocation, committed=True)
                    or invocation in self._invocation_dispatches or op is None
                    or self._physical_unknown_locked()
                    or self._validate_effect(op, effect, kind=effect.kind, resource=effect.resource)
                    or op.effect_phases.get(effect.resource or effect.kind) is not EffectPhase.DISPATCH_COMMITTED):
                return False
            self._invocation_dispatches.add(invocation)
            return True

    def end_effect_invocation(self, token: object) -> None:
        """Release caller accounting, not resource ownership or physical proof."""
        with self._lock:
            effect = self._invocations.pop(token)
            self._invocation_dispatches.discard(token)
            if token in self._invocation_grants:
                self._invocation_grants.remove(token)
                # If reporting failed or an interruption escaped the executor,
                # never silently forget a commitment without a retained receipt.
                key = self._effect_key(effect)
                op = self.operation
                active_receipt = op is not None and any(r.effect == effect for r in op.receipts.values())
                if key not in self._effect_receipts and not active_receipt:
                    self._set_unknown_locked(effect)
            self._project_admission_locked()
            self._check()

    def begin_effect_recovery(self) -> object:
        """Close new invocations and admission, even while callers remain active."""
        with self._lock:
            if self._recovery_owner is not None:
                raise RuntimeError("effect recovery already has an owner")
            self._enable_managed_dispatch_locked()
            self._recovery_owner = object()
            self._recovery_seal = None
            self._project_admission_locked()
            self._check()
            return self._recovery_owner

    def seal_effect_recovery(self, owner: object) -> object:
        """Seal a drained caller boundary before collecting external evidence.

        This never waits and never asserts that processes or resources are
        quiescent. Late evidence invalidates the seal; the owner may seal again.
        """
        with self._lock:
            if owner is None or owner is not self._recovery_owner:
                raise RuntimeError("effect recovery owner mismatch")
            if self._invocations:
                raise RuntimeError("effect invocations remain active")
            if self._native_invocation is not None:
                raise RuntimeError("native inference invocations remain active")
            if self._recovery_seal is None:
                self._recovery_seal = object()
            return self._recovery_seal

    def begin_native_recovery(self) -> object:
        """Reserve recovery of retained uncertain native scopes, not a live drain."""
        with self._lock:
            if (not self._physical_evidence_required or not self._physical_unknown_locked()
                    or self._invocations or self._native_invocation is not None):
                raise RuntimeError("native recovery requires uncertainty and drained callers")
            return self.begin_effect_recovery()

    def native_recovery_checkpoint(self, owner: object, seal: object) -> NativeRecoveryCheckpoint:
        """Read exact identities under the existing recovery seal without renewing it."""
        with self._lock:
            if (not self._physical_evidence_required or not self._physical_unknown_locked()
                    or owner is None or owner is not self._recovery_owner
                    or seal is None or seal is not self._recovery_seal
                    or self._invocations or self._native_invocation is not None):
                raise RuntimeError("native recovery checkpoint is no longer current")
            return NativeRecoveryCheckpoint(
                self.incarnation, seal, self.engine_generation,
                tuple(sorted(self._physical_scopes.items())),
                tuple(sorted((t.ticket_id, t.execution_id, t.generation)
                             for t in self._active_tickets.values()
                             if t.state is TicketState.ADMITTED)),
            )

    def _invocation_allowed_locked(self, effect: Effect, token: object | None, *, committed=False) -> bool:
        if not self._managed_dispatch:
            return token is None and self._recovery_owner is None
        if token is None or self._invocations.get(token) != effect:
            return False
        if committed:
            return token in self._invocation_grants
        return token not in self._invocation_grants and self._recovery_owner is None

    def _record_invocation_grant_locked(self, token: object | None) -> None:
        if self._managed_dispatch:
            self._invocation_grants.add(token)
        else:
            self._unmanaged_grant_issued = True

    def _invalidate_recovery_seal_locked(self) -> None:
        self._recovery_seal = None

    def _new_operation(self, kind: str, phase: OperationPhase, *, explicit: bool = False) -> Operation:
        op_id = f"{self.incarnation}:op:{self._next_operation}"
        self._next_operation += 1
        op = Operation(op_id, kind, self.engine_generation, phase, explicit=explicit)
        self.operation = op
        return op

    def _valid_effect(self, effect: Effect) -> bool:
        return (
            isinstance(effect, Effect)
            and self._valid_id(effect.kind)
            and self._valid_id(effect.operation_id)
            and type(effect.generation) is int and effect.generation >= 0
            and isinstance(effect.ticket_ids, tuple)
            and len(effect.ticket_ids) <= self.limits.max_tickets
            and all(self._valid_id(ticket_id) for ticket_id in effect.ticket_ids)
            and (effect.resource is None or self._valid_id(effect.resource))
        )

    @staticmethod
    def _effect_key(effect: Effect) -> tuple:
        return effect.operation_id, effect.generation, effect.kind, effect.resource, effect.ticket_ids

    def _has_unresolved_locked(self) -> bool:
        return bool(self._unresolved_effects) or self._unresolved_overflow

    @staticmethod
    def _valid_id(value: object) -> bool:
        return isinstance(value, str) and 0 < len(value) <= 256

    @staticmethod
    def _stable_pair(residency: Residency, resource: ResourceState) -> bool:
        return ((residency is Residency.UNLOADED and resource is ResourceState.NOT_OWNED)
                or (residency is Residency.LOADED and resource is ResourceState.OWNED)
                or (residency is Residency.UNKNOWN and resource is ResourceState.UNKNOWN))

    def _physical_unknown_locked(self) -> bool:
        return (self._has_unresolved_locked() or self.residency is Residency.UNKNOWN
                or self.resource is ResourceState.UNKNOWN
                or self.recovery in (RecoveryState.FENCED, RecoveryState.UNKNOWN))

    def _mark_unknown_locked(self) -> None:
        self.residency = Residency.UNKNOWN
        self.resource = ResourceState.UNKNOWN
        self.recovery = RecoveryState.FENCED
        self.admission = Admission.CLOSED

    def _permission_open_locked(self) -> bool:
        return (self._recovery_owner is None and not self.manual_hold and self.service is ServiceAvailability.READY
                and self.recovery is RecoveryState.RECONCILED and not self._physical_unknown_locked()
                and self.fence.thermal_ok and self.fence.preflight_ok)

    def _project_admission_locked(self) -> None:
        if self._physical_unknown_locked():
            self._mark_unknown_locked()
        safe = (self._permission_open_locked() and self.operation is None
                and self._stable_pair(self.residency, self.resource))
        self.admission = Admission.OPEN if safe else Admission.CLOSED

    def pending_cancellations(self) -> tuple[tuple[str, str], ...]:
        """Repeat exact attempt identities until physical completion is confirmed."""
        with self._lock:
            return tuple((t.ticket_id, t.execution_id) for t in self._active_tickets.values()
                         if t.state is TicketState.ADMITTED and t.cancel_requested)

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
                operation_id=None, op=None, follow_up_operation_id=None, cancel_ticket_ids=(),
                execution_id=None) -> Result:
        if op is not None:
            operation_id = op.operation_id
        self._project_admission_locked()
        self._check()
        ticket_generation = None
        if ticket_id is not None and code in (ResultCode.OK, ResultCode.PENDING):
            ticket = self._active_tickets.get(ticket_id) or self._ticket_receipts.get(ticket_id)
            if ticket is not None and (execution_id is None or execution_id == ticket.execution_id):
                execution_id = ticket.execution_id
                ticket_generation = ticket.generation
        return Result(code, message, tuple(effects), ticket_id, operation_id,
                      follow_up_operation_id, tuple(cancel_ticket_ids), execution_id,
                      self.pending_cancellations(), ticket_generation)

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
            return self._operation_receipts.get(operation_id) if self._valid_id(operation_id) else None

    def _dispatch_allowed(self) -> bool:
        return (self._permission_open_locked() and self.residency is Residency.LOADED
                and self.resource is ResourceState.OWNED and self.admission is Admission.OPEN
                and self.operation is None)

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
        if self._recovery_owner is not None:
            return self._result(ResultCode.REFUSED, "effect recovery is closed", cancel_ticket_ids=cancel_ids)
        if self.manual_hold:
            return self._result(ResultCode.REFUSED, "manual hold is active", cancel_ticket_ids=cancel_ids)
        if self.recovery is not RecoveryState.RECONCILED or self._physical_unknown_locked():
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
        op.requested = tuple(t.execution_id for t in demand)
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
            if not self._valid_id(ticket_id):
                return self._result(ResultCode.REFUSED, "ticket_id must contain 1 to 256 characters", cancel_ticket_ids=cancel_ids)
            if ticket_id in self._active_tickets or ticket_id in self._ticket_receipts:
                return self._result(ResultCode.CONFLICT, "ticket identity is active or retained", ticket_id=ticket_id,
                                    cancel_ticket_ids=cancel_ids)
            if type(size_bytes) is not int or size_bytes <= 0:
                return self._result(ResultCode.REFUSED, "size_bytes must be a positive integer", ticket_id=ticket_id,
                                    cancel_ticket_ids=cancel_ids)
            try:
                finite_deadline = type(deadline) in (float, int) and math.isfinite(deadline)
            except OverflowError:
                finite_deadline = False
            if not finite_deadline:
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
            ticket = Ticket(ticket_id, size_bytes, float(deadline), self._sequence,
                            f"{self.incarnation}:ticket:{self._sequence}")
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

    def admit_attempt(self, ticket_id: str, *, execution_id: str) -> Result:
        """Grant only this caller's queued attempt, once and in FIFO order.

        A transport waiter cannot claim another ticket by polling faster.
        PENDING preserves the exact queued attempt, never an admitted handle.
        Expiry and admission share the coordinator's clock and state lock.
        """
        with self._lock:
            cancel_ids = self._expire_locked()
            self._cancel_unissued_demand_load_locked()
            if not self._valid_id(ticket_id) or not self._valid_id(execution_id):
                return self._result(ResultCode.REFUSED, "invalid ticket execution identity", cancel_ticket_ids=cancel_ids)
            ticket = self._active_tickets.get(ticket_id)
            if ticket is None:
                receipt = self._ticket_receipts.get(ticket_id)
                if receipt is not None and receipt.execution_id != execution_id:
                    return self._result(ResultCode.STALE, "execution identity mismatch", cancel_ticket_ids=cancel_ids)
                if receipt is not None and receipt.state is TicketState.EXPIRED:
                    return self._result(ResultCode.EXPIRED, "queue deadline expired", cancel_ticket_ids=cancel_ids)
                return self._result(ResultCode.NOT_FOUND, "ticket is not active", cancel_ticket_ids=cancel_ids)
            if ticket.execution_id != execution_id:
                return self._result(ResultCode.STALE, "execution identity mismatch", cancel_ticket_ids=cancel_ids)
            if ticket.state is not TicketState.QUEUED:
                return self._result(ResultCode.CONFLICT, "attempt already admitted or terminal", cancel_ticket_ids=cancel_ids)
            if self.service is not ServiceAvailability.READY:
                return self._result(ResultCode.REFUSED, "service is not ready", cancel_ticket_ids=cancel_ids)
            queued = self._valid_queued()
            if (not self._dispatch_allowed() or self.in_flight >= self.limits.max_in_flight
                    or not queued or queued[0] is not ticket):
                return self._result(ResultCode.PENDING, "ticket awaits FIFO admission", ticket_id=ticket_id,
                                    execution_id=execution_id, cancel_ticket_ids=cancel_ids)
            ticket.state = TicketState.ADMITTED
            ticket.generation = self.engine_generation
            return self._result(ResultCode.OK, "ticket admitted", ticket_id=ticket_id,
                                execution_id=execution_id, cancel_ticket_ids=cancel_ids)

    def claim_inference(self, ticket_id: str, *, execution_id: str, generation: int) -> Result:
        """Consume the exact admitted attempt's one invocation permission.

        This is a local linearization point, not native dispatch or evidence
        of physical start. A hold/fence/expiry before the claim prevents it;
        an issued claim is never revoked or replayed. The caller must report
        an exact terminal outcome or preserve uncertainty.
        """
        with self._lock:
            cancel_ids = self._expire_locked()
            self._cancel_unissued_demand_load_locked()
            if (not self._physical_evidence_required or not self._valid_id(ticket_id)
                    or not self._valid_id(execution_id) or type(generation) is not int):
                return self._result(ResultCode.REFUSED, "strict exact invocation required",
                                    cancel_ticket_ids=cancel_ids)
            ticket = self._active_tickets.get(ticket_id)
            if ticket is None:
                return self._result(ResultCode.NOT_FOUND, "ticket is not active", cancel_ticket_ids=cancel_ids)
            if (ticket.execution_id != execution_id or ticket.generation != generation
                    or generation != self.engine_generation):
                return self._result(ResultCode.STALE, "invocation identity mismatch", cancel_ticket_ids=cancel_ids)
            if ticket.state is not TicketState.ADMITTED or ticket.invocation_claimed:
                return self._result(ResultCode.CONFLICT, "invocation not available", cancel_ticket_ids=cancel_ids)
            if ticket.cancel_requested or not self._dispatch_allowed():
                return self._result(ResultCode.REFUSED, "invocation fenced or expired", cancel_ticket_ids=cancel_ids)
            ticket.invocation_claimed = True
            return replace(self._result(ResultCode.OK, "exact invocation claimed", ticket_id=ticket_id,
                                        execution_id=execution_id, cancel_ticket_ids=cancel_ids),
                           invocation_deadline=ticket.deadline)

    def begin_native_inference(self, ticket_id: str, *, execution_id: str, generation: int):
        """Claim and register one native caller atomically, before any pipe I/O.

        The token is caller accounting, not start or terminal evidence. A
        blocked writer must keep it until local invocation quiescence.
        """
        with self._lock:
            if self.limits.max_in_flight != 1 or self._native_invocation is not None:
                return self._result(ResultCode.CONFLICT, "native caller is already owned"), None
            result = self.claim_inference(ticket_id, execution_id=execution_id, generation=generation)
            if result.code is not ResultCode.OK:
                return result, None
            token = object()
            self._native_invocation = (token, ticket_id, execution_id, generation)
            self._check()
            return result, token

    def end_native_inference(self, token: object) -> None:
        """Trusted caller releases local accounting after its workers quiesce.

        Does not release admitted capacity or establish physical completion.
        If an admitted ticket still exists, retain it and fence recovery.
        """
        with self._lock:
            record = self._native_invocation
            if record is None or token is not record[0]:
                raise RuntimeError("native invocation token mismatch")
            self._native_invocation = None
            _, ticket_id, execution_id, generation = record
            ticket = self._active_tickets.get(ticket_id)
            if (ticket is not None and ticket.execution_id == execution_id
                    and ticket.generation == generation and ticket.state is TicketState.ADMITTED):
                ticket.cancel_requested = True
                self._mark_unknown_locked()
            self._project_admission_locked()
            self._check()

    def complete_ticket(self, ticket_id: str, *, execution_id: str, generation: int,
                        physical_finished: bool, success: bool, uncertain: bool = False,
                        cancelled: bool = False) -> Result:
        with self._lock:
            self._invalidate_recovery_seal_locked()
            if not self._valid_id(ticket_id) or not self._valid_id(execution_id):
                return self._result(ResultCode.REFUSED, "invalid ticket execution identity")
            ticket = self._active_tickets.get(ticket_id)
            if ticket is None:
                return self._result(ResultCode.NOT_FOUND, "ticket is not active", ticket_id=ticket_id)
            if ticket.execution_id != execution_id:
                return self._result(ResultCode.STALE, "execution identity mismatch", ticket_id=ticket_id)
            if ticket.state is not TicketState.ADMITTED:
                return self._result(ResultCode.CONFLICT, "ticket is not admitted", ticket_id=ticket_id)
            if (type(generation) is not int or ticket.generation != generation
                    or generation != self.engine_generation):
                ticket.cancel_requested = True
                self._mark_unknown_locked()
                return self._result(ResultCode.STALE, "generation mismatch; physical work remains outstanding",
                                    ticket_id=ticket_id)
            if (any(type(value) is not bool for value in (physical_finished, success, uncertain, cancelled))
                    or not physical_finished or (success and (uncertain or cancelled)) or (uncertain and cancelled)):
                ticket.cancel_requested = True
                self._mark_unknown_locked()
                return self._result(ResultCode.UNCERTAIN, "physical completion or terminal outcome is unverified",
                                    ticket_id=ticket_id, execution_id=execution_id)
            ticket.state = TicketState.UNCERTAIN if uncertain else (
                TicketState.CANCELLED if cancelled else (TicketState.COMPLETED if success else TicketState.FAILED)
            )
            self._remember_ticket(ticket)
            return self._result(ResultCode.OK, "ticket physically terminal", ticket_id=ticket_id)

    def cancel(self, ticket_id: str, *, execution_id: str, queued_only: bool = False) -> Result:
        with self._lock:
            if type(queued_only) is not bool:
                return self._result(ResultCode.REFUSED, "invalid cancellation scope")
            if not self._valid_id(ticket_id) or not self._valid_id(execution_id):
                return self._result(ResultCode.REFUSED, "invalid ticket execution identity")
            ticket = self._active_tickets.get(ticket_id)
            if ticket is None:
                return self._result(ResultCode.NOT_FOUND, "ticket is not active", ticket_id=ticket_id)
            if ticket.execution_id != execution_id:
                return self._result(ResultCode.STALE, "execution identity mismatch", ticket_id=ticket_id)
            if ticket.state is TicketState.ADMITTED:
                if queued_only:
                    return self._result(ResultCode.CONFLICT, "queued-only cancellation cannot cancel admitted work")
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
        if self._physical_unknown_locked():
            self._mark_unknown_locked()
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

    def authorize_spawn(self, effect: Effect, *, invocation: object | None = None) -> Result:
        """Win the one-shot RESERVED -> AUTHORIZED transition for the exact spawn effect."""
        with self._lock:
            if not self._invocation_allowed_locked(effect, invocation):
                return self._result(ResultCode.REFUSED, "effect invocation is not eligible for authorization")
            op = self.operation
            if op is None or op.kind != "load":
                return self._result(ResultCode.STALE, "no matching load operation")
            mismatch = self._validate_effect(op, effect, kind="spawn", resource=None)
            if mismatch:
                # A request for authority is not evidence that physical work occurred.
                if op.effects.get("spawn") == effect and op.generation != self.engine_generation:
                    return self._stale_effect_locked(effect, mismatch, op=op)
                return self._result(ResultCode.STALE, mismatch, op=op)
            if op.phase is not OperationPhase.RESERVED or op.effect_phases.get("spawn") is not EffectPhase.RESERVED:
                return self._result(ResultCode.CONFLICT, "spawn authorization is one-shot", op=op)
            cancel_ids = self._expire_locked()
            if not self._permission_open_locked():
                result = self._cancel_reserved_load_locked(op, "load fence changed before authorization")
                refused = self._result(ResultCode.UNCERTAIN if result.code is ResultCode.UNCERTAIN else ResultCode.REFUSED,
                                       result.message, operation_id=op.operation_id,
                                       cancel_ticket_ids=cancel_ids)
                self._remember_operation(op, refused)
                return refused
            if not op.explicit and not self._valid_queued():
                result = self._cancel_reserved_load_locked(op, "no valid demand remains before authorization")
                return self._result(result.code, result.message, operation_id=op.operation_id,
                                    cancel_ticket_ids=cancel_ids)
            op.phase = OperationPhase.AUTHORIZED
            op.effect_phases["spawn"] = EffectPhase.AUTHORIZED
            self._record_invocation_grant_locked(invocation)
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

    def spawn_started(self, effect: Effect, *, invocation: object | None = None) -> Result:
        """Record the one-shot logical dispatch commitment, not physical-start proof."""
        with self._lock:
            if not self._invocation_allowed_locked(effect, invocation, committed=True):
                return self._result(ResultCode.REFUSED, "dispatch requires the original invocation grant")
            op = self.operation
            if op is None or op.kind != "load":
                return self._stale_effect_locked(effect, "no matching load operation")
            mismatch = self._validate_effect(op, effect, kind="spawn", resource=None)
            if mismatch:
                return self._stale_effect_locked(effect, mismatch, op=op)
            if op.phase is OperationPhase.RESERVED or op.effect_phases.get("spawn") is EffectPhase.RESERVED:
                return self._physical_conflict_locked(effect, "physical spawn reported before authorization", op=op)
            if op.phase is not OperationPhase.AUTHORIZED or op.effect_phases.get("spawn") is not EffectPhase.AUTHORIZED:
                return self._result(ResultCode.CONFLICT, "spawn is not authorized or already started", op=op)
            op.phase = OperationPhase.DISPATCH_COMMITTED
            op.effect_phases["spawn"] = EffectPhase.DISPATCH_COMMITTED
            return self._result(ResultCode.PENDING, "spawn dispatch committed; physical start is unverified", op=op)

    def _completion_evidence_valid_locked(self, effect: Effect, *, invocation: object | None,
                                          evidence: EffectEvidence | None, success: bool,
                                          resource_flag: bool) -> bool:
        if evidence is None:
            return not self._physical_evidence_required
        if not self._invocation_allowed_locked(effect, invocation, committed=True):
            return False
        if type(success) is not bool or type(resource_flag) is not bool:
            return False
        if classify_effect(effect, evidence) != (success, resource_flag):
            return False
        if self._physical_evidence_required and effect.kind == "teardown":
            observation = evidence.observations[0]
            prior_process = self._physical_processes.get(effect.resource)
            if prior_process is ProcessObservation.READY or prior_process is ProcessObservation.TERMINATED:
                process_consistent = observation.processes is ProcessObservation.TERMINATED
            elif prior_process is ProcessObservation.NEVER_CREATED:
                process_consistent = observation.processes is ProcessObservation.NEVER_CREATED
            else:
                process_consistent = False
            return (self._physical_scopes.get(effect.resource) == observation.scope_identity
                    and process_consistent)
        return True

    def spawn_complete(self, effect: Effect, *, success: bool, resource_acquired: bool,
                       invocation: object | None = None, evidence: EffectEvidence | None = None) -> Result:
        """False acquisition on failure means verified non-ownership, not missing evidence."""
        with self._lock:
            self._invalidate_recovery_seal_locked()
            if not self._completion_evidence_valid_locked(effect, invocation=invocation, evidence=evidence,
                                                          success=success, resource_flag=resource_acquired):
                return self._physical_conflict_locked(effect, "spawn lacks matching physical evidence")
            if type(success) is not bool or type(resource_acquired) is not bool:
                return self._physical_conflict_locked(effect, "malformed spawn completion outcome")
            op = self.operation
            if op is None or op.kind != "load" or self._validate_effect(op, effect, kind="spawn", resource=None):
                return self._complete_effect_without_operation(effect, success=success,
                                                               resource_released=resource_acquired)
            if op.phase is not OperationPhase.DISPATCH_COMMITTED:
                return self._physical_conflict_locked(effect, "spawn completion lacks dispatch-commit acknowledgement", op=op)
            receipt = EffectReceipt(effect, success, resource_acquired)
            if not self._accept_effect_receipt_locked(receipt):
                return self._result(ResultCode.CONFLICT, "duplicate or conflicting spawn receipt", op=op)
            # A matching receipt does not clear unrelated or earlier disputed evidence.
            if success != resource_acquired:
                self._set_unknown_locked(effect)
            if self._physical_unknown_locked():
                return self._finish_operation_locked(op, ResultCode.UNCERTAIN, "spawn ownership remains uncertain")
            if not success:
                self.residency = Residency.UNLOADED
                self.resource = ResourceState.NOT_OWNED
                self.recovery = RecoveryState.RECOVERING
                return self._finish_operation_locked(op, ResultCode.FAILED,
                                                     "spawn failed; explicit reconciliation required; tickets were not replayed")
            self.residency = Residency.LOADED
            self.resource = ResourceState.OWNED
            if self._physical_evidence_required:
                self._physical_scopes = {observation.resource: observation.scope_identity
                                         for observation in evidence.observations}
                self._physical_processes = {observation.resource: observation.processes
                                            for observation in evidence.observations}
            return self._finish_operation_locked(op, ResultCode.OK, "model loaded; admission follows current fences")

    def report_effect_uncertain(self, effect: Effect) -> Result:
        """Fence unverified physical work, even after the operation has timed out.

        This is not a completion receipt or proof that an outstanding grant has
        been consumed. Verified reconciliation must establish quiescence.
        """
        with self._lock:
            return self._physical_conflict_locked(effect, "effect execution or outcome is unverified")

    def _stale_effect_locked(self, effect: Effect, reason: str, *, op: Operation | None = None) -> Result:
        self._set_unknown_locked(effect)
        return self._result(ResultCode.STALE, reason, operation_id=op.operation_id if op else getattr(effect, "operation_id", None))

    def _physical_conflict_locked(self, effect: Effect, reason: str, *, op: Operation | None = None) -> Result:
        self._set_unknown_locked(effect)
        return self._result(ResultCode.UNCERTAIN, reason, operation_id=op.operation_id if op else getattr(effect, "operation_id", None))

    def _accept_effect_receipt_locked(self, receipt: EffectReceipt) -> bool:
        key = self._effect_key(receipt.effect)
        previous = self._effect_receipts.get(key)
        if previous is not None:
            if previous != receipt:
                self._set_unknown_locked(receipt.effect)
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
                self._set_unknown_locked(effect)
                return self._result(ResultCode.UNCERTAIN, "conflicting duplicate receipt fenced resources",
                                    operation_id=effect.operation_id)
            return self._result(ResultCode.CONFLICT, "duplicate completion receipt", operation_id=effect.operation_id)
        self._effect_receipts[key] = receipt
        self._effect_receipts.move_to_end(key)
        while len(self._effect_receipts) > self.limits.max_operation_receipts:
            self._effect_receipts.popitem(last=False)
        self._set_unknown_locked(effect)
        return self._result(ResultCode.STALE, "stale completion retained as unresolved evidence",
                            operation_id=effect.operation_id)

    def _set_unknown_locked(self, effect: Effect) -> None:
        self._invalidate_recovery_seal_locked()
        self._retain_unresolved_locked(effect)
        self._mark_unknown_locked()

    def _finish_operation_locked(self, op: Operation, code: ResultCode, message: str, *,
                                 effects=(), follow_up_operation_id=None) -> Result:
        self.operation = None
        if self._physical_unknown_locked():
            self._mark_unknown_locked()
            code = ResultCode.UNCERTAIN
            message = "physical state remains uncertain; verified reconciliation required"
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
            return self._result(ResultCode.OK, "manual hold active")

    def unlock(self) -> Result:
        with self._lock:
            if self._physical_evidence_required and (self._recovery_owner is not None
                    or self.recovery is not RecoveryState.RECONCILED or self._physical_unknown_locked()):
                return self._result(ResultCode.REFUSED, "verified recovery must precede Unlock")
            if self.operation is not None and self.operation.kind == "lock_drain_unload":
                return self._result(ResultCode.CONFLICT, "combined operation is active", op=self.operation)
            self.manual_hold = False
            return self._progress_demand_locked("manual hold cleared")

    def unload(self) -> Result:
        with self._lock:
            if self._recovery_owner is not None:
                return self._result(ResultCode.REFUSED, "effect recovery is closed")
            if self.operation is not None:
                return self._result(ResultCode.CONFLICT, "another lifecycle operation is active", op=self.operation)
            if self._physical_unknown_locked():
                return self._result(ResultCode.UNCERTAIN, "resource ownership is unresolved")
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

    def authorize_teardown(self, effect: Effect, *, invocation: object | None = None) -> Result:
        with self._lock:
            if not self._invocation_allowed_locked(effect, invocation):
                return self._result(ResultCode.REFUSED, "effect invocation is not eligible for authorization")
            op = self.operation
            if op is None or op.kind not in ("unload", "lock_drain_unload"):
                return self._result(ResultCode.STALE, "no matching teardown operation")
            mismatch = self._validate_effect(op, effect, kind="teardown", resource=getattr(effect, "resource", None))
            if mismatch:
                if effect in op.effects.values() and op.generation != self.engine_generation:
                    return self._stale_effect_locked(effect, mismatch, op=op)
                return self._result(ResultCode.STALE, mismatch, op=op)
            name = effect.resource
            if op.effect_phases.get(name) is not EffectPhase.RESERVED:
                return self._result(ResultCode.CONFLICT, "teardown authorization is one-shot", op=op)
            if self._physical_unknown_locked():
                return self._result(ResultCode.UNCERTAIN, "teardown authorization requires reconciled ownership", op=op)
            op.effect_phases[name] = EffectPhase.AUTHORIZED
            self._record_invocation_grant_locked(invocation)
            return self._result(ResultCode.PENDING, "teardown effect authorized once", op=op)

    def teardown_started(self, effect: Effect, *, invocation: object | None = None) -> Result:
        """Record logical teardown dispatch commitment, not physical-release proof."""
        with self._lock:
            if not self._invocation_allowed_locked(effect, invocation, committed=True):
                return self._result(ResultCode.REFUSED, "dispatch requires the original invocation grant")
            op = self.operation
            if op is None or op.kind not in ("unload", "lock_drain_unload"):
                return self._stale_effect_locked(effect, "no matching teardown operation")
            mismatch = self._validate_effect(op, effect, kind="teardown", resource=getattr(effect, "resource", None))
            if mismatch:
                return self._stale_effect_locked(effect, mismatch, op=op)
            name = effect.resource
            if op.effect_phases.get(name) is EffectPhase.RESERVED:
                return self._physical_conflict_locked(effect, "physical teardown reported before authorization", op=op)
            if op.effect_phases.get(name) is not EffectPhase.AUTHORIZED:
                return self._result(ResultCode.CONFLICT, "teardown is not authorized or already started", op=op)
            op.effect_phases[name] = EffectPhase.DISPATCH_COMMITTED
            return self._result(ResultCode.PENDING, "teardown dispatch committed; physical release is unverified", op=op)

    def lock_drain_unload(self) -> Result:
        with self._lock:
            if self._recovery_owner is not None:
                return self._result(ResultCode.REFUSED, "effect recovery is closed; use explicit Lock to retain hold")
            if self.operation is not None:
                return self._result(ResultCode.CONFLICT, "another lifecycle operation is active", op=self.operation)
            self.manual_hold = True
            self.admission = Admission.CLOSED
            if self._physical_unknown_locked():
                self._mark_unknown_locked()
                return self._result(ResultCode.REFUSED, "unknown resource state; hold retained")
            op = self._new_operation("lock_drain_unload", OperationPhase.DRAINING)
            if self.in_flight:
                return self._result(ResultCode.PENDING, "draining admitted tickets", op=op)
            return self._begin_combined_teardown_locked(op)

    def _begin_combined_teardown_locked(self, op: Operation) -> Result:
        if self._physical_unknown_locked():
            return self._finish_operation_locked(op, ResultCode.UNCERTAIN, "resource ownership unresolved; hold retained")
        if self.residency is Residency.UNLOADED and self.resource is ResourceState.NOT_OWNED:
            return self._finish_operation_locked(op, ResultCode.OK, "hold active; already unloaded")
        if self.residency is not Residency.LOADED or self.resource is not ResourceState.OWNED:
            self._mark_unknown_locked()
            return self._finish_operation_locked(op, ResultCode.UNCERTAIN, "teardown state unknown; hold retained")
        self.residency = Residency.UNLOADING
        self.resource = ResourceState.RELEASING
        op.phase = OperationPhase.TEARDOWN
        self._reserve_teardown_effects(op)
        return self._result(ResultCode.PENDING, "teardown effects reserved", effects=tuple(op.effects.values()), op=op)

    def drain_progress(self, operation_id: str | None = None) -> Result:
        with self._lock:
            op = self.operation
            if self._recovery_owner is not None:
                return self._result(ResultCode.REFUSED, "effect recovery is closed", operation_id=operation_id)
            if self._physical_evidence_required or operation_id is not None:
                if not self._valid_id(operation_id) or op is None or op.operation_id != operation_id:
                    return self._result(ResultCode.STALE, "drain operation is no longer current", operation_id=operation_id)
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

    def teardown_complete(self, effect: Effect, *, success: bool, resource_released: bool,
                          invocation: object | None = None, evidence: EffectEvidence | None = None) -> Result:
        with self._lock:
            self._invalidate_recovery_seal_locked()
            if not self._completion_evidence_valid_locked(effect, invocation=invocation, evidence=evidence,
                                                          success=success, resource_flag=resource_released):
                return self._physical_conflict_locked(effect, "teardown lacks matching physical evidence")
            if type(success) is not bool or type(resource_released) is not bool:
                return self._physical_conflict_locked(effect, "malformed teardown completion outcome")
            op = self.operation
            if op is None or op.kind not in ("unload", "lock_drain_unload"):
                return self._complete_effect_without_operation(effect, success=success,
                                                               resource_released=resource_released)
            mismatch = self._validate_effect(op, effect, kind="teardown", resource=getattr(effect, "resource", None))
            if mismatch:
                return self._complete_effect_without_operation(effect, success=success,
                                                               resource_released=resource_released)
            name = effect.resource
            receipt = EffectReceipt(effect, success, resource_released)
            previous = op.receipts.get(name)
            if previous is not None:
                if previous != receipt:
                    return self._physical_conflict_locked(effect, "contradictory active teardown receipt", op=op)
                return self._result(ResultCode.CONFLICT, "duplicate teardown receipt", op=op)
            if op.effect_phases.get(name) is not EffectPhase.DISPATCH_COMMITTED:
                return self._physical_conflict_locked(effect, "teardown completion lacks dispatch-commit acknowledgement", op=op)
            if not self._accept_effect_receipt_locked(receipt):
                return self._result(ResultCode.CONFLICT, "duplicate or conflicting teardown receipt", op=op)
            op.effect_phases[name] = EffectPhase.COMPLETED
            op.receipts[name] = receipt
            if not success or not resource_released:
                op.failures.append(name)
                self._set_unknown_locked(effect)
            if len(op.receipts) < 2:
                return self._result(ResultCode.PENDING, "teardown is incomplete", op=op)
            if op.failures or self._physical_unknown_locked():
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
            self._physical_scopes.clear()
            self._physical_processes.clear()
            self.manual_hold = self.manual_hold or original_kind == "lock_drain_unload"
            base = self._finish_operation_locked(op, ResultCode.OK,
                                                 "locked, drained, and unloaded" if self.manual_hold else "unloaded")
            if original_kind == "unload" and self.admission is Admission.OPEN and self._valid_queued():
                load_result = self._issue_load_locked(explicit=False)
                follow = self.operation.operation_id if self.operation is not None else None
                final = self._result(ResultCode.OK, base.message, effects=load_result.effects,
                                     operation_id=original_id, follow_up_operation_id=follow,
                                      cancel_ticket_ids=load_result.cancel_ticket_ids)
                self._remember_operation(op, final)
                return final
            return base

    def operation_timeout(self, operation_id: str) -> Result:
        with self._lock:
            self._invalidate_recovery_seal_locked()
            op = self.operation
            if op is None or op.operation_id != operation_id:
                return self._result(ResultCode.STALE, "operation is no longer active", operation_id=operation_id)
            if op.phase is OperationPhase.DRAINING:
                return self.drain_timeout(operation_id)
            if op.kind == "load":
                if op.phase is OperationPhase.RESERVED:
                    if self._physical_unknown_locked():
                        return self._finish_operation_locked(op, ResultCode.UNCERTAIN, "reserved load timed out behind uncertainty")
                    self.residency = Residency.UNLOADED
                    self.resource = ResourceState.NOT_OWNED
                    return self._finish_operation_locked(op, ResultCode.FAILED,
                                                         "load timed out before authorization; no spawn was issued")
                effect = op.effects["spawn"]
                self._set_unknown_locked(effect)
                return self._finish_operation_locked(op, ResultCode.UNCERTAIN,
                                                     "load timed out after authorization; physical state unknown")
            committed = any(phase in (EffectPhase.AUTHORIZED, EffectPhase.DISPATCH_COMMITTED, EffectPhase.COMPLETED)
                            for phase in op.effect_phases.values())
            if committed:
                for effect in op.effects.values():
                    self._retain_unresolved_locked(effect)
                self._mark_unknown_locked()
                return self._finish_operation_locked(op, ResultCode.UNCERTAIN,
                                                     "teardown timed out after authorization; physical state unknown")
            if self._physical_unknown_locked():
                return self._finish_operation_locked(op, ResultCode.UNCERTAIN, "reserved teardown timed out behind uncertainty")
            if op.kind in ("unload", "lock_drain_unload"):
                self.residency = Residency.LOADED
                self.resource = ResourceState.OWNED
            result = self._finish_operation_locked(op, ResultCode.FAILED,
                                                   "teardown cancelled before any effect authorization")
            return result

    def _progress_demand_locked(self, message: str) -> Result:
        cancel_ids = self._expire_locked()
        self._cancel_unissued_demand_load_locked()
        self._project_admission_locked()
        if (self.admission is Admission.OPEN and self.residency is Residency.UNLOADED
                and self._valid_queued()):
            load = self._issue_load_locked(explicit=False)
            return self._result(load.code, message + "; queued demand progressed", effects=load.effects,
                                operation_id=load.operation_id, follow_up_operation_id=load.operation_id,
                                cancel_ticket_ids=cancel_ids + load.cancel_ticket_ids)
        return self._result(ResultCode.OK, message, cancel_ticket_ids=cancel_ids)

    def set_fences(self, *, fence: Fence | None = None, recovery: RecoveryState | None = None) -> Result:
        with self._lock:
            if recovery is not None and recovery is not self.recovery:
                return self._result(ResultCode.REFUSED, "only explicit reconciliation may change recovery state")
            if fence is not None:
                if not isinstance(fence, Fence):
                    return self._result(ResultCode.REFUSED, "invalid fence evidence")
                self.fence = fence
            return self._progress_demand_locked("fences updated")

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
        terminal_tickets: tuple[TerminalTicketEvidence, ...] = (),
        recovery_token: object | None = None,
        recovery_evidence: RecoveryEvidence | None = None,
    ) -> Result:
        """Apply a verified snapshot without silently dropping unresolved work.

        The caller must fence stale executors and verify physical quiescence before
        asserting proof. Outstanding effects and admitted attempts require exact
        identities; terminal logical uncertainty alone is not physical completion.
        Evidence is validated before state is committed. A recovered hold may latch
        a new hold, but only Unlock clears an existing hold.
        """
        with self._lock:
            if self._managed_dispatch:
                if (self._invocations or self._native_invocation is not None
                        or self._recovery_owner is None or self._recovery_seal is None
                        or recovery_token is not self._recovery_seal or quiescence_proven is not True):
                    return self._result(ResultCode.REFUSED, "managed recovery requires a drained seal and external quiescence evidence")
            elif recovery_token is not None:
                return self._result(ResultCode.REFUSED, "unexpected managed recovery token")
            if self._physical_evidence_required:
                if (residency is not Residency.UNLOADED or resource is not ResourceState.NOT_OWNED
                        or recovery is not RecoveryState.RECONCILED or all_effects_resolved is not True
                        or resolved_effects != () or type(engine_generation) is not int
                        or engine_generation != self.engine_generation + 1
                        or not verified_unloaded_recovery(recovery_evidence, incarnation=self.incarnation,
                                                         seal=self._recovery_seal,
                                                         generation=self.engine_generation)):
                    return self._result(ResultCode.REFUSED, "recovery requires current full unloaded evidence and a new generation")
                if any(self._physical_scopes.get(observation.resource, observation.scope_identity)
                       != observation.scope_identity
                       or (observation.resource in self._physical_processes
                           and ((self._physical_processes[observation.resource] is ProcessObservation.NEVER_CREATED
                                 and observation.processes is not ProcessObservation.NEVER_CREATED)
                                or (self._physical_processes[observation.resource] is not ProcessObservation.NEVER_CREATED
                                    and observation.processes is not ProcessObservation.TERMINATED)))
                       for observation in recovery_evidence.observations):
                    return self._result(ResultCode.REFUSED, "recovery scope or process lifecycle evidence mismatch")
            elif recovery_evidence is not None:
                return self._result(ResultCode.REFUSED, "unexpected strict recovery evidence")
            if type(engine_generation) is not int or engine_generation < self.engine_generation:
                return self._result(ResultCode.REFUSED, "engine generation regression is forbidden")
            if (type(manual_hold) is not bool or type(quiescence_proven) is not bool
                    or type(all_effects_resolved) is not bool or not isinstance(recovery, RecoveryState)
                    or not self._stable_pair(residency, resource)
                    or not isinstance(resolved_effects, tuple) or not isinstance(terminal_tickets, tuple)
                    or len(resolved_effects) > self.limits.max_operation_receipts + 2
                    or len(terminal_tickets) > self.limits.max_in_flight):
                return self._result(ResultCode.REFUSED, "invalid reconciliation snapshot or evidence")
            if residency is Residency.UNKNOWN or recovery in (RecoveryState.FENCED, RecoveryState.UNKNOWN):
                return self._result(ResultCode.REFUSED, "reconciliation requires a known stable snapshot")
            needs_quiescence = (self._physical_unknown_locked() or self.in_flight > 0
                                or (self.residency is Residency.LOADED and
                                    (residency is not self.residency or engine_generation != self.engine_generation))
                                or (self.residency in (Residency.UNLOADED, Residency.LOADING)
                                    and residency is Residency.LOADED)
                                or (self.residency is Residency.UNLOADING and residency is Residency.UNLOADED))
            if (needs_quiescence or all_effects_resolved) and not quiescence_proven:
                return self._result(ResultCode.REFUSED, "unknown physical state requires verified quiescence")
            if any(not isinstance(receipt, EffectReceipt) or not self._valid_effect(receipt.effect)
                   or type(receipt.success) is not bool
                   or type(receipt.resource_released) is not bool
                   for receipt in resolved_effects):
                return self._result(ResultCode.REFUSED, "resolved effects require typed terminal receipts")
            resolved_map = {}
            for receipt in resolved_effects:
                key = self._effect_key(receipt.effect)
                if key in resolved_map and resolved_map[key] != receipt:
                    return self._result(ResultCode.REFUSED, "contradictory reconciliation receipts")
                prior = self._effect_receipts.get(key)
                if self.operation is not None:
                    prior = next((r for r in self.operation.receipts.values() if r.effect == receipt.effect), prior)
                if prior is not None and prior != receipt:
                    return self._result(ResultCode.REFUSED, "reconciliation contradicts retained receipt; use verified global quiescence")
                resolved_map[key] = receipt
            resolved_keys = set(resolved_map)
            if not all_effects_resolved and not set(self._unresolved_effects).issubset(resolved_keys):
                return self._result(ResultCode.REFUSED, "reconciliation does not identify every unresolved effect")
            if self._unresolved_overflow and not (quiescence_proven and all_effects_resolved):
                return self._result(ResultCode.REFUSED, "overflow uncertainty requires global quiescence proof")
            active_op = self.operation
            outstanding = set()
            if active_op is not None:
                if (any(phase is not EffectPhase.RESERVED for phase in active_op.effect_phases.values())
                        and not quiescence_proven):
                    return self._result(ResultCode.REFUSED, "committed effects require verified quiescence", op=active_op)
                outstanding = {
                    self._effect_key(effect)
                    for name, effect in active_op.effects.items()
                    if active_op.effect_phases.get(name) in (EffectPhase.AUTHORIZED, EffectPhase.DISPATCH_COMMITTED)
                    and name not in active_op.receipts
                }
                if outstanding and (not quiescence_proven or (not all_effects_resolved and not outstanding.issubset(resolved_keys))):
                    return self._result(ResultCode.REFUSED, "active physical effects remain unresolved", op=active_op)
                # Reserved effects are cancelled by reconciliation: they never crossed
                # the one-shot authorization boundary and therefore cannot be physical.
            if not resolved_keys.issubset(set(self._unresolved_effects) | outstanding):
                return self._result(ResultCode.REFUSED, "reconciliation receipt does not identify outstanding evidence")
            admitted = {key: t for key, t in self._active_tickets.items() if t.state is TicketState.ADMITTED}
            terminal_map = {}
            for evidence in terminal_tickets:
                if (not isinstance(evidence, TerminalTicketEvidence) or not self._valid_id(evidence.ticket_id)
                        or evidence.physical_finished is not True or type(evidence.generation) is not int
                        or evidence.state not in (TicketState.COMPLETED, TicketState.FAILED,
                                                  TicketState.CANCELLED, TicketState.UNCERTAIN)):
                    return self._result(ResultCode.REFUSED, "invalid terminal ticket evidence")
                ticket = admitted.get(evidence.ticket_id)
                if (ticket is None or ticket.execution_id != evidence.execution_id
                        or ticket.generation != evidence.generation or evidence.ticket_id in terminal_map):
                    return self._result(ResultCode.REFUSED, "ambiguous or stale terminal ticket identity")
                terminal_map[evidence.ticket_id] = evidence.state
            if set(admitted) != set(terminal_map):
                return self._result(ResultCode.REFUSED, "admitted tickets require exact terminal evidence")
            for ticket_id, ticket in admitted.items():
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
            # Recovery may restore a durable hold but only an explicit Unlock clears one.
            self.manual_hold = self.manual_hold or manual_hold
            self.residency = residency
            self.resource = resource
            self.recovery = recovery
            self.engine_generation = engine_generation
            self._physical_scopes.clear()
            self._physical_processes.clear()
            self._recovery_owner = None
            self._recovery_seal = None
            return self._progress_demand_locked("snapshot reconciled")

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
        assert len(self._invocations) <= self.limits.max_operation_receipts + 2
        assert self._invocation_grants.issubset(self._invocations)
        assert self._invocation_dispatches.issubset(self._invocation_grants)
        assert not (self._managed_dispatch and self._unmanaged_grant_issued)
        assert not self._physical_evidence_required or self._managed_dispatch
        assert set(self._physical_scopes).issubset({"engine", "vision"})
        if self._recovery_seal is not None:
            assert self._recovery_owner is not None and not self._invocations and self._native_invocation is None
        if self._recovery_owner is not None:
            assert self.admission is Admission.CLOSED
        if self.manual_hold:
            assert self.admission is not Admission.OPEN
        if self._physical_unknown_locked():
            assert self.residency is Residency.UNKNOWN and self.resource is ResourceState.UNKNOWN
            assert self.recovery is RecoveryState.FENCED and self.admission is Admission.CLOSED
        if self.admission is Admission.OPEN:
            assert self._permission_open_locked() and self.operation is None
            assert self._stable_pair(self.residency, self.resource)
        if in_flight:
            assert self.residency in (Residency.LOADED, Residency.UNKNOWN)
        assert len({t.execution_id for t in self._active_tickets.values()}) == len(self._active_tickets)
        if self.operation is not None and self.operation.kind == "lock_drain_unload":
            assert self.manual_hold and self.admission is Admission.CLOSED
        for ticket_id, ticket in self._active_tickets.items():
            assert ticket.ticket_id == ticket_id
            assert ticket.state in (TicketState.QUEUED, TicketState.ADMITTED)
            assert ticket.execution_id.startswith(self.incarnation + ":ticket:")
            assert not ticket.invocation_claimed or ticket.state is TicketState.ADMITTED
            assert type(ticket.size_bytes) is int and ticket.size_bytes > 0
            assert math.isfinite(ticket.deadline)
        if self.operation is not None:
            op = self.operation
            assert op.operation_id.startswith(self.incarnation + ":op:")
            assert set(op.effects) == set(op.effect_phases)
            assert set(op.receipts).issubset(op.effects)
            if op.kind == "load":
                assert not in_flight and set(op.effects) == {"spawn"}
            if op.phase is OperationPhase.TEARDOWN:
                assert not in_flight and set(op.effects) == {"engine", "vision"}
