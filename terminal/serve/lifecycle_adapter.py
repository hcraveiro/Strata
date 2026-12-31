"""Inactive, caller-side MLR admission boundary.

This adapter is not constructed by Service or Control. It has no executor,
transport, startup flag, or resource ownership. The coordinator remains the
single authority. A caller must preserve the exact attempt and effect identities
returned here; a reservation or logical outcome is not physical evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .lifecycle import LifecycleCoordinator, Result


@dataclass(frozen=True)
class TicketAttempt:
    ticket_id: str
    execution_id: str

    def __post_init__(self) -> None:
        for value in (self.ticket_id, self.execution_id):
            if not isinstance(value, str) or not 0 < len(value) <= 256:
                raise ValueError("invalid attempt identity")


@dataclass(frozen=True)
class AdmittedAttempt:
    attempt: TicketAttempt
    generation: int

    def __post_init__(self) -> None:
        if not isinstance(self.attempt, TicketAttempt):
            raise TypeError("an exact ticket attempt is required")
        if type(self.generation) is not int or self.generation < 0:
            raise ValueError("invalid admitted generation")


@dataclass(frozen=True)
class AdmissionDecision:
    result: Result
    attempt: TicketAttempt | None
    admitted: AdmittedAttempt | None

    @classmethod
    def from_result(cls, result: Result) -> AdmissionDecision:
        # Only request/admit_next results belong here. No separate state lookup:
        # eviction or a concurrent transition can invalidate a correlation ID.
        try:
            code = result.code.value
        except (AttributeError, TypeError) as error:
            raise ValueError("coordinator result has no valid status") from error
        if not isinstance(code, str):
            raise ValueError("coordinator result status must be text")
        if code not in ("ok", "pending"):
            return cls(result, None, None)
        try:
            attempt = TicketAttempt(result.ticket_id, result.execution_id)
            generation = result.ticket_generation
        except AttributeError as error:
            raise ValueError("accepted coordinator result lacks attempt fields") from error
        if code == "pending":
            if generation is not None:
                raise ValueError("queued result unexpectedly contains a generation")
            return cls(result, attempt, None)
        return cls(result, attempt, AdmittedAttempt(attempt, generation))


class LifecycleAdapter:
    """Explicitly constructed offline seam; does not execute returned effects.

    Callers retain the handles returned at submission and admission. Completion
    requires the admitted handle, not a correlation-ID lookup. The coordinator
    decides all admission, cancellation and terminal outcomes. Its raw Result
    (including effect reservations and operation IDs) is preserved unchanged.
    """

    def __init__(self, coordinator: LifecycleCoordinator) -> None:
        self._coordinator = coordinator

    def submit(self, ticket_id: str, size_bytes: int, deadline: float) -> AdmissionDecision:
        return AdmissionDecision.from_result(self._coordinator.request(ticket_id, size_bytes, deadline))

    def admit_next(self) -> AdmissionDecision:
        return AdmissionDecision.from_result(self._coordinator.admit_next())

    def poll_attempt(self, attempt: TicketAttempt) -> AdmissionDecision:
        """Try to admit only the exact attempt retained by this caller."""
        if not isinstance(attempt, TicketAttempt):
            raise TypeError("an exact ticket attempt is required")
        return AdmissionDecision.from_result(self._coordinator.admit_attempt(
            attempt.ticket_id, execution_id=attempt.execution_id))

    def cancel_waiting(self, attempt: TicketAttempt) -> Result:
        """Abandon a queued attempt without cancelling an already-admitted one."""
        if not isinstance(attempt, TicketAttempt):
            raise TypeError("an exact ticket attempt is required")
        return self._coordinator.cancel(attempt.ticket_id, execution_id=attempt.execution_id, queued_only=True)

    def cancel(self, attempt: TicketAttempt) -> Result:
        if not isinstance(attempt, TicketAttempt):
            raise TypeError("an exact ticket attempt is required")
        return self._coordinator.cancel(attempt.ticket_id, execution_id=attempt.execution_id)

    def claim_inference(self, admitted: AdmittedAttempt) -> Result:
        """One exact invocation permission; never a physical start receipt."""
        if type(admitted) is not AdmittedAttempt:
            raise TypeError("an exact admitted attempt is required")
        return self._coordinator.claim_inference(
            admitted.attempt.ticket_id, execution_id=admitted.attempt.execution_id,
            generation=admitted.generation)

    def complete(self, admitted: AdmittedAttempt, *, physical_finished: bool, success: bool,
                 uncertain: bool = False, cancelled: bool = False) -> Result:
        if not isinstance(admitted, AdmittedAttempt):
            raise TypeError("an admitted attempt is required")
        return self._coordinator.complete_ticket(
            admitted.attempt.ticket_id, execution_id=admitted.attempt.execution_id,
            generation=admitted.generation, physical_finished=physical_finished,
            success=success, uncertain=uncertain, cancelled=cancelled,
        )

    def pending_cancellations(self) -> tuple[TicketAttempt, ...]:
        # Level-triggered, never acknowledge or release capacity here.
        return tuple(TicketAttempt(ticket_id, execution_id)
                     for ticket_id, execution_id in self._coordinator.pending_cancellations())
