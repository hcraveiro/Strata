"""Inactive end-to-end lifecycle path; no Service or Control wiring.

The caller drives explicit transitions and consumes returned reservations.
There is no background worker, retry, deadline timer or physical verifier.
Only the strict coordinator is constructed here; the injected backend and
recovery evidence remain trusted inputs to the offline contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from .lifecycle import Effect, Fence, Limits, Result, TerminalTicketEvidence
    from .lifecycle_evidence import EffectEvidence, RecoveryEvidence
    from .lifecycle_executor import DispatchReport


class Transition(Enum):
    LOAD = "load"
    LOCK = "lock"
    UNLOAD = "unload"
    LOCK_DRAIN_UNLOAD = "lock_drain_unload"
    UNLOCK = "unlock"


@dataclass(frozen=True)
class TransitionDispatch:
    source: Result
    reports: tuple[DispatchReport, ...]

    @property
    def unattempted(self) -> tuple[Effect, ...]:
        return self.source.effects[len(self.reports):]


def _dispatch_reserved(result: Result, execute: Callable[[Effect], DispatchReport]) -> TransitionDispatch:
    """Consume one returned batch at most once per call, never follow-up effects.

    A refusal or uncertain result stops the batch. The caller retains the
    original result and individual reports; neither a report nor its presence
    proves physical release. The coordinator authorizes every exact effect.
    """
    effects = result.effects
    if not effects:
        return TransitionDispatch(result, ())
    operation_id = result.follow_up_operation_id or result.operation_id
    if (type(effects) is not tuple or len(effects) > 2 or not operation_id
            or result.code.value not in ("ok", "pending")
            or any(effect.operation_id != operation_id for effect in effects)):
        raise ValueError("invalid reservation batch")
    if len(effects) == 1:
        valid_shape = ((effects[0].kind == "spawn" and effects[0].resource is None)
                       or (effects[0].kind == "teardown" and effects[0].resource in ("engine", "vision")))
    else:
        valid_shape = (all(effect.kind == "teardown" for effect in effects)
                       and tuple(effect.resource for effect in effects) == ("engine", "vision")
                       and effects[0].generation == effects[1].generation)
    if not valid_shape:
        raise ValueError("invalid reservation batch shape")
    reports = []
    for effect in effects:
        report = execute(effect)
        reports.append(report)
        completion = report.completion
        # Only an incomplete, positively reported teardown can advance to its
        # second reservation. Follow-up loads must be driven separately.
        if (not report.dispatched or completion is None
                or completion.operation_id != effect.operation_id
                or completion.code.value != "pending" or completion.effects):
            break
    return TransitionDispatch(result, tuple(reports))


class LifecycleTransitions:
    """Compose the existing strict coordinator, adapter and executor offline."""

    def __init__(self, *, limits: Limits, clock: Callable[[], float],
                 backend: Callable[[Effect], EffectEvidence]) -> None:
        from .lifecycle import LifecycleCoordinator
        from .lifecycle_adapter import LifecycleAdapter
        from .lifecycle_executor import EffectExecutor

        self._coordinator = LifecycleCoordinator.for_physical_evidence(limits=limits, clock=clock)
        self.admission = LifecycleAdapter(self._coordinator)
        self._executor = EffectExecutor(self._coordinator, backend)

    def transition(self, command: Transition) -> Result:
        if not isinstance(command, Transition):
            raise ValueError("an explicit lifecycle transition is required")
        c = self._coordinator
        return {Transition.LOAD: c.load, Transition.LOCK: c.lock,
                Transition.UNLOAD: c.unload, Transition.LOCK_DRAIN_UNLOAD: c.lock_drain_unload,
                Transition.UNLOCK: c.unlock}[command]()

    def dispatch(self, result: Result) -> TransitionDispatch:
        return _dispatch_reserved(result, self._executor.execute)

    def dispatch_effect(self, effect: Effect) -> DispatchReport:
        """Explicitly consume a retained reservation, not retry an uncertain effect."""
        return self._executor.execute(effect)

    def drain_progress(self, operation_id: str) -> Result:
        return self._coordinator.drain_progress(operation_id)

    def timeout(self, operation_id: str) -> Result:
        return self._coordinator.operation_timeout(operation_id)

    def expire(self) -> Result:
        return self._coordinator.expire()

    def set_fences(self, fence: Fence) -> Result:
        return self._coordinator.set_fences(fence=fence)

    def snapshot(self) -> dict:
        return self._coordinator.snapshot()

    def operation_result(self, operation_id: str) -> Result | None:
        return self._coordinator.operation_result(operation_id)

    def begin_recovery(self) -> object:
        return self._coordinator.begin_effect_recovery()

    def seal_recovery(self, owner: object) -> object:
        return self._coordinator.seal_effect_recovery(owner)

    def reconcile_unloaded(self, evidence: RecoveryEvidence, *, manual_hold: bool,
                           terminal_tickets: tuple[TerminalTicketEvidence, ...] = ()) -> Result:
        from .lifecycle import RecoveryState, Residency, ResourceState
        from .lifecycle_evidence import RecoveryEvidence

        if type(evidence) is not RecoveryEvidence or type(evidence.observed_generation) is not int:
            raise ValueError("typed recovery evidence is required")
        # The strict coordinator atomically checks the seal, incarnation,
        # generation, scope, terminal tickets and evidence. No fresh snapshot
        # lookup or retry is used to make stale evidence appear current.
        return self._coordinator.reconcile(
            manual_hold=manual_hold, residency=Residency.UNLOADED, resource=ResourceState.NOT_OWNED,
            recovery=RecoveryState.RECONCILED, engine_generation=evidence.observed_generation + 1,
            quiescence_proven=True, all_effects_resolved=True, terminal_tickets=terminal_tickets,
            recovery_token=evidence.seal, recovery_evidence=evidence,
        )
