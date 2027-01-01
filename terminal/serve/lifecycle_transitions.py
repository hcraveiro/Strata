"""Explicit lifecycle path; no live Service or Control wiring.

The caller drives explicit transitions and consumes returned reservations.
An optional explicitly owned driver dispatches returned batches; neither the
path nor the driver retries, runs a deadline timer, or verifies physical state.
The injected backend and recovery evidence remain trusted inputs. The optional
native ownership backend requires an explicit independent resource probe.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import threading
from typing import Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from .lifecycle import Effect, Fence, Limits, Result, TerminalTicketEvidence
    from .lifecycle_evidence import EffectEvidence, RecoveryEvidence
    from .lifecycle_executor import DispatchReport
    from .lifecycle_native_effects import NativeEffectBackend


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


def _validate_batch(result: Result) -> tuple[Effect, ...]:
    effects = result.effects
    if not effects:
        return ()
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
    return effects


def _dispatch_reserved(result: Result, execute: Callable[[Effect], DispatchReport]) -> TransitionDispatch:
    """Consume one returned batch at most once per call, never follow-up effects.

    A refusal or uncertain result stops the batch. The caller retains the
    original result and individual reports; neither a report nor its presence
    proves physical release. The coordinator authorizes every exact effect.
    """
    effects = _validate_batch(result)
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
    """Compose the existing strict coordinator, adapter and explicit executor."""

    def __init__(self, *, limits: Limits, clock: Callable[[], float],
                 backend: Callable[[Effect], EffectEvidence] | NativeEffectBackend) -> None:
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


class TransitionDriver:
    """One owned worker for exact returned reservations, not another ticket queue.

    Inactive until explicitly constructed by a caller. The caller must route
    reservations through this driver rather than concurrently dispatching them
    elsewhere. It retains at most one waiting batch, one active batch and one
    dispatch report. The strict coordinator remains the grant authority.
    A timed-out close does not terminate Python or native work: retain this
    object and join again after the backend returns. Physical recovery still
    requires independent evidence. No retry or autonomous drain progression.
    """

    def __init__(self, path: LifecycleTransitions) -> None:
        if type(path) is not LifecycleTransitions:
            raise TypeError("strict LifecycleTransitions required")
        self._path = path
        self._cv = threading.Condition()
        self._pending = None
        self._active = None
        self._last = None
        self._failure = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="mlr-transition-driver", daemon=False)
        self._thread.start()

    @staticmethod
    def _operation(result: Result) -> str:
        return result.follow_up_operation_id or result.operation_id

    @staticmethod
    def _check_timeout(timeout: float) -> None:
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout < 0:
            raise ValueError("finite nonnegative wait required")

    def snapshot(self) -> dict:
        with self._cv:
            return {"closed": self._closed, "alive": self._thread.is_alive(),
                    "pending": None if self._pending is None else self._operation(self._pending),
                    "active": None if self._active is None else self._operation(self._active),
                    "failure": self._failure, "last": self._last}

    def offer(self, result: Result) -> None:
        """Transfer one exact reservation without waiting for backend work.

        Rejection explicitly times out the named operation, never silently
        abandons its reservation. Identical currently-owned batches coalesce.
        """
        from .lifecycle import Result
        if type(result) is not Result:
            raise TypeError("exact coordinator Result required")
        if not _validate_batch(result):
            return
        with self._cv:
            if not self._closed:
                if any(owned is not None and owned.effects == result.effects
                       for owned in (self._active, self._pending)):
                    return
                if self._pending is None:
                    self._pending = result
                    self._cv.notify_all()
                    return
        self._path.timeout(self._operation(result))
        raise RuntimeError("transition driver closed or mailbox full")

    def _run(self) -> None:
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                result, self._pending = self._pending, None
                self._active = result
            try:
                outcome = self._path.dispatch(result)
                with self._cv:
                    self._last = outcome
                final = outcome.reports[-1] if outcome.reports else None
                if (outcome.unattempted or final is None or not final.dispatched
                        or final.completion is None or final.completion.code.value != "ok"):
                    # For a stale/cancelled batch this is a no-op; for an
                    # unfinished operation it preserves the coordinator fence.
                    self._path.timeout(self._operation(result))
                elif final.completion.effects:
                    # Only consume the explicit new reservation returned by
                    # the coordinator, e.g. unload followed by demand load.
                    self.offer(final.completion)
            except BaseException as error:
                with self._cv:
                    self._failure = type(error).__name__
                    self._closed = True
                    pending, self._pending = self._pending, None
                try:
                    self._path.timeout(self._operation(result))
                finally:
                    if pending is not None:
                        self._path.timeout(self._operation(pending))
            finally:
                with self._cv:
                    self._active = None
                    self._cv.notify_all()

    def wait_idle(self, timeout: float) -> bool:
        self._check_timeout(timeout)
        with self._cv:
            return self._cv.wait_for(lambda: self._pending is None and self._active is None, timeout)

    def close(self, timeout: float) -> bool:
        """Close intake, cancel waiting reservations, and join the owned worker.

        False means the worker is still alive. Fence its exact active operation
        without pretending it stopped; the owner must retain and join it again.
        """
        self._check_timeout(timeout)
        with self._cv:
            self._closed = True
            pending, self._pending = self._pending, None
            self._cv.notify_all()
        if pending is not None:
            self._path.timeout(self._operation(pending))
        self._thread.join(timeout)
        if self._thread.is_alive():
            with self._cv:
                active = self._active
            if active is not None:
                self._path.timeout(self._operation(active))
            return False
        return True
