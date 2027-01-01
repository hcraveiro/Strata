"""Explicit synchronous effect-dispatch contract; no production wiring.

The coordinator owns the one-shot commitment. An injected offline backend
reports physical evidence for exactly one reservation. The optional native
backend consumes the original committed invocation before touching its owners.
No result or exception
is interpreted as proof of resource release. The shared coordinator accounts for each caller before authorization through
return. The recovery gate drains callers, not native processes; external
physical evidence is still mandatory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, TYPE_CHECKING

from .lifecycle_evidence import EffectEvidence, classify_effect

if TYPE_CHECKING:
    from .lifecycle import Effect, LifecycleCoordinator, Result
    from .lifecycle_native_effects import NativeEffectBackend


@dataclass(frozen=True)
class PhysicalOutcome:
    effect: Effect
    success: bool
    # Acquisition for spawn; release for teardown. None means unverified.
    resource_flag: bool | None


@dataclass(frozen=True)
class DispatchReport:
    authorization: Result
    started: Result | None = None
    completion: Result | None = None
    dispatched: bool = False


class EffectExecutor:
    """Consume coordinator grants once, without an additional queue or retry.

    execute() is synchronous and may block in the injected backend. Timeout
    policy belongs to the caller; a timed-out call may still report late evidence.
    Neither a returned grant nor DispatchReport proves physical quiescence.
    """

    def __init__(self, coordinator: LifecycleCoordinator,
                 backend: Callable[[Effect], PhysicalOutcome | EffectEvidence] | NativeEffectBackend) -> None:
        from .lifecycle_native_effects import NativeEffectBackend
        self._native = type(backend) is NativeEffectBackend
        if self._native:
            backend.bind(coordinator)
        elif not callable(backend):
            raise TypeError("an explicit effect backend is required")
        self._coordinator = coordinator
        self._backend = backend

    @staticmethod
    def _granted(result: Result, effect: Effect) -> bool:
        # PENDING from these specific methods is the grant/start acknowledgement.
        # A PENDING request, a reservation, or a terminal OK is not a grant.
        code = result.code.value
        if code not in ("pending", "ok", "conflict", "refused", "full", "not_found",
                        "stale", "failed", "uncertain"):
            raise ValueError("unrecognized coordinator status")
        return code == "pending" and result.operation_id == effect.operation_id

    def execute(self, effect: Effect) -> DispatchReport:
        c = self._coordinator
        if effect.kind == "spawn" and effect.resource is None:
            authorize, started, complete = c.authorize_spawn, c.spawn_started, c.spawn_complete
            resource_key = "resource_acquired"
        elif effect.kind == "teardown" and effect.resource in ("engine", "vision"):
            authorize, started, complete = c.authorize_teardown, c.teardown_started, c.teardown_complete
            resource_key = "resource_released"
        else:
            raise ValueError("unsupported effect kind or resource")

        # Register before requesting authority, so recovery cannot miss the
        # invocation in the authorization-to-backend gap. Registration failure
        # is a refusal, not evidence that physical work was attempted.
        token = c.begin_effect_invocation(effect)
        try:
            return self._dispatch(effect, token, authorize, started, complete, resource_key)
        finally:
            c.end_effect_invocation(token)

    def _dispatch(self, effect: Effect, token: object, authorize, started, complete,
                  resource_key: str) -> DispatchReport:
        c = self._coordinator
        # No local grant cache. The coordinator serializes competing executors.
        # A grant is consumed by this invocation, never returned as a callable.
        try:
            grant = authorize(effect, invocation=token)
            granted = self._granted(grant, effect)
        except BaseException:
            c.report_effect_uncertain(effect)
            raise
        if not granted:
            if grant.code.value == "pending":
                return DispatchReport(grant, completion=c.report_effect_uncertain(effect))
            return DispatchReport(grant)

        try:
            start = started(effect, invocation=token)
            started_ok = self._granted(start, effect)
        except BaseException:
            c.report_effect_uncertain(effect)
            raise
        if not started_ok:
            # The commitment cannot be silently rolled back, even if this caller
            # did not reach the backend. No action follows a rejected start.
            return DispatchReport(grant, start, c.report_effect_uncertain(effect))

        try:
            outcome = (self._backend.dispatch(c, effect, token) if self._native
                       else self._backend(effect))
            if isinstance(outcome, EffectEvidence):
                flags = classify_effect(effect, outcome)
                if flags is None:
                    final = c.report_effect_uncertain(effect)
                else:
                    success, resource_flag = flags
                    final = complete(effect, success=success, invocation=token, evidence=outcome,
                                     **{resource_key: resource_flag})
            elif (not isinstance(outcome, PhysicalOutcome) or outcome.effect != effect
                    or type(outcome.success) is not bool or type(outcome.resource_flag) is not bool):
                final = c.report_effect_uncertain(effect)
            else:
                final = complete(effect, success=outcome.success,
                                 **{resource_key: outcome.resource_flag})
        except BaseException:
            # Do not retry, infer non-ownership, or swallow shutdown/interrupt.
            c.report_effect_uncertain(effect)
            raise
        return DispatchReport(grant, start, final, dispatched=True)
