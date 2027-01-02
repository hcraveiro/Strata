"""Bind the real native owners to the existing strict effect executor.

Inactive until explicitly composed with LifecycleTransitions. Constructor
configuration and the independent resource probe are trusted internal inputs,
not HTTP payloads. There is deliberately no default GPU/resource verifier.
NativeProcessOwner still fences legacy inference and encoding. The explicit
owned request method is not a live serving path.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
import threading
import time

from .lifecycle import Effect, LifecycleCoordinator
from .lifecycle_evidence import EffectEvidence, ProcessObservation, ScopeObservation
from .lifecycle_native import NativeProcessOwner


@dataclass(frozen=True)
class NativeScopeProbe:
    """Exact scope to inspect, with process diagnostics, not resource evidence."""

    effect: Effect
    resource: str
    scope_identity: str
    processes: ProcessObservation
    job_scope_id: str | None
    root_pid: int | None
    root_exit_code: int | None


@dataclass(frozen=True)
class NativeProbeResult:
    """Trusted verifier's response bound to the exact effect and scope target."""

    target: NativeScopeProbe
    observation: ScopeObservation


@dataclass
class _Scope:
    resource: str
    generation: int
    identity: str
    owner: NativeProcessOwner | None = None
    job: object | None = None
    root: object | None = None
    job_scope_id: str | None = None
    teardown_verified: bool = False
    inference_used: bool = False
    reusable_boundary: str | None = None


class NativeEffectBackend:
    """Retain at most one generation of two scopes, including uncertain ones.

    Only the original strict executor's committed invocation can enter this
    backend. It cannot authorize itself, retry an effect or accept a foreign
    coordinator. A process observation is necessary but never sufficient:
    the explicit independent probe must return NativeProbeResult bound to
    this target, with matching ScopeObservation covering resource ownership
    as well as the entire process scope.

    A failed start may clean up its own partial scopes, but never declares
    release on that basis. Unverified scopes remain retained and block reuse;
    verified recovery/cleanup of uncertain owners is a separate integration
    gate. No production path constructs this backend yet.
    """

    def __init__(self, *, engine_args, engine_options=None, vision=None,
                 vision_options=None, probe, startup_timeout=240.0, cleanup_timeout=10.0):
        if (type(engine_args) is not tuple or len(engine_args) != 2
                or type(engine_args[0]) is not str or not engine_args[0]
                or type(engine_args[1]) not in (tuple, list)
                or any(type(arg) is not str for arg in engine_args[1])):
            raise ValueError("fixed engine executable and arguments required")
        if not callable(probe):
            raise TypeError("independent resource probe required")
        for value, maximum in ((startup_timeout, 3600), (cleanup_timeout, 60)):
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or not 0 < value <= maximum):
                raise ValueError("invalid native effect timeout")
        engine_options = {} if engine_options is None else engine_options
        vision_options = {} if vision_options is None else vision_options
        if (type(engine_options) is not dict
                or set(engine_options) - {"cwd", "log", "env", "inkling", "muse"}
                or type(vision_options) is not dict or set(vision_options) - {"env"}
                or (vision is not None and type(vision) is not dict)
                or (vision is None and vision_options)):
            raise ValueError("unsupported owned constructor options")
        self._engine = (engine_args[0], tuple(engine_args[1]))
        self._engine_options = copy.deepcopy(engine_options)
        self._vision = copy.deepcopy(vision)
        self._vision_options = copy.deepcopy(vision_options)
        self._probe = probe
        self._startup_timeout = startup_timeout
        self._cleanup_timeout = cleanup_timeout
        self._lock = threading.Lock()
        self._coordinator = None
        self._scopes: dict[str, _Scope] = {}
        self._cleanup_failed = False
        self._request_caller = None
        self._native_recovery_owner = None

    def bind(self, coordinator):
        if (type(coordinator) is not LifecycleCoordinator
                or not coordinator.snapshot()["physical_evidence_required"]):
            raise TypeError("strict coordinator required")
        with self._lock:
            if self._coordinator is not None:
                raise RuntimeError("native backend already bound")
            self._coordinator = coordinator

    def dispatch(self, coordinator, effect, invocation):
        if coordinator is not self._coordinator or self._coordinator is None:
            raise RuntimeError("native backend coordinator mismatch")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("native effect backend already owned")
        try:
            if self._request_caller is not None:
                raise RuntimeError("native request caller must be drained before lifecycle effects")
            if not coordinator.claim_effect_dispatch(effect, invocation=invocation):
                raise RuntimeError("exact native effect dispatch refused")
            if effect.kind == "spawn":
                return self._spawn(effect)
            return self._teardown(effect)
        finally:
            self._lock.release()

    def run_inference(self, coordinator, admitted, *, ids, max_new, timeout=600.0):
        """Explicit owned token request; not yet a Service/HTTP backend."""
        from .lifecycle_native_request import _run_owned_request

        if coordinator is not self._coordinator or self._coordinator is None:
            raise RuntimeError("native request coordinator mismatch")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("native effect backend already owned")
        try:
            return _run_owned_request(self, coordinator, admitted, ids=ids,
                                      max_new=max_new, timeout=timeout)
        finally:
            self._lock.release()

    def drain_request_caller(self, coordinator):
        """Release retained local caller accounting only after its writer exits.

        This does not close an owner, complete a ticket or prove native release.
        A blocked writer keeps the coordinator recovery seal unavailable.
        """
        if coordinator is not self._coordinator or self._coordinator is None:
            raise RuntimeError("native request coordinator mismatch")
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if self._request_caller is None:
                return True
            token, writer = self._request_caller
            if writer is not None and writer.is_alive():
                return False
            if writer is not None and writer.ident is not None:
                writer.join(0)
            coordinator.end_native_inference(token)
            self._request_caller = None
            return True
        finally:
            self._lock.release()

    def recover_unloaded(self, path, *, probe, timeout=30.0):
        """Explicit recovery of fully captured uncertain scopes; no automatic retry.

        The independent recovery probe is mandatory. The caller must not use
        the generic external recovery API concurrently with this owned path.
        """
        from .lifecycle_native_recovery import _recover_owned_unloaded
        from .lifecycle_transitions import LifecycleTransitions

        if (type(path) is not LifecycleTransitions or self._coordinator is None
                or path._coordinator is not self._coordinator):
            raise RuntimeError("native recovery coordinator mismatch")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("native effect backend already owned")
        try:
            return _recover_owned_unloaded(self, path, probe=probe, timeout=timeout)
        finally:
            self._lock.release()

    def _spawn(self, effect):
        if self._request_caller is not None:
            raise RuntimeError("previous native caller not drained")
        if self._native_recovery_owner is not None:
            raise RuntimeError("previous native recovery not drained")
        if effect.generation < 1:
            raise RuntimeError("native spawn requires a reconciled generation")
        if self._scopes and not all(
                scope.teardown_verified and scope.generation < effect.generation
                and (scope.owner is None or (self._same_scope(scope) and scope.owner.snapshot()["closed"]))
                for scope in self._scopes.values()):
            raise RuntimeError("previous native scope not verified released")
        # Retain exact identities before any construction. The absent vision
        # scope also requires independent non-ownership evidence.
        scopes = {role: _Scope(role, effect.generation, f"{effect.operation_id}:{role}")
                  for role in ("engine", "vision")}
        self._scopes = scopes
        self._cleanup_failed = False
        deadline = time.monotonic() + self._startup_timeout
        try:
            engine = NativeProcessOwner("engine", effect.generation, deadline)
            scopes["engine"].owner = engine
            engine.build(self._engine[0], list(self._engine[1]), **copy.deepcopy(self._engine_options))
            self._capture(scopes["engine"])
            if self._vision is not None:
                vision = NativeProcessOwner("vision", effect.generation, deadline)
                scopes["vision"].owner = vision
                vision.build(copy.deepcopy(self._vision), **copy.deepcopy(self._vision_options))
                self._capture(scopes["vision"])
        except BaseException:
            # Compensation is limited to the exact scopes created by this
            # committed spawn. Preserve the original failure and retain
            # owners even when cleanup fails. Never infer release.
            for scope in reversed(tuple(scopes.values())):
                if scope.owner is not None:
                    try:
                        scope.owner.close(graceful=False, timeout=self._cleanup_timeout)
                    except Exception:
                        self._cleanup_failed = True
            raise
        observations, targets = [], []
        for scope in scopes.values():
            expected = ProcessObservation.READY if scope.owner is not None else ProcessObservation.NEVER_CREATED
            observed = self._observe(effect, scope, expected, deadline)
            if observed is None:
                return None
            observation, target = observed
            observations.append(observation)
            targets.append(target)
        # Recheck both exact scopes after both probes, not just the last one.
        for scope, target in zip(scopes.values(), targets):
            if self._target(effect, scope, target.processes) != target:
                return None
        if time.monotonic() >= deadline:
            return None
        return EffectEvidence(effect, True, tuple(observations))

    @staticmethod
    def _capture(scope):
        owner = scope.owner
        scope.job, scope.root = owner.job, owner.proc
        if scope.job is None or scope.root is None or scope.job.root is not scope.root:
            raise RuntimeError("native scope identity unavailable")
        scope.job_scope_id = scope.job.snapshot().scope_id
        if not scope.job_scope_id:
            raise RuntimeError("native job scope identity unavailable")

    @staticmethod
    def _same_scope(scope):
        return (scope.owner is not None and scope.job is not None and scope.root is not None
                and scope.owner.job is scope.job and scope.owner.proc is scope.root
                and scope.job.root is scope.root
                and scope.job.snapshot().scope_id == scope.job_scope_id)

    def _target(self, effect, scope, expected):
        if scope.generation != effect.generation:
            return None
        if scope.owner is None:
            if expected is not ProcessObservation.NEVER_CREATED:
                return None
            return NativeScopeProbe(effect, scope.resource, scope.identity, expected, None, None, None)
        if not self._same_scope(scope):
            return None
        state = scope.owner.snapshot()
        job = state["job"]
        if (state["role"] != scope.resource or state["generation"] != scope.generation
                or job is None or job.role != scope.resource or job.scope_id != scope.job_scope_id
                or job.root_pid != scope.root.pid or not job.assigned or not job.resumed):
            return None
        if expected is ProcessObservation.READY:
            if not state["ready"] or job.closed or job.root_exit_code is not None or not job.active_processes:
                return None
        elif expected is ProcessObservation.TERMINATED:
            if (not state["closed"] or state["reader_alive"] or state["writer_alive"]
                    or not job.closed or job.root_exit_code is None):
                return None
        else:
            return None
        return NativeScopeProbe(effect, scope.resource, scope.identity, expected,
                                job.scope_id, job.root_pid, job.root_exit_code)

    def _observe(self, effect, scope, expected, deadline):
        if time.monotonic() >= deadline:
            return None
        target = self._target(effect, scope, expected)
        if target is None:
            return None
        result = self._probe(target)
        if (time.monotonic() >= deadline or self._target(effect, scope, expected) != target
                or type(result) is not NativeProbeResult or result.target != target):
            return None
        evidence = result.observation
        if (type(evidence) is not ScopeObservation or evidence.resource != target.resource
                or evidence.scope_identity != target.scope_identity
                or evidence.processes is not expected):
            return None
        valid = evidence.ready() if expected is ProcessObservation.READY else evidence.released()
        return (evidence, target) if valid else None

    def _teardown(self, effect):
        scope = self._scopes.get(effect.resource)
        if (scope is None or scope.generation != effect.generation
                or scope.teardown_verified):
            raise RuntimeError("native teardown scope mismatch or replay")
        deadline = time.monotonic() + self._cleanup_timeout
        if scope.owner is not None:
            if not self._same_scope(scope):
                raise RuntimeError("native teardown identity mismatch")
            scope.owner.close(timeout=self._cleanup_timeout)
        expected = ProcessObservation.TERMINATED if scope.owner is not None else ProcessObservation.NEVER_CREATED
        observed = self._observe(effect, scope, expected, deadline)
        if observed is None:
            return None
        scope.teardown_verified = True
        return EffectEvidence(effect, True, (observed[0],))
