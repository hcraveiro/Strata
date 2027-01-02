"""Explicit same-incarnation recovery of fully captured native scopes.

The existing strict coordinator owns the recovery seal and terminal accounting.
This path may close the exact retained Windows jobs, but neither an empty job
nor pipe quiescence establishes physical resource release. A separate trusted
probe must return exact, current evidence for both roles. There is deliberately
no permissive hardware probe and no production caller.

Partial constructor identities, prior control incarnations and blocked native
callers remain fenced until separately qualified recovery is available.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

from .lifecycle import NativeRecoveryCheckpoint, ResultCode, TerminalTicketEvidence, TicketState
from .lifecycle_evidence import ProcessObservation, RecoveryEvidence, ScopeObservation


@dataclass(frozen=True)
class NativeRecoveryTarget:
    checkpoint: NativeRecoveryCheckpoint
    attempt: object
    resource: str
    scope_identity: str
    processes: ProcessObservation
    job_scope_id: str | None
    root_pid: int | None
    root_exit_code: int | None


@dataclass(frozen=True)
class NativeRecoveryProbeResult:
    target: NativeRecoveryTarget
    observation: ScopeObservation


def _recover_owned_unloaded(backend, path, *, probe, timeout):
    """Run under the original backend's exclusive lock, outside coordinator I/O."""
    if not callable(probe):
        raise TypeError("independent native recovery probe required")
    if (type(timeout) not in (int, float) or not math.isfinite(timeout)
            or not 0 < timeout <= 120):
        raise ValueError("invalid native recovery timeout")
    coordinator = path._coordinator
    if backend._request_caller is not None:
        raise RuntimeError("native request caller must be drained before recovery")
    if set(backend._scopes) != {"engine", "vision"}:
        raise RuntimeError("complete retained native scope pair required")
    scopes = tuple(backend._scopes[role] for role in ("engine", "vision"))
    captured = tuple(((scope.resource, scope.generation, scope.identity, scope.job_scope_id),
                      (scope.owner, scope.job, scope.root)) for scope in scopes)
    deadline = time.monotonic() + timeout

    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("native recovery deadline")
        return left

    if backend._native_recovery_owner is None:
        backend._native_recovery_owner = coordinator.begin_native_recovery()
    owner_token = backend._native_recovery_owner
    seal = coordinator.seal_effect_recovery(owner_token)
    checkpoint = coordinator.native_recovery_checkpoint(owner_token, seal)
    attempt = object()  # A fresh observation attempt even when the seal is unchanged.

    def current():
        remaining()
        if coordinator.native_recovery_checkpoint(owner_token, seal) != checkpoint:
            raise RuntimeError("native recovery checkpoint changed")
        for role, scope, (identity, objects) in zip(("engine", "vision"), scopes, captured):
            if (backend._scopes.get(role) is not scope or scope.resource != role
                    or (scope.resource, scope.generation, scope.identity, scope.job_scope_id) != identity
                    or any(actual is not original for actual, original in
                           zip((scope.owner, scope.job, scope.root), objects))):
                raise RuntimeError("native recovery scope replaced")

    def validate_identity(scope):
        if (scope.generation != checkpoint.generation or not scope.identity
                or dict(checkpoint.scopes).get(scope.resource, scope.identity) != scope.identity):
            raise RuntimeError("native recovery generation or scope mismatch")
        if scope.owner is None:
            if (scope.resource != "vision" or backend._vision is not None
                    or scope.job is not None or scope.root is not None
                    or scope.job_scope_id is not None):
                raise RuntimeError("native recovery missing captured process identity")
        else:
            if not backend._same_scope(scope):
                raise RuntimeError("native recovery captured process identity mismatch")
            state = scope.owner.snapshot()
            job = state["job"]
            if (state["role"] != scope.resource or state["generation"] != scope.generation
                    or state["writer_alive"] or job is None or job.role != scope.resource
                    or job.scope_id != scope.job_scope_id or job.root_pid != scope.root.pid
                    or not job.assigned or not job.resumed):
                raise RuntimeError("native recovery incomplete process scope")

    def target_for(scope):
        current()
        validate_identity(scope)
        if scope.owner is None:
            return NativeRecoveryTarget(checkpoint, attempt, scope.resource, scope.identity,
                                        ProcessObservation.NEVER_CREATED, None, None, None)
        state = scope.owner.snapshot()
        job = state["job"]
        if (not state["closed"] or state["reader_alive"] or state["writer_alive"]
                or not job.closed or job.root_exit_code is None):
            raise RuntimeError("native recovery process scope still owned")
        return NativeRecoveryTarget(checkpoint, attempt, scope.resource, scope.identity,
                                    ProcessObservation.TERMINATED, job.scope_id,
                                    job.root_pid, job.root_exit_code)

    # Refuse an incomplete pair before touching either owner. No foreign PID,
    # other service, global process scan or successor is ever a cleanup target.
    current()
    for scope in scopes:
        validate_identity(scope)
    for scope in reversed(scopes):
        current()
        validate_identity(scope)
        if scope.owner is not None and not scope.owner.snapshot()["closed"]:
            try:
                # An uncertain exchange is not a trusted graceful QUIT channel.
                scope.owner.close(graceful=False,
                                  timeout=min(remaining(), backend._cleanup_timeout))
            except BaseException:
                backend._cleanup_failed = True
                raise
        target_for(scope)

    observations, targets = [], []
    for scope in scopes:
        target = target_for(scope)
        result = probe(target)
        if (target_for(scope) != target or type(result) is not NativeRecoveryProbeResult
                or result.target != target):
            raise RuntimeError("native recovery probe target mismatch")
        observation = result.observation
        if (type(observation) is not ScopeObservation
                or observation.resource != target.resource
                or observation.scope_identity != target.scope_identity
                or observation.processes is not target.processes
                or not observation.released()):
            raise RuntimeError("native recovery requires independent full resource release evidence")
        observations.append(observation)
        targets.append(target)

    # Both scopes must still match after the last callback; do not renew a
    # seal or re-label an earlier observation to make stale evidence current.
    for scope, target in zip(scopes, targets):
        if target_for(scope) != target:
            raise RuntimeError("native recovery scope changed after probe")
    current()
    if any(generation != checkpoint.generation for _, _, generation in checkpoint.admitted):
        raise RuntimeError("native recovery admitted generation mismatch")
    # Full verified quiescence ends the exact retained attempts physically.
    # Their logical outcome remains UNCERTAIN, never retroactive success.
    tickets = tuple(TerminalTicketEvidence(ticket, execution, generation,
                                           TicketState.UNCERTAIN, True)
                    for ticket, execution, generation in checkpoint.admitted)
    evidence = RecoveryEvidence(checkpoint.incarnation, seal, checkpoint.generation,
                                tuple(observations))
    report = path.reconcile_unloaded(evidence, manual_hold=True, terminal_tickets=tickets)
    if report.code is ResultCode.OK:
        for scope in scopes:
            scope.teardown_verified = True
            scope.reusable_boundary = None
        backend._cleanup_failed = False
        backend._native_recovery_owner = None
    return report
