"""Bounded synchronous admission wait for the inactive MLR transport path.

One HTTP caller owns one submitted ticket. The coordinator remains the queue
and admission authority; this module neither buffers payloads nor dispatches
load/inference effects. The caller must hand off initial load reservations to
the transition driver before waiting. The same monotonic clock and absolute
queue deadline must be used at submission and throughout the wait.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from .lifecycle import Result
    from .lifecycle_adapter import AdmissionDecision, LifecycleAdapter, TicketAttempt


SSE_KEEPALIVE = b": keep-alive\n\n"


class WaitStatus(Enum):
    ADMITTED = "admitted"
    DEADLINE = "deadline"
    DISCONNECTED = "disconnected"
    REJECTED = "rejected"


@dataclass(frozen=True)
class WaitOutcome:
    status: WaitStatus
    decision: AdmissionDecision | None = None
    cancellation: Result | None = None


def _finite(value: float) -> bool:
    try:
        return type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        return False


def queue_deadline(*, clock: Callable[[], float], timeout: float) -> float:
    """Capture once at ingress; use the result for submit and wait, not retries."""
    if not _finite(timeout) or timeout <= 0:
        raise ValueError("a finite positive queue timeout is required")
    now = clock()
    if not _finite(now):
        raise ValueError("invalid monotonic clock")
    deadline = now + timeout
    if not _finite(deadline) or deadline <= now:
        raise ValueError("invalid absolute queue deadline")
    return deadline


def wait_for_admission(admission: LifecycleAdapter, attempt: TicketAttempt, *, deadline: float,
                       clock: Callable[[], float], cancelled: Callable[[], bool],
                       wait: Callable[[float], object],
                       heartbeat: Callable[[bytes], None] | None = None,
                       poll_interval: float = 0.1, heartbeat_interval: float = 10.0) -> WaitOutcome:
    """Wait for a queued attempt, not for an arbitrary next FIFO ticket.

    Call only for a PENDING submission; immediate admissions bypass this wait.
    A streaming caller may supply a writer for an already-open SSE connection;
    nonstreaming callers pass None. Writers and waits must honor their own I/O
    bounds. No callback runs under the coordinator state lock. No new deadline
    is minted here; the coordinator also enforces the original ticket deadline.

    A disconnect/deadline racing an admission returns the admitted handle and
    requests cancellation. That capacity remains occupied until explicit
    physical terminal/non-start evidence. The caller must not run inference
    unless status is ADMITTED, and must check cancellation again at dispatch.
    """
    if (not _finite(deadline) or not _finite(poll_interval) or poll_interval <= 0
            or not _finite(heartbeat_interval) or heartbeat_interval <= 0):
        raise ValueError("finite deadline and positive finite intervals required")
    if not all(callable(fn) for fn in (clock, cancelled, wait)) or (heartbeat is not None and not callable(heartbeat)):
        raise TypeError("explicit wait/clock/cancellation callbacks required")
    granted = None
    decision = None
    cancellation_attempted = False

    def now():
        value = clock()
        if not _finite(value):
            raise ValueError("invalid monotonic clock")
        return value

    def stop_status():
        if cancelled():
            return WaitStatus.DISCONNECTED
        if now() >= deadline:
            return WaitStatus.DEADLINE
        return None

    def cancel_owned_wait():
        # Before receiving our own grant, never cancel work admitted by a
        # competing caller. Once granted, request cancellation but retain it.
        nonlocal cancellation_attempted
        cancellation_attempted = True
        return admission.cancel(attempt) if granted is not None else admission.cancel_waiting(attempt)

    def stopped(status):
        return WaitOutcome(status, decision, cancel_owned_wait())

    try:
        next_heartbeat = now() + heartbeat_interval
        while True:
            status = stop_status()
            if status is not None:
                return stopped(status)
            decision = admission.poll_attempt(attempt)
            try:
                status_code = decision.result.code.value
                decision_attempt = decision.attempt
                admitted = decision.admitted
            except AttributeError as error:
                raise ValueError("admission returned a malformed decision") from error
            if status_code not in ("ok", "pending", "conflict", "refused", "full", "not_found",
                                   "stale", "failed", "uncertain", "expired"):
                raise ValueError("admission returned an unknown status")
            if status_code == "ok":
                if (decision_attempt != attempt or admitted is None or admitted.attempt != attempt
                        or type(admitted.generation) is not int or admitted.generation < 0):
                    raise ValueError("admission returned a mismatched grant")
                granted = admitted
            elif status_code == "pending":
                if decision_attempt != attempt or admitted is not None:
                    raise ValueError("pending admission returned contradictory identity")
            elif decision_attempt is not None or admitted is not None:
                raise ValueError("rejected admission unexpectedly contains an attempt")
            status = stop_status()
            if status is not None:
                return stopped(status)
            if granted is not None:
                return WaitOutcome(WaitStatus.ADMITTED, decision)
            if decision.result.code.value == "expired":
                return stopped(WaitStatus.DEADLINE)
            if decision.result.code.value != "pending":
                return stopped(WaitStatus.REJECTED)
            if decision.attempt != attempt:
                raise ValueError("pending admission returned a mismatched attempt")
            current = now()
            if heartbeat is not None and current >= next_heartbeat:
                if (status := stop_status()) is not None:
                    return stopped(status)
                heartbeat(SSE_KEEPALIVE)
                next_heartbeat = now() + heartbeat_interval
            left = deadline - now()
            if left <= 0:
                continue
            delay = min(poll_interval, left)
            if heartbeat is not None:
                delay = min(delay, max(0.0, next_heartbeat - now()))
            if delay > 0:
                wait(delay)
    except BaseException:
        # No retry or inference completion is inferred from a failed writer,
        # interrupted wait or callback exception. Keep admitted capacity fenced
        # by its original identity until the caller can establish termination.
        if not cancellation_attempted:
            cancel_owned_wait()
        raise
