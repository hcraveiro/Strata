"""Deterministic queue wait tests, plus integration with the strict MLR path."""

from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from io import BytesIO
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from terminal.serve.lifecycle_wait import SSE_KEEPALIVE, WaitStatus, queue_deadline, wait_for_admission


class Code(Enum):
    OK = "ok"
    PENDING = "pending"
    CONFLICT = "conflict"
    EXPIRED = "expired"


def decision(code, attempt=None, admitted=None):
    return SimpleNamespace(result=SimpleNamespace(code=code), attempt=attempt, admitted=admitted)


class WaitContractTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.gone = False
        self.attempt = object()
        self.grant = SimpleNamespace(attempt=self.attempt, generation=0)
        self.admission = Mock(spec=["poll_attempt", "cancel_waiting", "cancel"])
        self.pending = decision(Code.PENDING, self.attempt)
        self.ready = decision(Code.OK, self.attempt, self.grant)
        self.admission.poll_attempt.return_value = self.pending
        self.writer = BytesIO()
        self.sleeps = []

    def sleep(self, seconds):
        self.assertGreater(seconds, 0)
        self.sleeps.append(seconds)
        self.now += seconds

    def run_wait(self, **kwargs):
        args = dict(deadline=13.0, clock=lambda: self.now, cancelled=lambda: self.gone,
                    wait=self.sleep, poll_interval=0.25, heartbeat_interval=1.0)
        args.update(kwargs)
        return wait_for_admission(self.admission, self.attempt, **args)

    def test_deadline_is_absolute_and_rejects_nonfinite_timeout(self):
        deadline = queue_deadline(clock=lambda: self.now, timeout=3.0)
        self.now += 2
        self.assertEqual(deadline, 13.0)
        for bad in (True, 0, -1, float("nan"), float("inf"), 10**400):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                queue_deadline(clock=lambda: self.now, timeout=bad)

    def test_sse_comments_while_parked_then_exact_admission(self):
        self.admission.poll_attempt.side_effect = lambda _: self.ready if self.now >= 12.5 else self.pending
        result = self.run_wait(heartbeat=self.writer.write)
        self.assertIs(result.status, WaitStatus.ADMITTED)
        self.assertIs(result.decision, self.ready)
        self.assertEqual(self.writer.getvalue(), b": keep-alive\n\n" * 2)
        self.assertTrue(all(call.args == (self.attempt,) for call in self.admission.poll_attempt.call_args_list))
        self.admission.cancel_waiting.assert_not_called()
        self.admission.cancel.assert_not_called()

    def test_nonstream_deadline_bounds_sleep_and_cancels_only_queued(self):
        result = self.run_wait(deadline=10.6)
        self.assertIs(result.status, WaitStatus.DEADLINE)
        self.assertAlmostEqual(sum(self.sleeps), 0.6)
        self.assertEqual(self.writer.getvalue(), b"")
        self.admission.cancel_waiting.assert_called_once_with(self.attempt)
        self.admission.cancel.assert_not_called()

    def test_disconnected_before_poll_never_claims_grant(self):
        self.gone = True
        result = self.run_wait(heartbeat=self.writer.write)
        self.assertIs(result.status, WaitStatus.DISCONNECTED)
        self.admission.poll_attempt.assert_not_called()
        self.admission.cancel_waiting.assert_called_once_with(self.attempt)
        self.assertEqual(self.writer.getvalue(), b"")

    def test_disconnect_racing_grant_preserves_admitted_handle(self):
        def poll(_):
            self.gone = True
            return self.ready
        self.admission.poll_attempt.side_effect = poll
        result = self.run_wait()
        self.assertIs(result.status, WaitStatus.DISCONNECTED)
        self.assertIs(result.decision.admitted, self.grant)
        self.admission.cancel.assert_called_once_with(self.attempt)
        self.admission.cancel_waiting.assert_not_called()

    def test_deadline_racing_grant_requests_cancellation_not_completion(self):
        def poll(_):
            self.now = 13.0
            return self.ready
        self.admission.poll_attempt.side_effect = poll
        result = self.run_wait()
        self.assertIs(result.status, WaitStatus.DEADLINE)
        self.assertIs(result.decision.admitted, self.grant)
        self.admission.cancel.assert_called_once_with(self.attempt)

    def test_coordinator_expiry_cannot_be_extended_by_waiter_deadline(self):
        self.admission.poll_attempt.return_value = decision(Code.EXPIRED)
        result = self.run_wait(deadline=100.0)
        self.assertIs(result.status, WaitStatus.DEADLINE)
        self.assertEqual(self.sleeps, [])

    def test_heartbeat_write_failure_cancels_wait_and_propagates(self):
        writer = Mock(side_effect=BrokenPipeError("gone"))
        with self.assertRaises(BrokenPipeError):
            self.run_wait(heartbeat=writer)
        writer.assert_called_once_with(SSE_KEEPALIVE)
        self.admission.cancel_waiting.assert_called_once_with(self.attempt)
        self.admission.cancel.assert_not_called()

    def test_rejected_competing_waiter_never_cancels_admitted_work(self):
        self.admission.poll_attempt.return_value = decision(Code.CONFLICT)
        result = self.run_wait()
        self.assertIs(result.status, WaitStatus.REJECTED)
        self.admission.cancel_waiting.assert_called_once_with(self.attempt)
        self.admission.cancel.assert_not_called()

    def test_invalid_pending_identity_is_rejected_without_retry(self):
        self.admission.poll_attempt.return_value = decision(Code.PENDING, object())
        with self.assertRaises(ValueError):
            self.run_wait()
        self.admission.poll_attempt.assert_called_once_with(self.attempt)
        self.admission.cancel_waiting.assert_called_once_with(self.attempt)

    def test_contradictory_admitted_decision_is_rejected_without_handoff(self):
        self.admission.poll_attempt.return_value = decision(Code.OK, object(), self.grant)
        with self.assertRaises(ValueError):
            self.run_wait()
        self.admission.poll_attempt.assert_called_once_with(self.attempt)
        self.admission.cancel_waiting.assert_called_once_with(self.attempt)
        self.admission.cancel.assert_not_called()

    def test_cancellation_reporting_failure_is_not_retried(self):
        self.gone = True
        self.admission.cancel_waiting.side_effect = RuntimeError("failed cancellation")
        with self.assertRaisesRegex(RuntimeError, "failed cancellation"):
            self.run_wait()
        self.admission.cancel_waiting.assert_called_once_with(self.attempt)

    def test_no_heartbeat_at_or_after_deadline(self):
        result = self.run_wait(deadline=11.0, heartbeat=self.writer.write)
        self.assertIs(result.status, WaitStatus.DEADLINE)
        self.assertEqual(self.writer.getvalue(), b"")


class StrictWaitTests(unittest.TestCase):
    def setUp(self):
        from terminal.serve.lifecycle import Limits, ResultCode
        from terminal.serve.lifecycle_evidence import EffectEvidence, OwnershipObservation, ProcessObservation, RecoveryEvidence, ScopeObservation
        from terminal.serve.lifecycle_transitions import LifecycleTransitions, Transition
        self.code, self.transition = ResultCode, Transition
        self.now = 10.0
        self.clock = lambda: self.now
        self.scope = lambda resource, ready=False: ScopeObservation(
            resource, resource + "-scope", ProcessObservation.READY if ready else ProcessObservation.TERMINATED,
            OwnershipObservation.OWNED if ready else OwnershipObservation.RELEASED, True)
        self.backend = Mock(side_effect=lambda e: EffectEvidence(e, True,
                            (self.scope("engine", True), self.scope("vision")) if e.kind == "spawn" else (self.scope(e.resource),)))
        self.path = LifecycleTransitions(limits=Limits(2, 4, max_ticket_receipts=2), clock=self.clock, backend=self.backend)
        owner = self.path.begin_recovery()
        seal = self.path.seal_recovery(owner)
        snapshot = self.path.snapshot()
        evidence = RecoveryEvidence(snapshot["incarnation"], seal, snapshot["engine_generation"],
                                    (self.scope("engine"), self.scope("vision")))
        self.assertIs(self.path.reconcile_unloaded(evidence, manual_hold=False).code, self.code.OK)
        self.admission = self.path.admission

    def unlock_and_load(self):
        result = self.path.transition(self.transition.UNLOCK)
        if not result.effects:
            result = self.path.transition(self.transition.LOAD)
        self.assertIs(self.path.dispatch(result).reports[-1].completion.code, self.code.OK)

    def test_exact_attempt_poll_preserves_fifo_and_capacity(self):
        first = self.admission.submit("first", 2, 30)
        second = self.admission.submit("second", 2, 30)
        self.assertIs(self.admission.submit("full", 1, 30).result.code, self.code.FULL)
        self.unlock_and_load()
        self.assertIs(self.admission.poll_attempt(second.attempt).result.code, self.code.PENDING)
        admitted = self.admission.poll_attempt(first.attempt).admitted
        self.assertEqual(admitted.attempt, first.attempt)
        self.assertIs(self.admission.poll_attempt(first.attempt).result.code, self.code.CONFLICT)
        self.assertIs(self.admission.cancel_waiting(first.attempt).code, self.code.CONFLICT)
        self.assertEqual(self.admission.pending_cancellations(), ())
        self.assertIs(self.admission.poll_attempt(second.attempt).result.code, self.code.PENDING)
        self.admission.complete(admitted, physical_finished=True, success=True)
        self.assertEqual(self.admission.poll_attempt(second.attempt).admitted.attempt, second.attempt)
        self.backend.assert_called_once()

    def test_hold_keepalive_then_unlock_and_admit_same_attempt(self):
        deadline = queue_deadline(clock=self.clock, timeout=5.0)
        pending = self.admission.submit("held", 1, deadline)
        writer = BytesIO()
        def sleep(delay):
            self.now += delay
            if self.now >= 12.5 and not self.backend.called:
                self.unlock_and_load()
        outcome = wait_for_admission(self.admission, pending.attempt, deadline=deadline,
                                     clock=self.clock, cancelled=lambda: False, wait=sleep,
                                     heartbeat=writer.write, poll_interval=0.25, heartbeat_interval=1.0)
        self.assertIs(outcome.status, WaitStatus.ADMITTED)
        self.assertEqual(outcome.decision.admitted.attempt, pending.attempt)
        self.assertEqual(writer.getvalue(), SSE_KEEPALIVE * 2)
        self.backend.assert_called_once()

    def test_held_disconnect_releases_queue_without_spawning(self):
        queued = self.admission.submit("gone", 4, 30)
        outcome = wait_for_admission(self.admission, queued.attempt, deadline=30,
                                     clock=self.clock, cancelled=lambda: True, wait=lambda _: None)
        self.assertIs(outcome.status, WaitStatus.DISCONNECTED)
        self.assertEqual(self.path.snapshot()["queued"], 0)
        self.assertEqual(self.path.snapshot()["queued_bytes"], 0)
        self.assertEqual(self.path.transition(self.transition.UNLOCK).effects, ())
        self.backend.assert_not_called()

    def test_original_deadline_remains_authoritative(self):
        pending = self.admission.submit("old", 2, 11)
        self.now = 11
        outcome = wait_for_admission(self.admission, pending.attempt, deadline=30,
                                     clock=self.clock, cancelled=lambda: False, wait=lambda _: self.fail("must not wait"))
        self.assertIs(outcome.status, WaitStatus.DEADLINE)
        self.assertEqual(self.path.snapshot()["queued"], 0)
        self.backend.assert_not_called()

    def test_competing_pollers_get_only_one_admitted_handle(self):
        queued = self.admission.submit("shared", 1, 30)
        self.unlock_and_load()
        barrier = Barrier(2, timeout=5)
        def poll():
            barrier.wait()
            return self.admission.poll_attempt(queued.attempt)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(poll) for _ in range(2)]
            results = [f.result(timeout=5) for f in futures]
        self.assertCountEqual([r.result.code for r in results], [self.code.OK, self.code.CONFLICT])
        self.assertEqual(self.path.snapshot()["in_flight"], 1)

    def test_stale_waiter_cannot_cancel_reused_correlation_id(self):
        self.unlock_and_load()
        first = self.admission.submit("same", 1, 30).admitted
        self.admission.complete(first, physical_finished=True, success=True)
        for name in ("other1", "other2"):
            other = self.admission.submit(name, 1, 30).admitted
            self.admission.complete(other, physical_finished=True, success=True)
        new = self.admission.submit("same", 1, 30).admitted
        self.assertNotEqual(first.attempt, new.attempt)
        self.assertIs(self.admission.poll_attempt(first.attempt).result.code, self.code.STALE)
        self.assertIs(self.admission.cancel_waiting(first.attempt).code, self.code.STALE)
        self.assertEqual(self.admission.pending_cancellations(), ())
        self.assertEqual(self.path.snapshot()["in_flight"], 1)

    def test_disconnect_after_grant_keeps_capacity_until_physical_evidence(self):
        queued = self.admission.submit("race", 1, 30)
        self.unlock_and_load()
        checks = iter((False, True))
        outcome = wait_for_admission(self.admission, queued.attempt, deadline=30,
                                     clock=self.clock, cancelled=lambda: next(checks), wait=lambda _: None)
        self.assertIs(outcome.status, WaitStatus.DISCONNECTED)
        self.assertEqual(self.path.snapshot()["in_flight"], 1)
        self.assertEqual(self.admission.pending_cancellations(), (queued.attempt,))
        self.admission.complete(outcome.decision.admitted, physical_finished=True, success=False, cancelled=True)
        self.assertEqual(self.path.snapshot()["in_flight"], 0)


if __name__ == "__main__":
    unittest.main()
