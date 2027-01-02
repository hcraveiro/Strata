"""One-pass batch and strict offline end-to-end transition tests."""

from dataclasses import dataclass, replace
from enum import Enum
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

from .lifecycle_transitions import LifecycleTransitions, Transition, TransitionDriver, _dispatch_reserved


class Code(Enum):
    OK = "ok"
    PENDING = "pending"
    CONFLICT = "conflict"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class Reservation:
    kind: str = "spawn"
    operation_id: str = "instance:op:1"
    generation: int = 0
    resource: str | None = None


def result(code, effects=(), operation_id="instance:op:1", follow_up_operation_id=None):
    return SimpleNamespace(code=code, effects=effects, operation_id=operation_id,
                           follow_up_operation_id=follow_up_operation_id)


def report(code, *, dispatched=True, effects=(), operation_id="instance:op:1"):
    return SimpleNamespace(dispatched=dispatched, completion=result(code, effects, operation_id))


class BatchContractTests(unittest.TestCase):
    def setUp(self):
        self.engine = Reservation(kind="teardown", resource="engine")
        self.vision = replace(self.engine, resource="vision")
        self.batch = result(Code.PENDING, (self.engine, self.vision))

    def test_empty_batch_preserves_original_result(self):
        source = result(Code.CONFLICT)
        execute = Mock()
        outcome = _dispatch_reserved(source, execute)
        self.assertIs(outcome.source, source)
        self.assertEqual(outcome.reports, ())
        self.assertEqual(outcome.unattempted, ())
        execute.assert_not_called()

    def test_two_effects_and_follow_up_are_not_automatically_replayed(self):
        follow = Reservation(operation_id="instance:op:2", generation=1)
        first = report(Code.PENDING)
        second = report(Code.OK, effects=(follow,))
        execute = Mock(side_effect=(first, second))
        outcome = _dispatch_reserved(self.batch, execute)
        self.assertIs(outcome.source, self.batch)
        self.assertEqual(outcome.reports, (first, second))
        self.assertEqual(outcome.unattempted, ())
        self.assertEqual([call.args for call in execute.call_args_list], [(self.engine,), (self.vision,)])
        self.assertEqual(outcome.reports[-1].completion.effects, (follow,))

    def test_refused_or_uncertain_first_effect_stops_batch(self):
        for first in (report(Code.CONFLICT, dispatched=False), report(Code.UNCERTAIN),
                      report(Code.OK), report(Code.PENDING, operation_id="other"),
                      SimpleNamespace(dispatched=True, completion=None)):
            with self.subTest(first=first):
                execute = Mock(return_value=first)
                outcome = _dispatch_reserved(self.batch, execute)
                self.assertEqual(outcome.reports, (first,))
                self.assertEqual(outcome.unattempted, (self.vision,))
                execute.assert_called_once_with(self.engine)

    def test_invalid_batch_rejected_before_any_dispatch(self):
        for source in (result(Code.CONFLICT, self.batch.effects),
                       result(Code.PENDING, (self.engine, self.engine)),
                       result(Code.PENDING, (self.vision, self.engine)),
                       result(Code.PENDING, (self.engine, replace(self.vision, generation=2))),
                       result(Code.PENDING, (self.engine, replace(self.vision, operation_id="other"))),
                       result(Code.PENDING, (self.engine, self.vision, self.engine)),
                       result(Code.PENDING, (Reservation(resource="engine"),))):
            with self.subTest(source=source):
                execute = Mock()
                with self.assertRaises(ValueError):
                    _dispatch_reserved(source, execute)
                execute.assert_not_called()

    def test_follow_up_reservation_uses_follow_up_operation_id(self):
        spawn = Reservation(operation_id="instance:op:2", generation=1)
        source = result(Code.OK, (spawn,), follow_up_operation_id=spawn.operation_id)
        execute = Mock(return_value=report(Code.OK, operation_id=spawn.operation_id))
        outcome = _dispatch_reserved(source, execute)
        self.assertIs(outcome.source, source)
        execute.assert_called_once_with(spawn)

    def test_backend_exception_is_not_retried_or_hidden(self):
        execute = Mock(side_effect=RuntimeError("unknown dispatch outcome"))
        with self.assertRaisesRegex(RuntimeError, "unknown dispatch outcome"):
            _dispatch_reserved(self.batch, execute)
        execute.assert_called_once_with(self.engine)


class StrictTransitionTests(unittest.TestCase):
    def setUp(self):
        from .lifecycle import Limits, ResultCode
        from .lifecycle_evidence import EffectEvidence, OwnershipObservation, ProcessObservation, ScopeObservation
        self.code = ResultCode
        self.evidence = EffectEvidence
        self.ownership = OwnershipObservation
        self.process = ProcessObservation
        self.observation = ScopeObservation
        self.now = 10.0
        self.backend = Mock(side_effect=self.observe)
        self.path = LifecycleTransitions(limits=Limits(4, 20), clock=lambda: self.now, backend=self.backend)

    def scope(self, resource, ready=False):
        return self.observation(resource, resource + "-scope", self.process.READY if ready else self.process.TERMINATED,
                                self.ownership.OWNED if ready else self.ownership.RELEASED, True)

    def observe(self, effect):
        observations = (self.scope("engine", True), self.scope("vision")) if effect.kind == "spawn" else (self.scope(effect.resource),)
        return self.evidence(effect, True, observations)

    def recovery_evidence(self):
        from .lifecycle_evidence import RecoveryEvidence
        owner = self.path.begin_recovery()
        seal = self.path.seal_recovery(owner)
        snapshot = self.path.snapshot()
        return RecoveryEvidence(snapshot["incarnation"], seal, snapshot["engine_generation"],
                                (self.scope("engine"), self.scope("vision")))

    def recover(self):
        evidence = self.recovery_evidence()
        result = self.path.reconcile_unloaded(evidence, manual_hold=False)
        self.assertIs(result.code, self.code.OK)
        return result

    def unlocked(self):
        self.recover()
        result = self.path.transition(Transition.UNLOCK)
        self.assertIs(result.code, self.code.OK)
        return result

    def loaded(self):
        self.unlocked()
        result = self.path.transition(Transition.LOAD)
        self.assertIs(result.code, self.code.PENDING)
        report = self.path.dispatch(result).reports[-1]
        self.assertIs(report.completion.code, self.code.OK)
        return result

    def test_fenced_startup_recovery_and_empty_unlock(self):
        self.assertIs(self.path.transition(Transition.UNLOCK).code, self.code.REFUSED)
        self.assertIs(self.path.transition(Transition.LOAD).code, self.code.REFUSED)
        result = self.unlocked()
        self.assertEqual(result.effects, ())
        self.assertFalse(self.path.snapshot()["manual_hold"])
        self.backend.assert_not_called()

    def test_hold_queue_cancel_expire_and_single_demand_load(self):
        self.recover()
        first = self.path.admission.submit("first", 1, 30)
        cancelled = self.path.admission.submit("cancelled", 1, 30)
        self.path.admission.submit("expired", 1, 11)
        self.assertIs(self.path.admission.cancel(cancelled.attempt).code, self.code.OK)
        self.now = 12.0
        self.path.expire()
        self.assertEqual(self.path.snapshot()["queued"], 1)
        self.assertIs(self.path.transition(Transition.LOAD).code, self.code.REFUSED)
        unlocked = self.path.transition(Transition.UNLOCK)
        self.assertEqual(len(unlocked.effects), 1)
        duplicate = self.path.transition(Transition.LOAD)
        self.assertEqual(duplicate.operation_id, unlocked.operation_id)
        self.assertEqual(duplicate.effects, ())
        self.assertIs(self.path.dispatch(unlocked).reports[-1].completion.code, self.code.OK)
        self.backend.assert_called_once_with(unlocked.effects[0])
        self.assertEqual(self.path.admission.admit_next().admitted.attempt, first.attempt)

    def test_explicit_lock_and_unload_keep_waiting_demand_parked(self):
        self.loaded()
        self.assertIs(self.path.transition(Transition.LOCK).code, self.code.OK)
        waiting = self.path.admission.submit("waiting", 1, 30)
        self.assertIsNone(waiting.admitted)
        self.assertIs(self.path.admission.admit_next().result.code, self.code.REFUSED)
        unload = self.path.transition(Transition.UNLOAD)
        reports = self.path.dispatch(unload).reports
        self.assertIs(reports[-1].completion.code, self.code.OK)
        self.assertEqual(reports[-1].completion.effects, ())
        self.assertTrue(self.path.snapshot()["manual_hold"])
        self.assertEqual(self.path.snapshot()["queued"], 1)
        unlocked = self.path.transition(Transition.UNLOCK)
        self.assertEqual(len(unlocked.effects), 1)
        self.assertIs(self.path.dispatch(unlocked).reports[0].completion.code, self.code.OK)
        self.assertEqual(self.path.admission.admit_next().admitted.attempt, waiting.attempt)

    def test_failed_spawn_requires_recovery_without_replaying_demand(self):
        self.unlocked()
        waiting = self.path.admission.submit("waiting", 1, 30)
        self.backend.side_effect = lambda e: self.evidence(e, False, (self.scope("engine"), self.scope("vision")))
        report = self.path.dispatch(waiting.result).reports[0]
        self.assertIs(report.completion.code, self.code.FAILED)
        self.assertIs(self.path.transition(Transition.LOAD).code, self.code.REFUSED)
        self.assertFalse(self.path.dispatch(waiting.result).reports[0].dispatched)
        self.assertEqual(self.path.snapshot()["queued"], 1)
        self.backend.assert_called_once_with(waiting.result.effects[0])

    def test_recovery_requires_terminal_ticket_evidence_and_blocks_drain(self):
        from .lifecycle import TerminalTicketEvidence, TicketState
        self.loaded()
        live = self.path.admission.submit("live", 1, 30).admitted
        combined = self.path.transition(Transition.LOCK_DRAIN_UNLOAD)
        evidence = self.recovery_evidence()
        self.assertIs(self.path.drain_progress(combined.operation_id).code, self.code.REFUSED)
        self.assertIs(self.path.reconcile_unloaded(evidence, manual_hold=False).code, self.code.REFUSED)
        self.assertEqual(self.path.snapshot()["in_flight"], 1)
        terminal = TerminalTicketEvidence(live.attempt.ticket_id, live.attempt.execution_id, live.generation,
                                          TicketState.CANCELLED, True)
        self.assertIs(self.path.reconcile_unloaded(evidence, manual_hold=False,
                                                   terminal_tickets=(terminal,)).code, self.code.OK)
        self.assertTrue(self.path.snapshot()["manual_hold"])
        self.assertEqual(self.path.snapshot()["in_flight"], 0)
        self.backend.assert_called_once()

    def test_duplicate_effect_cannot_dispatch_again(self):
        reservation = self.loaded()
        report = self.path.dispatch(reservation).reports[0]
        self.assertFalse(report.dispatched)
        self.backend.assert_called_once_with(reservation.effects[0])

    def test_combined_drain_waits_for_exact_admitted_completion(self):
        from .lifecycle import ResourceState
        self.loaded()
        admitted = self.path.admission.submit("live", 1, 30).admitted
        combined = self.path.transition(Transition.LOCK_DRAIN_UNLOAD)
        self.assertIs(combined.code, self.code.PENDING)
        self.assertEqual(combined.effects, ())
        self.assertIs(self.path.drain_progress("old:op:1").code, self.code.STALE)
        self.assertIs(self.path.admission.cancel(admitted.attempt).code, self.code.PENDING)
        self.assertEqual(self.path.admission.pending_cancellations(), (admitted.attempt,))
        waiting = self.path.drain_progress(combined.operation_id)
        self.assertIs(waiting.code, self.code.PENDING)
        self.assertEqual(waiting.effects, ())
        self.assertEqual(self.path.snapshot()["in_flight"], 1)
        self.path.admission.complete(admitted, physical_finished=True, success=False, cancelled=True)
        reservation = self.path.drain_progress(combined.operation_id)
        self.assertEqual(len(reservation.effects), 2)
        reports = self.path.dispatch(reservation).reports
        self.assertEqual([r.completion.code for r in reports], [self.code.PENDING, self.code.OK])
        self.assertIs(self.path.snapshot()["resource"], ResourceState.NOT_OWNED)
        self.assertTrue(self.path.snapshot()["manual_hold"])
        self.assertEqual(self.path.operation_result(combined.operation_id).operation_id, combined.operation_id)

    def test_drain_timeout_retains_hold_and_admitted_capacity(self):
        self.loaded()
        live = self.path.admission.submit("live", 1, 11).admitted
        combined = self.path.transition(Transition.LOCK_DRAIN_UNLOAD)
        self.now = 12.0
        self.path.expire()
        self.assertEqual(self.path.admission.pending_cancellations(), (live.attempt,))
        self.assertIs(self.path.timeout(combined.operation_id).code, self.code.FAILED)
        self.assertTrue(self.path.snapshot()["manual_hold"])
        self.assertEqual(self.path.snapshot()["in_flight"], 1)
        self.assertIs(self.path.drain_progress(combined.operation_id).code, self.code.STALE)
        self.assertEqual(self.backend.call_count, 1)

    def test_unload_follow_up_is_separate_operation(self):
        self.loaded()
        live = self.path.admission.submit("live", 1, 30).admitted
        waiting = self.path.admission.submit("waiting", 1, 30)
        self.path.admission.complete(live, physical_finished=True, success=True)
        unload = self.path.transition(Transition.UNLOAD)
        dispatched = self.path.dispatch(unload)
        final = dispatched.reports[-1].completion
        self.assertIs(final.code, self.code.OK)
        self.assertEqual(final.operation_id, unload.operation_id)
        self.assertNotEqual(final.follow_up_operation_id, final.operation_id)
        self.assertEqual(len(final.effects), 1)
        self.assertEqual(self.backend.call_count, 3)
        self.assertIs(self.path.dispatch(final).reports[0].completion.code, self.code.OK)
        self.assertEqual(self.path.admission.admit_next().admitted.attempt, waiting.attempt)

    def make_driver(self):
        driver = TransitionDriver(self.path)
        self.addCleanup(lambda: self.assertTrue(driver.close(3)))
        return driver

    def test_driver_coalesces_owned_batch_and_dispatches_once(self):
        self.unlocked()
        entered, release = threading.Event(), threading.Event()
        driver = self.make_driver()
        self.addCleanup(release.set)
        def backend(effect):
            entered.set()
            if not release.wait(3):
                raise TimeoutError("test release")
            return self.observe(effect)
        self.backend.side_effect = backend
        reservation = self.path.transition(Transition.LOAD)
        driver.offer(reservation)
        try:
            self.assertTrue(entered.wait(2))
            driver.offer(reservation)
            self.assertEqual(driver.snapshot()["active"], reservation.operation_id)
            self.assertIsNone(driver.snapshot()["pending"])
        finally:
            release.set()
        self.assertTrue(driver.wait_idle(3))
        self.assertIsNone(driver.snapshot()["failure"])
        self.assertIs(driver.snapshot()["last"].reports[-1].completion.code, self.code.OK)
        self.backend.assert_called_once_with(reservation.effects[0])

    def test_driver_close_timeout_keeps_worker_and_fences_active_operation(self):
        from .lifecycle import ResourceState
        self.unlocked()
        entered, release = threading.Event(), threading.Event()
        driver = self.make_driver()
        self.addCleanup(release.set)
        def backend(effect):
            entered.set()
            if not release.wait(3):
                raise TimeoutError("test release")
            return self.observe(effect)
        self.backend.side_effect = backend
        reservation = self.path.transition(Transition.LOAD)
        driver.offer(reservation)
        try:
            self.assertTrue(entered.wait(2))
            self.assertFalse(driver.close(0))
            self.assertTrue(driver.snapshot()["alive"])
            self.assertTrue(driver.snapshot()["closed"])
            self.assertEqual(driver.snapshot()["active"], reservation.operation_id)
            self.assertIs(self.path.snapshot()["resource"], ResourceState.UNKNOWN)
            self.assertEqual(self.path.snapshot()["active_invocations"], 1)
        finally:
            release.set()
        self.assertTrue(driver.close(3))
        self.assertFalse(driver.snapshot()["alive"])
        self.assertIs(self.path.snapshot()["resource"], ResourceState.UNKNOWN)
        self.backend.assert_called_once()

    def test_driver_closed_intake_times_out_unissued_reservation(self):
        self.unlocked()
        driver = self.make_driver()
        self.assertTrue(driver.close(2))
        reservation = self.path.transition(Transition.LOAD)
        with self.assertRaises(RuntimeError):
            driver.offer(reservation)
        self.assertIs(self.path.operation_result(reservation.operation_id).code, self.code.FAILED)
        self.backend.assert_not_called()

    def test_driver_mailbox_full_times_out_rejected_operation(self):
        self.unlocked()
        driver = self.make_driver()
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        dispatch = self.path.dispatch
        def delayed(result):
            entered.set()
            if not release.wait(3):
                raise TimeoutError("test release")
            return dispatch(result)
        with patch.object(self.path, "dispatch", side_effect=delayed):
            first = self.path.transition(Transition.LOAD)
            driver.offer(first)
            try:
                self.assertTrue(entered.wait(2))
                self.assertIs(self.path.timeout(first.operation_id).code, self.code.FAILED)
                second = self.path.transition(Transition.LOAD)
                driver.offer(second)
                self.assertEqual(driver.snapshot()["pending"], second.operation_id)
                self.assertIs(self.path.timeout(second.operation_id).code, self.code.FAILED)
                third = self.path.transition(Transition.LOAD)
                with self.assertRaises(RuntimeError):
                    driver.offer(third)
                self.assertIs(self.path.operation_result(third.operation_id).code, self.code.FAILED)
                self.assertEqual(driver.snapshot()["pending"], second.operation_id)
            finally:
                release.set()
            self.assertTrue(driver.wait_idle(3))
        self.assertIsNone(driver.snapshot()["failure"])
        self.backend.assert_not_called()

    def test_driver_close_cancels_pending_before_authorization(self):
        self.unlocked()
        driver = self.make_driver()
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        dispatch = self.path.dispatch
        def delayed(result):
            entered.set()
            if not release.wait(3):
                raise TimeoutError("test release")
            return dispatch(result)
        with patch.object(self.path, "dispatch", side_effect=delayed):
            first = self.path.transition(Transition.LOAD)
            driver.offer(first)
            try:
                self.assertTrue(entered.wait(2))
                self.assertIs(self.path.timeout(first.operation_id).code, self.code.FAILED)
                second = self.path.transition(Transition.LOAD)
                driver.offer(second)
                self.assertFalse(driver.close(0))
                self.assertIsNone(driver.snapshot()["pending"])
                self.assertIs(self.path.operation_result(second.operation_id).code, self.code.FAILED)
            finally:
                release.set()
            self.assertTrue(driver.close(3))
        self.assertFalse(driver.snapshot()["alive"])
        self.backend.assert_not_called()

    def test_driver_backend_exception_closes_intake_without_replay(self):
        from .lifecycle import ResourceState
        self.unlocked()
        driver = self.make_driver()
        self.backend.side_effect = RuntimeError("fixture error")
        reservation = self.path.transition(Transition.LOAD)
        driver.offer(reservation)
        self.assertTrue(driver.wait_idle(3))
        self.assertTrue(driver.close(3))
        self.assertEqual(driver.snapshot()["failure"], "RuntimeError")
        self.assertIs(self.path.snapshot()["resource"], ResourceState.UNKNOWN)
        self.backend.assert_called_once_with(reservation.effects[0])

    def test_driver_consumes_explicit_unload_follow_up(self):
        self.loaded()
        live = self.path.admission.submit("live", 1, 30).admitted
        waiting = self.path.admission.submit("waiting", 1, 30)
        self.path.admission.complete(live, physical_finished=True, success=True)
        driver = self.make_driver()
        unload = self.path.transition(Transition.UNLOAD)
        driver.offer(unload)
        self.assertTrue(driver.wait_idle(3))
        self.assertIsNone(driver.snapshot()["failure"])
        self.assertEqual(self.backend.call_count, 4)
        self.assertEqual([c.args[0].kind for c in self.backend.call_args_list],
                         ["spawn", "teardown", "teardown", "spawn"])
        self.assertEqual(self.path.admission.admit_next().admitted.attempt, waiting.attempt)

    def test_partial_teardown_fences_and_stops_before_second_effect(self):
        from .lifecycle import ResourceState
        self.loaded()
        self.backend.side_effect = lambda e: self.evidence(e, True, (replace(self.scope(e.resource), complete_scope=False),))
        unload = self.path.transition(Transition.LOCK_DRAIN_UNLOAD)
        report = self.path.dispatch(unload)
        self.assertEqual(len(report.reports), 1)
        self.assertEqual(report.unattempted, (unload.effects[1],))
        self.assertIs(report.reports[0].completion.code, self.code.UNCERTAIN)
        self.assertIs(self.path.snapshot()["resource"], ResourceState.UNKNOWN)
        self.assertFalse(self.path.dispatch_effect(report.unattempted[0]).dispatched)
        self.assertIs(self.path.transition(Transition.UNLOCK).code, self.code.REFUSED)
        self.recover()
        self.assertTrue(self.path.snapshot()["manual_hold"])

    def test_timeout_before_authorization_and_late_completion_no_replay(self):
        self.unlocked()
        first = self.path.transition(Transition.LOAD)
        self.assertIs(self.path.timeout(first.operation_id).code, self.code.FAILED)
        self.assertFalse(self.path.dispatch(first).reports[0].dispatched)
        self.backend.assert_not_called()
        second = self.path.transition(Transition.LOAD)
        def late(effect):
            self.assertIs(self.path.timeout(effect.operation_id).code, self.code.UNCERTAIN)
            return self.observe(effect)
        self.backend.side_effect = late
        report = self.path.dispatch(second).reports[0]
        self.assertTrue(report.dispatched)
        self.assertIn(report.completion.code, (self.code.STALE, self.code.UNCERTAIN))
        self.assertFalse(self.path.dispatch(second).reports[0].dispatched)
        self.backend.assert_called_once_with(second.effects[0])
        self.assertIs(self.path.transition(Transition.UNLOCK).code, self.code.REFUSED)

    def test_recovery_seal_cannot_be_reused_and_fences_control_demand(self):
        from .lifecycle import Fence
        evidence = self.recovery_evidence()
        self.assertIs(self.path.reconcile_unloaded(evidence, manual_hold=False).code, self.code.OK)
        self.assertIs(self.path.reconcile_unloaded(evidence, manual_hold=False).code, self.code.REFUSED)
        self.path.set_fences(Fence(thermal_ok=False))
        self.path.admission.submit("wait", 1, 30)
        self.assertEqual(self.path.transition(Transition.UNLOCK).effects, ())
        self.assertEqual(self.path.transition(Transition.LOAD).effects, ())
        result = self.path.set_fences(Fence())
        self.assertEqual(len(result.effects), 1)
        self.assertIs(self.path.dispatch(result).reports[0].completion.code, self.code.OK)


class NativeProtocolFixtureTests(unittest.TestCase):
    # Reuse the already-qualified strict coordinator and evidence setup, not
    # the tests themselves. All physical observations in this fixture are fake.
    setUp = StrictTransitionTests.setUp
    scope = StrictTransitionTests.scope
    observe = StrictTransitionTests.observe
    recovery_evidence = StrictTransitionTests.recovery_evidence
    recover = StrictTransitionTests.recover
    unlocked = StrictTransitionTests.unlocked
    loaded = StrictTransitionTests.loaded

    def exchange(self, gen_lines, stop_lines=(), *, admitted=None):
        from .lifecycle_protocol import ScriptedProtocolExchange
        if admitted is None:
            self.loaded()
            admitted = self.path.admission.submit("wire", 1, 30).admitted
        self.assertIsNotNone(admitted)
        return ScriptedProtocolExchange(self.path, admitted, ids=(1, 2, 3), max_new=8,
                                        gen_lines=gen_lines, stop_lines=stop_lines)

    def assert_terminal(self, exchange, outcome, *, finish, stopped=False):
        self.assertIsNone(outcome.error)
        self.assertIs(outcome.report.code, self.code.OK)
        self.assertEqual(outcome.done.admitted, exchange.admitted)
        self.assertEqual(outcome.done.engine_generation, exchange.admitted.generation)
        self.assertEqual(outcome.done.finish, finish)
        self.assertIs(outcome.done.stop_flushed, stopped)
        self.assertEqual(self.path.snapshot()["active_tickets"], 0)
        self.assertEqual(self.path.snapshot()["in_flight"], 0)
        self.assertEqual(exchange.commands, ("GEN 8 1,2,3\n", "STOP\n") if stopped
                         else ("GEN 8 1,2,3\n",))

    def assert_uncertain(self, outcome):
        from .lifecycle import ResourceState
        self.assertIsNotNone(outcome.error)
        self.assertIsNone(outcome.done)
        self.assertIs(outcome.report.code, self.code.UNCERTAIN)
        self.assertEqual(self.path.snapshot()["active_tickets"], 1)
        self.assertEqual(self.path.snapshot()["in_flight"], 1)
        self.assertIs(self.path.snapshot()["resource"], ResourceState.UNKNOWN)

    def test_native_reader_gen_and_done_exact_fixture(self):
        exchange = self.exchange(("PP 3 3", "T 7", "T 8", "DONE 2 3 1.0 2.0 stop"))
        outcome = exchange.run(30)
        self.assert_terminal(exchange, outcome, finish="stop")
        self.assertEqual(outcome.tokens, (7, 8))
        self.assertEqual(outcome.done.generated, 2)
        self.assertEqual(outcome.done.prompt_tokens, 3)

    def test_extended_done_uses_existing_parser(self):
        exchange = self.exchange(("T 9", "DONE 1 3 0.5 2.0 length 1 2 2 4 5 6 7 0.5 1 0"))
        outcome = exchange.run(30)
        self.assert_terminal(exchange, outcome, finish="length")
        self.assertEqual(exchange.engine.last["reused"], 2)
        self.assertEqual(exchange.engine.last["drafts_accepted"], 1)
        self.assertEqual(exchange.engine.last["file_mb"], 0.5)

    def test_stop_drains_remaining_tokens_before_exact_done(self):
        exchange = self.exchange(("T 7", "T 8"), ("DONE 2 3 1.0 2.0 stopped",))
        outcome = exchange.run(30, stop_after=1)
        self.assert_terminal(exchange, outcome, finish="cancel", stopped=True)
        self.assertEqual(outcome.tokens, (7,))
        self.assertEqual(outcome.done.generated, 2)

    def test_coordinator_cancel_targets_exact_in_flight_exchange(self):
        exchange = self.exchange(("T 7",), ("DONE 1 3 1.0 2.0 cancel",))
        def cancel(_):
            self.assertIs(self.path.admission.cancel(exchange.admitted.attempt).code, self.code.PENDING)
            self.assertEqual(self.path.snapshot()["in_flight"], 1)
        outcome = exchange.run(30, on_token=cancel)
        self.assert_terminal(exchange, outcome, finish="cancel", stopped=True)

    def test_claim_refusal_on_hold_does_not_send_or_complete(self):
        from .lifecycle_protocol import ProtocolUncertain
        exchange = self.exchange(("DONE 0 3 1.0 2.0 stop",))
        self.path.transition(Transition.LOCK)
        with self.assertRaisesRegex(ProtocolUncertain, "invocation refused"):
            exchange.run(30)
        self.assertEqual(exchange.commands, ())
        self.assertEqual(self.path.snapshot()["in_flight"], 1)

    def test_wrong_generation_and_duplicate_claim_do_not_touch_wire(self):
        from .lifecycle_adapter import AdmittedAttempt
        from .lifecycle_protocol import ProtocolUncertain
        exchange = self.exchange(("T 7", "DONE 1 3 1.0 2.0 stop"))
        admitted = exchange.admitted
        wrong = self.exchange((), admitted=AdmittedAttempt(admitted.attempt, admitted.generation + 1))
        with self.assertRaisesRegex(ProtocolUncertain, "invocation refused"):
            wrong.run(30)
        self.assertEqual(wrong.commands, ())
        self.assertIs(self.path.admission.claim_inference(admitted).code, self.code.OK)
        with self.assertRaisesRegex(ProtocolUncertain, "invocation refused"):
            exchange.run(30)
        self.assertEqual(exchange.commands, ())
        self.assertEqual(self.path.snapshot()["in_flight"], 1)

    def test_successful_exchange_cannot_be_replayed(self):
        from .lifecycle_protocol import ProtocolUncertain
        exchange = self.exchange(("T 7", "DONE 1 3 1.0 2.0 stop"))
        self.assert_terminal(exchange, exchange.run(30), finish="stop")
        with self.assertRaisesRegex(ProtocolUncertain, "one-use"):
            exchange.run(30)
        self.assertEqual(exchange.commands, ("GEN 8 1,2,3\n",))

    def test_stale_output_before_gen_is_not_attributed_to_request(self):
        exchange = self.exchange(("T 7", "DONE 1 3 1.0 2.0 stop"))
        exchange._lines.put_nowait("DONE 0 3 1.0 2.0 stop")
        self.assert_uncertain(exchange.run(30))
        self.assertEqual(exchange.commands, ())

    def test_eof_during_stop_drain_is_not_done(self):
        exchange = self.exchange(("T 7",), (None,))
        outcome = exchange.run(30, stop_after=1)
        self.assert_uncertain(outcome)
        self.assertEqual(exchange.commands, ("GEN 8 1,2,3\n", "STOP\n"))

    def test_err_followed_by_done_does_not_certify_completion(self):
        exchange = self.exchange(("T 7", "ERR context_memory", "DONE 1 3 1.0 2.0 stop"))
        self.assert_uncertain(exchange.run(30))

    def test_inconsistent_done_counts_do_not_release_capacity(self):
        exchange = self.exchange(("T 7", "DONE 2 3 1.0 2.0 stop"))
        self.assert_uncertain(exchange.run(30))

    def test_malformed_done_does_not_release_capacity(self):
        exchange = self.exchange(("T 7", "DONE 1 3 NaN 2.0 stop"))
        self.assert_uncertain(exchange.run(30))

    def test_duplicate_done_taints_single_use_channel(self):
        exchange = self.exchange(("T 7", "DONE 1 3 1.0 2.0 stop", "DONE 1 3 1.0 2.0 stop"))
        self.assert_uncertain(exchange.run(30))
        self.assertEqual(exchange.commands, ("GEN 8 1,2,3\n",))

    def test_generation_change_cannot_stop_successor_or_accept_old_done(self):
        import queue
        exchange = self.exchange(("T 7", "DONE 1 3 1.0 2.0 stop"))
        successor = SimpleNamespace(stdin=Mock())
        def replace(_):
            exchange.engine.gen += 1
            exchange.engine.proc = successor
            exchange.engine.lines = queue.Queue()
            exchange.engine.lines.put_nowait("DONE 0 3 1.0 2.0 stop")
        outcome = exchange.run(30, stop_after=1, on_token=replace)
        self.assert_uncertain(outcome)
        successor.stdin.write.assert_not_called()
        successor.stdin.flush.assert_not_called()
        self.assertEqual(exchange.commands, ("GEN 8 1,2,3\n",))
        self.assertEqual(exchange.engine.lines.qsize(), 1)

    def test_gen_flush_failure_is_uncertain_not_replayed(self):
        exchange = self.exchange(("T 7", "DONE 1 3 1.0 2.0 stop"))
        with patch.object(exchange, "_flush", side_effect=OSError("fixture broken pipe")):
            # The original generator's failure reporter may inspect the
            # process's exit code. The fixture still has no native process.
            with patch.object(exchange.engine, "_engine_died", return_value=RuntimeError("fixture")):
                self.assert_uncertain(exchange.run(30))
        self.assertEqual(exchange.commands, ("GEN 8 1,2,3\n",))

    def test_absolute_request_deadline_fences_without_late_done(self):
        exchange = self.exchange(("T 7", "DONE 1 3 1.0 2.0 stop"))
        def expire(_):
            self.now = 30.0
        self.assert_uncertain(exchange.run(30, on_token=expire))
        self.assertEqual(exchange.commands, ("GEN 8 1,2,3\n",))

    def test_missing_done_has_bounded_stop_drain(self):
        exchange = self.exchange(("T 7",))
        self.assert_uncertain(exchange.run(30, timeout=1.0, stop_after=1))
        self.assertEqual(exchange.commands, ("GEN 8 1,2,3\n", "STOP\n"))


class OwnedPipeFixtureTests(unittest.TestCase):
    # The coordinator's engine lifecycle observations remain simulated.
    # Only the fixed direct child and its OS pipes are real in these tests.
    setUp = StrictTransitionTests.setUp
    scope = StrictTransitionTests.scope
    observe = StrictTransitionTests.observe
    recovery_evidence = StrictTransitionTests.recovery_evidence
    recover = StrictTransitionTests.recover
    unlocked = StrictTransitionTests.unlocked
    loaded = StrictTransitionTests.loaded
    assert_terminal = NativeProtocolFixtureTests.assert_terminal
    assert_uncertain = NativeProtocolFixtureTests.assert_uncertain

    def exchange(self, gen_lines, stop_lines=(), *, mode="normal", ids=(1, 2, 3)):
        from .lifecycle_pipe_fixture import OwnedPipeExchange
        self.loaded()
        admitted = self.path.admission.submit("pipe", 1, 30).admitted
        self.assertIsNotNone(admitted)
        exchange = OwnedPipeExchange(self.path, admitted, ids=ids, max_new=8,
                                     gen_lines=gen_lines, stop_lines=stop_lines, mode=mode)
        self.addCleanup(exchange.close)
        return exchange

    def assert_reaped(self, exchange, *, forced=False, returncode=None):
        info = exchange.snapshot()
        self.assertIsNotNone(info["pid"])
        self.assertTrue(info["reaped"])
        self.assertTrue(info["cleaned"])
        self.assertIs(info["forced"], forced)
        self.assertFalse(info["reader_alive"])
        self.assertFalse(info["writer_alive"])
        self.assertIsNotNone(info["returncode"])
        self.assertEqual(exchange._child.poll(), info["returncode"])
        self.assertTrue(exchange._stdin.closed)
        self.assertTrue(exchange._stdout.closed)
        if returncode is not None:
            self.assertEqual(info["returncode"], returncode)
        exchange.close()

    def test_real_pipes_done_eof_and_exact_child_reaped_before_report(self):
        exchange = self.exchange(("PP 3 3", "T 7", "T 8", "DONE 2 3 1.0 2.0 stop"))
        complete = self.path.admission.complete
        def verify_before_report(*args, **kwargs):
            self.assert_reaped_state(exchange)
            return complete(*args, **kwargs)
        with patch.object(self.path.admission, "complete", side_effect=verify_before_report):
            outcome = exchange.run(30, timeout=5.0)
        self.assert_terminal(exchange, outcome, finish="stop")
        self.assertEqual(outcome.tokens, (7, 8))
        self.assertTrue(exchange.snapshot()["eof"])
        self.assert_reaped(exchange, returncode=0)
        from .lifecycle_protocol import ProtocolUncertain
        with self.assertRaisesRegex(ProtocolUncertain, "one-use"):
            exchange.run(30)
        self.assertEqual(exchange.commands, ("GEN 8 1,2,3\n",))

    def assert_reaped_state(self, exchange):
        # This assertion runs inside the exchange owner; do not call close().
        info = exchange.snapshot()
        self.assertTrue(info["reaped"])
        self.assertTrue(info["cleaned"])
        self.assertTrue(info["eof"])
        self.assertFalse(info["reader_alive"])
        self.assertFalse(info["writer_alive"])
        self.assertEqual(info["returncode"], 0)

    def test_real_stop_is_flushed_and_child_exits_after_drain(self):
        exchange = self.exchange(("T 7", "T 8"), ("DONE 2 3 1.0 2.0 stopped",))
        outcome = exchange.run(30, timeout=5.0, stop_after=1)
        self.assert_terminal(exchange, outcome, finish="cancel", stopped=True)
        self.assertEqual(outcome.tokens, (7,))
        self.assertEqual(outcome.done.generated, 2)
        self.assert_reaped(exchange, returncode=0)

    def test_real_pipe_eof_without_done_retains_uncertainty(self):
        exchange = self.exchange(("T 7",), (None,))
        outcome = exchange.run(30, timeout=5.0, stop_after=1)
        self.assert_uncertain(outcome)
        self.assertEqual(exchange.commands, ("GEN 8 1,2,3\n", "STOP\n"))
        # EOF can be observed just before the process actually exits;
        # cleanup may legitimately kill that still-owned child.
        self.assert_reaped(exchange, forced=exchange.snapshot()["forced"])

    def test_done_then_nonzero_child_exit_retains_uncertainty(self):
        exchange = self.exchange(("T 7", "DONE 1 3 1.0 2.0 stop"), mode="bad_exit")
        self.assert_uncertain(exchange.run(30, timeout=5.0))
        self.assert_reaped(exchange, returncode=4)

    def test_done_then_trailing_pipe_data_retains_uncertainty(self):
        exchange = self.exchange(("T 7", "DONE 1 3 1.0 2.0 stop", "T 8"))
        self.assert_uncertain(exchange.run(30, timeout=5.0))
        self.assert_reaped(exchange, returncode=0)

    def test_done_without_child_exit_is_not_terminal_evidence(self):
        exchange = self.exchange(("T 7", "DONE 1 3 1.0 2.0 stop"), mode="stall")
        self.assert_uncertain(exchange.run(30, timeout=2.0))
        self.assert_reaped(exchange, forced=True)
        self.assertNotEqual(exchange.snapshot()["returncode"], 0)

    def test_unresponsive_stdin_has_bounded_cleanup(self):
        # Large enough to exercise pipe backpressure on small OS buffers.
        # If the OS accepts all bytes, the bounded read still expires.
        exchange = self.exchange((), mode="no_read", ids=(999,) * 4096)
        self.assert_uncertain(exchange.run(30, timeout=2.0))
        self.assertEqual(len(exchange.commands), 1)
        self.assert_reaped(exchange, forced=True)

    def test_replaced_engine_facade_cannot_redirect_stop(self):
        exchange = self.exchange(("T 7",), ("DONE 1 3 1.0 2.0 stopped",))
        successor = SimpleNamespace(stdin=Mock())
        def replace(_):
            exchange.engine.proc = successor
            exchange.engine.gen += 1
        self.assert_uncertain(exchange.run(30, timeout=5.0, stop_after=1, on_token=replace))
        successor.stdin.write.assert_not_called()
        successor.stdin.flush.assert_not_called()
        self.assertEqual(exchange.commands, ("GEN 8 1,2,3\n",))
        self.assert_reaped(exchange, forced=True)

    def test_deadline_during_spawn_never_writes_gen(self):
        import subprocess
        from .lifecycle_pipe_fixture import OwnedPipeExchange
        self.loaded()
        admitted = self.path.admission.submit("spawn-deadline", 1, 30).admitted
        exchange = OwnedPipeExchange(self.path, admitted, ids=(1, 2, 3), max_new=8,
                                     gen_lines=("T 7", "DONE 1 3 1.0 2.0 stop"))
        self.addCleanup(exchange.close)
        real_popen = subprocess.Popen
        def expire_during_spawn(*args, **kwargs):
            child = real_popen(*args, **kwargs)
            self.now = 30.0
            return child
        with patch("serve.lifecycle_pipe_fixture.subprocess.Popen", side_effect=expire_during_spawn):
            outcome = exchange.run(30, timeout=5.0)
        self.assert_uncertain(outcome)
        self.assertEqual(exchange.commands, ("GEN 8 1,2,3\n",))
        info = exchange.snapshot()
        self.assertTrue(info["forced"])
        self.assertTrue(info["reaped"])
        self.assertTrue(info["cleaned"])
        self.assertIsNone(exchange._reader)
        self.assertIsNone(exchange._writer)

    def test_claim_refusal_does_not_spawn_fixture_child(self):
        from .lifecycle_protocol import ProtocolUncertain
        exchange = self.exchange(("DONE 0 3 1.0 2.0 stop",))
        self.path.transition(Transition.LOCK)
        with patch("serve.lifecycle_pipe_fixture.subprocess.Popen") as spawn:
            with self.assertRaisesRegex(ProtocolUncertain, "invocation refused"):
                exchange.run(30, timeout=5.0)
            spawn.assert_not_called()
        self.assertEqual(exchange.commands, ())
        self.assertIsNone(exchange.snapshot()["pid"])
        self.assertTrue(exchange.snapshot()["cleaned"])
        self.assertEqual(self.path.snapshot()["in_flight"], 1)


class PrivateJobOwnershipTests(unittest.TestCase):
    """Portable contract tests; the real Windows job is tested in test_winjob."""

    def setUp(self):
        from . import winjob
        from unittest.mock import patch
        import time
        self.winjob = winjob
        self.deadline = time.monotonic() + 60
        self.active = 0
        self.events = []
        self.root = SimpleNamespace(pid=123, poll=Mock(return_value=None), kill=Mock())
        def wait(timeout=None):
            self.root.poll.return_value = -1
            return -1
        self.root.wait = Mock(side_effect=wait)

        def spawn(*args, **kw):
            self.events.append("spawn")
            self.assertTrue(kw["creationflags"] & winjob.CREATE_SUSPENDED)
            self.assertTrue(kw["close_fds"])
            return self.root

        def assign(job, root):
            self.assertEqual(job, 777)
            self.assertIs(root, self.root)
            self.events.append("assign")
            self.active = 1

        def resume(pid):
            self.assertEqual(pid, self.root.pid)
            self.events.append("resume")
            return True

        def terminate(job):
            self.assertEqual(job, 777)
            self.active = 0

        self.spawn = Mock(side_effect=spawn)
        self.make = Mock(return_value=777)
        self.count = Mock(side_effect=lambda job: self.active)
        self.assign = Mock(side_effect=assign)
        self.resume = Mock(side_effect=resume)
        self.terminate = Mock(side_effect=terminate)
        self.close_handle = Mock()
        mocks = patch.multiple(winjob, create=True, _WINDOWS=True, _make_job=self.make,
                               _active_processes=self.count, _assign_owned=self.assign,
                               _resume=self.resume, _terminate_owned=self.terminate,
                               _close_owned=self.close_handle)
        mocks.start()
        self.addCleanup(mocks.stop)
        proc = patch.object(winjob.subprocess, "Popen", self.spawn)
        proc.start()
        self.addCleanup(proc.stop)

    def test_strict_scope_assigns_before_resume_and_is_one_use(self):
        scope = self.winjob.OwnedJob("engine")
        self.assertIs(scope.start(["fixture"], deadline=self.deadline), self.root)
        self.assertEqual(self.events, ["spawn", "assign", "resume"])
        info = scope.snapshot()
        self.assertTrue(info.assigned and info.resumed)
        self.assertEqual(info.active_processes, 1)
        self.assertEqual(info.root_pid, self.root.pid)
        with self.assertRaisesRegex(RuntimeError, "one-use"):
            scope.start(["fixture"], deadline=self.deadline)
        with self.assertRaisesRegex(RuntimeError, "nonempty"):
            scope.close()
        self.close_handle.assert_not_called()
        info = scope.terminate_and_wait()
        self.assertEqual(info.active_processes, 0)
        self.assertEqual(info.root_exit_code, -1)
        self.terminate.assert_called_once_with(777)
        self.root.kill.assert_not_called()
        scope.close()
        scope.close()
        self.close_handle.assert_called_once_with(777)
        self.assertTrue(scope.snapshot().closed)
        self.assertIsNone(scope.snapshot().active_processes)
        self.spawn.assert_called_once()

    def test_assignment_failure_never_resumes_suspended_root(self):
        scope = self.winjob.OwnedJob("vision")
        self.assign.side_effect = OSError("assignment refused")
        with self.assertRaisesRegex(OSError, "assignment refused"):
            scope.start(["fixture"], deadline=self.deadline)
        self.resume.assert_not_called()
        self.root.kill.assert_called_once()
        info = scope.snapshot()
        self.assertFalse(info.assigned or info.resumed)
        self.assertEqual(info.root_exit_code, -1)
        self.assertEqual(info.active_processes, 0)
        scope.close()

    def test_expired_spawn_never_assigns_or_resumes_root(self):
        scope = self.winjob.OwnedJob("engine")
        now = [0.0]
        spawn = self.spawn.side_effect
        def delayed(*args, **kw):
            root = spawn(*args, **kw)
            now[0] = 2.0
            return root
        self.spawn.side_effect = delayed
        with patch.object(self.winjob.time, "monotonic", side_effect=lambda: now[0]):
            with self.assertRaisesRegex(TimeoutError, "start deadline"):
                scope.start(["fixture"], deadline=1.0)
        self.assign.assert_not_called()
        self.resume.assert_not_called()
        self.root.kill.assert_called_once()
        self.assertEqual(scope.snapshot().active_processes, 0)
        scope.close()

    def test_resume_failure_terminates_only_private_job(self):
        scope = self.winjob.OwnedJob("engine")
        self.resume.side_effect = None
        self.resume.return_value = False
        with self.assertRaisesRegex(OSError, "cannot resume"):
            scope.start(["fixture"], deadline=self.deadline)
        self.terminate.assert_called_once_with(777)
        self.root.kill.assert_not_called()
        self.assertTrue(scope.snapshot().assigned)
        self.assertFalse(scope.snapshot().resumed)
        scope.close()

    def test_root_exit_is_not_empty_descendant_scope(self):
        scope = self.winjob.OwnedJob("engine")
        scope.start(["fixture"], deadline=self.deadline)
        self.root.poll.return_value = 0
        self.assertEqual(scope.snapshot().active_processes, 1)
        with self.assertRaisesRegex(RuntimeError, "nonempty"):
            scope.close()
        self.close_handle.assert_not_called()
        scope.terminate_and_wait()
        self.terminate.assert_called_once_with(777)
        scope.close()

    def test_query_failure_is_not_empty_scope_and_close_is_retryable(self):
        scope = self.winjob.OwnedJob("engine")
        scope.start(["fixture"], deadline=self.deadline)
        self.root.poll.return_value = 0
        self.count.side_effect = OSError("query failed")
        with self.assertRaisesRegex(OSError, "query failed"):
            scope.snapshot()
        with self.assertRaisesRegex(OSError, "query failed"):
            scope.close()
        self.close_handle.assert_not_called()
        self.count.side_effect = lambda job: self.active
        scope.terminate_and_wait()
        scope.close()

    def test_lifeline_rejects_mismatched_scope_before_spawn(self):
        from . import lifeline
        scope = self.winjob.OwnedJob("vision")
        with patch.object(lifeline, "mechanism", return_value="job"):
            with self.assertRaisesRegex(ValueError, "match"):
                lifeline.popen(["fixture"], role="engine", owned_job=scope,
                               owned_deadline=self.deadline)
        self.spawn.assert_not_called()
        scope.close()

    def test_membership_confirmation_failure_never_resumes_root(self):
        scope = self.winjob.OwnedJob("engine")
        assign = self.assign.side_effect
        def unconfirmed(job, root):
            assign(job, root)
            raise OSError("membership query failed")
        self.assign.side_effect = unconfirmed
        with self.assertRaisesRegex(OSError, "membership query failed"):
            scope.start(["fixture"], deadline=self.deadline)
        self.resume.assert_not_called()
        self.root.kill.assert_called_once()
        self.terminate.assert_called_once_with(777)
        scope.close()

    def test_no_unverified_posix_containment_fallback(self):
        with patch.object(self.winjob, "_WINDOWS", False):
            with self.assertRaisesRegex(NotImplementedError, "Windows-only"):
                self.winjob.OwnedJob("engine")
        self.make.assert_not_called()
        self.spawn.assert_not_called()


class NativeConstructorOwnershipTests(unittest.TestCase):
    """Actual constructor paths, portable process/Win32 stubs only."""

    def setUp(self):
        import queue
        import subprocess
        import time
        from . import lifecycle_native, server
        self.native, self.server = lifecycle_native, server
        self.queue, self.subprocess, self.time = queue, subprocess, time
        self.jobs = []
        self.start_lines = ("INFO engine=fixture\n", "READY 4096 stop\n")
        self.after_spawn = lambda root: root
        self.make_job = Mock(side_effect=self.job)
        self.spawn = Mock(side_effect=self.popen)
        self.orphans = Mock(side_effect=AssertionError("legacy orphan scan"))
        for target, name, value in ((lifecycle_native, "OwnedJob", self.make_job),
                                    (server, "popen", self.spawn),
                                    (server, "end_leftover_engines", self.orphans)):
            p = patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)

    def job(self, role):
        job = SimpleNamespace(role=role, root=None, closed=False,
                              scope_id=f"job-{len(self.jobs) + 1}")
        def snapshot():
            root = job.root
            code = root.poll() if root is not None else None
            return SimpleNamespace(role=role, scope_id=job.scope_id,
                                   root_pid=root.pid if root is not None else None,
                                   root_exit_code=code, assigned=root is not None,
                                   resumed=root is not None, closed=job.closed,
                                   active_processes=None if job.closed else int(root is not None and code is None))
        def terminate(timeout):
            if job.root is not None:
                job.root.finish(1)
            return snapshot()
        def close():
            self.assertEqual(snapshot().active_processes, 0)
            job.closed = True
        job.snapshot = Mock(side_effect=snapshot)
        job.terminate_and_wait = Mock(side_effect=terminate)
        job.close = Mock(side_effect=close)
        self.jobs.append(job)
        return job

    def popen(self, what, argv, *, role, owned_job, owned_deadline, **kw):
        self.assertEqual(role, owned_job.role)
        self.assertIs(owned_job, self.jobs[-1])
        self.assertIsNone(owned_job.root)
        self.assertEqual(kw["stdin"], self.subprocess.PIPE)
        self.assertEqual(kw["stdout"], self.subprocess.PIPE)
        self.assertTrue(kw["text"])
        lines = self.queue.Queue()
        for line in self.start_lines:
            lines.put_nowait(line)
        root = SimpleNamespace(pid=100 + len(self.jobs), stdin=Mock(), stdout=Mock(),
                               poll=Mock(return_value=None), returncode=None)
        root.stdout.readline.side_effect = lambda size: lines.get(timeout=10)
        root.fixture_lines = lines
        def finish(code):
            if root.poll() is None:
                root.returncode = code
                root.poll.return_value = code
                lines.put_nowait("")
        def write(line):
            self.assertEqual(line, "QUIT\n")
            finish(0)
            return len(line)
        def wait(timeout):
            if root.poll() is None:
                raise self.subprocess.TimeoutExpired(argv, timeout)
            return root.poll()
        root.finish = finish
        root.stdin.write.side_effect = write
        root.wait = Mock(side_effect=wait)
        owned_job.root = root
        return self.after_spawn(root)

    def owner(self, role="engine", *, deadline=None):
        owner = self.native.NativeProcessOwner(
            role, 42, self.time.monotonic() + 5 if deadline is None else deadline)
        self.addCleanup(owner.close, graceful=False)
        return owner

    def engine(self, owner):
        return owner.build("strata-fixture.exe", ["--max-context", "4096"])

    def vision(self, owner):
        return owner.build(dict(exe="vision-fixture.exe", model="model.gguf",
                                mmproj="mmproj.gguf", max_tokens=300))

    def assert_clean(self, owner):
        info = owner.snapshot()
        self.assertTrue(info["closed"])
        self.assertFalse(info["reader_alive"])
        self.assertFalse(info["writer_alive"])
        self.assertFalse(info["ready"])
        self.assertTrue(info["job"].closed)
        root = owner.job.root
        self.assertIsNotNone(root.poll())
        root.stdin.close.assert_called_once()
        root.stdout.close.assert_called_once()

    def test_actual_engine_constructor_uses_exact_owned_start(self):
        owner = self.owner()
        engine = self.engine(owner)
        self.assertIs(engine, owner.resource)
        self.assertIs(engine.proc, owner.job.root)
        self.assertIs(engine.lines, owner._lines)
        self.assertIs(engine.pump, owner._reader)
        self.assertEqual(engine.gen, 42)
        self.assertEqual(engine.max_context, 4096)
        self.assertEqual(engine.info["engine"], "fixture")
        self.assertTrue(owner.snapshot()["ready"])
        self.assertFalse(engine.alive())
        with self.assertRaisesRegex(self.native.NativeStartError, "READY channel is one-use"):
            owner.read_ready(engine)
        self.spawn.assert_called_once()
        self.orphans.assert_not_called()
        owner.close()
        self.assert_clean(owner)
        owner.job.root.stdin.write.assert_called_once_with("QUIT\n")

    def test_actual_vision_constructor_owns_ready_pump_and_work_dir(self):
        self.start_lines = ("READY 64 own\n",)
        owner = self.owner("vision")
        vision = self.vision(owner)
        directory = vision.dir
        self.assertIs(vision.proc, owner.job.root)
        self.assertEqual(vision.gen, 42)
        self.assertEqual(vision.reader, "own")
        self.assertTrue(directory.is_dir())
        self.assertTrue(owner.snapshot()["ready"])
        self.assertFalse(vision.alive())
        with self.assertRaisesRegex(RuntimeError, "not enabled"):
            vision.encode(b"not an image")
        with self.assertRaisesRegex(RuntimeError, "lifecycle effect"):
            vision.restart()
        with self.assertRaisesRegex(RuntimeError, "own stdout pump"):
            vision._readline(1, "fixture")
        owner.close()
        self.assertFalse(directory.exists())
        self.assert_clean(owner)

    def test_no_legacy_engine_execution_restart_or_close(self):
        owner = self.owner()
        engine = self.engine(owner)
        engine.ended = False
        for generate in (engine.generate, engine.generate_batched, engine.generate_dsv41_multi):
            with self.subTest(generate=generate.__name__):
                with self.assertRaisesRegex(RuntimeError, "owned engine inference"):
                    next(generate([1], 1, {}, threading.Event()))
        with self.assertRaisesRegex(RuntimeError, "lifecycle effect"):
            engine.restart()
        with self.assertRaisesRegex(RuntimeError, "reinitialized"):
            engine.__init__("other.exe", [])
        with self.assertRaisesRegex(RuntimeError, "teardown"):
            engine.close()
        with self.assertRaisesRegex(RuntimeError, "not enabled"):
            engine._send("GEN 1 1")
        with self.assertRaisesRegex(RuntimeError, "own stdout pump"):
            engine._pump()
        owner.job.root.stdin.write.assert_not_called()
        self.spawn.assert_called_once()

    def test_constructor_error_line_is_not_retried(self):
        self.start_lines = ("ERR fixture startup failure\n",)
        owner = self.owner()
        with self.assertRaises(self.native.NativeStartError):
            self.engine(owner)
        self.assert_clean(owner)
        self.spawn.assert_called_once()
        self.orphans.assert_not_called()
        owner.job.root.stdin.write.assert_not_called()

    def test_invalid_ready_does_not_confirm_start(self):
        self.start_lines = ("READY 0\n",)
        owner = self.owner()
        with self.assertRaisesRegex(self.native.NativeStartError, "invalid native READY"):
            self.engine(owner)
        self.assert_clean(owner)
        self.spawn.assert_called_once()

    def test_deadline_expires_during_spawn_before_pump(self):
        now = [0.0]
        def expire(root):
            now[0] = 2.0
            return root
        self.after_spawn = expire
        with patch.object(self.native.time, "monotonic", side_effect=lambda: now[0]):
            owner = self.owner(deadline=1.0)
            with self.assertRaisesRegex(TimeoutError, "startup deadline"):
                self.engine(owner)
        self.assertIsNone(owner._reader)
        self.assert_clean(owner)
        owner.job.root.stdin.write.assert_not_called()

    def test_spawn_wrapper_failure_retains_exact_root_and_pipes(self):
        def fail(root):
            raise OSError("wrapper failed after spawn")
        self.after_spawn = fail
        owner = self.owner()
        with self.assertRaisesRegex(OSError, "wrapper failed"):
            self.engine(owner)
        self.assertIs(owner.proc, owner.job.root)
        self.assert_clean(owner)

    def test_cleanup_retry_never_relaunches_or_closes_live_pipes(self):
        owner = self.owner()
        self.engine(owner)
        terminate = owner.job.terminate_and_wait.side_effect
        owner.job.terminate_and_wait.side_effect = TimeoutError("fixture cleanup")
        with self.assertRaisesRegex(TimeoutError, "fixture cleanup"):
            owner.close(graceful=False)
        self.assertFalse(owner.snapshot()["closed"])
        owner.job.close.assert_not_called()
        owner.job.root.stdin.close.assert_not_called()
        owner.job.root.stdout.close.assert_not_called()
        with self.assertRaisesRegex(self.native.NativeStartError, "one-use"):
            self.engine(owner)
        owner.job.terminate_and_wait.side_effect = terminate
        owner.close(graceful=False)
        self.assert_clean(owner)
        self.spawn.assert_called_once()

    def test_replaced_resource_process_does_not_redirect_teardown(self):
        owner = self.owner()
        engine = self.engine(owner)
        successor = SimpleNamespace(stdin=Mock(), stdout=Mock(), poll=Mock(return_value=None))
        engine.proc = successor
        self.assertFalse(owner.snapshot()["ready"])
        owner.close(graceful=False)
        self.assert_clean(owner)
        self.assertIs(engine.proc, successor)
        successor.stdin.write.assert_not_called()
        successor.stdin.close.assert_not_called()
        successor.stdout.close.assert_not_called()
        successor.poll.assert_not_called()

    def test_direct_unbound_constructor_refuses_before_spawn(self):
        owner = self.owner()
        with self.assertRaisesRegex(self.native.NativeStartError, "binding mismatch"):
            self.server.StrataEngine("strata-fixture.exe", [], owned_start=owner)
        self.spawn.assert_not_called()
        self.make_job.assert_not_called()

    def test_closed_owner_cannot_launch_after_constructor_failure(self):
        owner = self.owner()
        with self.assertRaisesRegex(ValueError, "explicit one-use"):
            owner.build("strata-fixture.exe", [], lazy=True)
        self.assertTrue(owner.snapshot()["closed"])
        with self.assertRaisesRegex(self.native.NativeStartError, "binding mismatch"):
            owner.launch(owner.resource, "fixture", ["arbitrary"])
        self.spawn.assert_not_called()
        self.make_job.assert_not_called()

    def test_constructor_deadline_retains_and_cleans_work_directory(self):
        owner = self.owner("vision")
        original = owner._remaining
        calls = 0
        def expire_during_aux_registration():
            nonlocal calls
            calls += 1
            if calls == 3:
                raise TimeoutError("fixture deadline after work directory creation")
            return original()
        owner._remaining = expire_during_aux_registration
        with self.assertRaisesRegex(TimeoutError, "after work directory creation"):
            self.vision(owner)
        self.assertTrue(owner.snapshot()["closed"])
        self.assertIsNotNone(owner.resource)
        self.assertFalse(owner.resource.dir.exists())
        self.spawn.assert_not_called()
        self.make_job.assert_not_called()

    def test_aux_cleanup_retry_after_job_already_closed(self):
        self.start_lines = ("READY 64 own\n",)
        owner = self.owner("vision")
        vision = self.vision(owner)
        directory = vision.dir
        with patch.object(self.native.shutil, "rmtree", side_effect=OSError("directory busy")):
            with self.assertRaisesRegex(OSError, "directory busy"):
                owner.close()
        self.assertTrue(owner.job.closed)
        self.assertFalse(owner.snapshot()["closed"])
        self.assertTrue(directory.exists())
        owner.close()
        self.assertFalse(directory.exists())
        owner.job.close.assert_called_once()
        owner.job.terminate_and_wait.assert_called_once()
        self.assert_clean(owner)


class NativeEffectBindingTests(unittest.TestCase):
    # Reuse actual constructor paths and existing portable Win32/process
    # stubs. The resource probe is explicitly simulated, never GPU evidence.
    job = NativeConstructorOwnershipTests.job
    popen = NativeConstructorOwnershipTests.popen
    scope = StrictTransitionTests.scope
    recovery_evidence = StrictTransitionTests.recovery_evidence
    recover = StrictTransitionTests.recover
    unlocked = StrictTransitionTests.unlocked

    def setUp(self):
        from .lifecycle import Limits, ResultCode, ResourceState
        from .lifecycle_evidence import OwnershipObservation, ProcessObservation, ScopeObservation
        NativeConstructorOwnershipTests.setUp(self)
        self.limits, self.code, self.resource = Limits(4, 20), ResultCode, ResourceState
        self.ownership, self.process, self.observation = OwnershipObservation, ProcessObservation, ScopeObservation
        self.now = 10.0
        self.probe = Mock(side_effect=self.observe)

    def make_path(self, *, vision=False):
        from .lifecycle_native_effects import NativeEffectBackend
        config = dict(exe="vision-fixture.exe", model="model.gguf",
                      mmproj="mmproj.gguf", max_tokens=300) if vision else None
        self.backend = NativeEffectBackend(engine_args=("strata-fixture.exe", ["--max-context", "4096"]),
                                           vision=config, probe=self.probe,
                                           startup_timeout=10.0, cleanup_timeout=5.0)
        self.path = LifecycleTransitions(limits=self.limits, clock=lambda: self.now, backend=self.backend)
        self.addCleanup(self.clean_fixture_owners)
        self.unlocked()

    def clean_fixture_owners(self):
        # Test-only disposal of the simulated processes. This is not a
        # production recovery authority or a coordinator completion receipt.
        for scope in reversed(tuple(self.backend._scopes.values())):
            if scope.owner is not None:
                scope.owner.close(graceful=False)

    def observe(self, target, **changes):
        from .lifecycle_native_effects import NativeProbeResult
        ready = target.processes is self.process.READY
        observation = self.observation(target.resource, target.scope_identity, target.processes,
                                       self.ownership.OWNED if ready else self.ownership.RELEASED, True)
        return NativeProbeResult(target, replace(observation, **changes))

    def load(self):
        result = self.path.transition(Transition.LOAD)
        self.assertIs(result.code, self.code.PENDING)
        dispatch = self.path.dispatch(result)
        self.assertEqual(len(dispatch.reports), 1)
        self.assertIs(dispatch.reports[0].completion.code, self.code.OK)
        return result

    def assert_unknown(self):
        self.assertIs(self.path.snapshot()["resource"], self.resource.UNKNOWN)
        self.assertEqual(self.path.snapshot()["active_invocations"], 0)
        self.assertIs(self.path.transition(Transition.LOAD).code, self.code.REFUSED)

    def test_exact_effect_load_unload_reload_uses_actual_owned_constructors(self):
        self.make_path(vision=True)
        first = self.load()
        generation = first.effects[0].generation
        original = dict(self.backend._scopes)
        self.assertEqual(self.spawn.call_count, 2)
        for scope in original.values():
            self.assertEqual(scope.generation, generation)
            self.assertTrue(scope.owner.snapshot()["ready"])
        self.assertNotEqual(original["engine"].job_scope_id, original["vision"].job_scope_id)
        unload = self.path.transition(Transition.UNLOAD)
        reports = self.path.dispatch(unload).reports
        self.assertEqual([r.completion.code for r in reports], [self.code.PENDING, self.code.OK])
        self.assertEqual(self.path.snapshot()["engine_generation"], generation + 1)
        for scope in original.values():
            self.assertTrue(scope.teardown_verified)
            self.assertTrue(scope.owner.snapshot()["closed"])
        checks = [call.args[0] for call in self.probe.call_args_list]
        self.assertEqual([c.processes for c in checks],
                         [self.process.READY, self.process.READY,
                          self.process.TERMINATED, self.process.TERMINATED])
        self.assertEqual(checks[0].scope_identity, checks[2].scope_identity)
        self.assertEqual(checks[1].scope_identity, checks[3].scope_identity)
        self.assertEqual(checks[0].job_scope_id, checks[2].job_scope_id)
        self.assertEqual(checks[1].job_scope_id, checks[3].job_scope_id)
        second = self.load()
        self.assertEqual(second.effects[0].generation, generation + 1)
        self.assertEqual(self.spawn.call_count, 4)
        self.assertIsNot(self.backend._scopes["engine"].owner, original["engine"].owner)
        self.assertNotEqual(self.backend._scopes["engine"].identity, original["engine"].identity)
        self.orphans.assert_not_called()

    def test_absent_vision_requires_matching_never_created_evidence(self):
        self.make_path()
        self.load()
        self.assertIsNone(self.backend._scopes["vision"].owner)
        self.assertEqual(self.spawn.call_count, 1)
        unload = self.path.dispatch(self.path.transition(Transition.UNLOAD))
        self.assertIs(unload.reports[-1].completion.code, self.code.OK)
        checks = [call.args[0] for call in self.probe.call_args_list if call.args[0].resource == "vision"]
        self.assertEqual(len(checks), 2)
        self.assertEqual(checks[0].scope_identity, checks[1].scope_identity)
        self.assertTrue(all(c.processes is self.process.NEVER_CREATED and c.job_scope_id is None
                            and c.root_pid is None for c in checks))

    def test_direct_or_foreign_invocation_cannot_start_native_scope(self):
        self.make_path()
        result = self.path.transition(Transition.LOAD)
        effect = result.effects[0]
        coordinator = self.path._coordinator
        with self.assertRaisesRegex(RuntimeError, "coordinator mismatch"):
            self.backend.dispatch(object(), effect, object())
        with self.assertRaisesRegex(RuntimeError, "dispatch refused"):
            self.backend.dispatch(coordinator, effect, object())
        token = coordinator.begin_effect_invocation(effect)
        try:
            with self.assertRaisesRegex(RuntimeError, "dispatch refused"):
                self.backend.dispatch(coordinator, effect, token)
        finally:
            coordinator.end_effect_invocation(token)
        self.spawn.assert_not_called()
        self.make_job.assert_not_called()
        self.assertIs(self.path.dispatch(result).reports[0].completion.code, self.code.OK)
        self.spawn.assert_called_once()

    def test_dispatch_claim_requires_started_phase_and_is_one_use(self):
        self.make_path()
        effect = self.path.transition(Transition.LOAD).effects[0]
        c = self.path._coordinator
        token = c.begin_effect_invocation(effect)
        try:
            self.assertIs(c.authorize_spawn(effect, invocation=token).code, self.code.PENDING)
            self.assertFalse(c.claim_effect_dispatch(effect, invocation=token))
            self.assertIs(c.spawn_started(effect, invocation=token).code, self.code.PENDING)
            wrong = replace(effect, generation=effect.generation + 1)
            self.assertFalse(c.claim_effect_dispatch(wrong, invocation=token))
            self.assertTrue(c.claim_effect_dispatch(effect, invocation=token))
            self.assertFalse(c.claim_effect_dispatch(effect, invocation=token))
            with self.assertRaisesRegex(RuntimeError, "dispatch refused"):
                self.backend.dispatch(c, effect, token)
        finally:
            c.end_effect_invocation(token)
        self.spawn.assert_not_called()
        self.assert_unknown()

    def test_timed_out_committed_effect_cannot_enter_native_backend(self):
        self.make_path()
        effect = self.path.transition(Transition.LOAD).effects[0]
        c = self.path._coordinator
        token = c.begin_effect_invocation(effect)
        try:
            self.assertIs(c.authorize_spawn(effect, invocation=token).code, self.code.PENDING)
            self.assertIs(c.spawn_started(effect, invocation=token).code, self.code.PENDING)
            self.assertIs(self.path.timeout(effect.operation_id).code, self.code.UNCERTAIN)
            with self.assertRaisesRegex(RuntimeError, "dispatch refused"):
                self.backend.dispatch(c, effect, token)
        finally:
            c.end_effect_invocation(token)
        self.spawn.assert_not_called()
        self.assert_unknown()

    def test_native_backend_cannot_bind_another_coordinator(self):
        self.make_path()
        with self.assertRaisesRegex(RuntimeError, "already bound"):
            LifecycleTransitions(limits=self.limits, clock=lambda: self.now, backend=self.backend)
        self.spawn.assert_not_called()

    def test_wrong_probe_scope_never_certifies_spawn_or_replays(self):
        self.make_path()
        self.probe.side_effect = lambda target: self.observe(target, scope_identity="foreign")
        reservation = self.path.transition(Transition.LOAD)
        outcome = self.path.dispatch(reservation)
        self.assertIs(outcome.reports[0].completion.code, self.code.UNCERTAIN)
        self.assert_unknown()
        self.assertTrue(self.backend._scopes["engine"].owner.snapshot()["ready"])
        self.assertFalse(self.path.dispatch(reservation).reports[0].dispatched)
        self.spawn.assert_called_once()

    def test_incomplete_absent_vision_observation_fences_load(self):
        self.make_path()
        def incomplete(target):
            return self.observe(target, complete_scope=False) if target.resource == "vision" else self.observe(target)
        self.probe.side_effect = incomplete
        outcome = self.path.dispatch(self.path.transition(Transition.LOAD))
        self.assertIs(outcome.reports[0].completion.code, self.code.UNCERTAIN)
        self.assert_unknown()
        self.assertEqual(self.probe.call_count, 2)

    def test_teardown_process_exit_without_resource_evidence_is_uncertain(self):
        self.make_path(vision=True)
        self.load()
        original = self.backend._scopes
        generation = self.path.snapshot()["engine_generation"]
        self.probe.side_effect = lambda target: self.observe(target, ownership=self.ownership.UNKNOWN)
        result = self.path.dispatch(self.path.transition(Transition.UNLOAD))
        self.assertIs(result.reports[0].completion.code, self.code.UNCERTAIN)
        self.assertEqual(len(result.unattempted), 1)
        self.assertTrue(original["engine"].owner.snapshot()["closed"])
        self.assertFalse(original["engine"].teardown_verified)
        self.assertTrue(original["vision"].owner.snapshot()["ready"])
        self.assertEqual(self.path.snapshot()["engine_generation"], generation)
        self.assert_unknown()

    def test_stale_absent_vision_probe_cannot_certify_new_effect(self):
        self.make_path()
        self.load()
        old_target = self.probe.call_args_list[-1].args[0]
        self.assertEqual(old_target.resource, "vision")
        stale = self.observe(old_target)
        def replay(target):
            return stale if target.resource == "vision" else self.observe(target)
        self.probe.side_effect = replay
        generation = self.path.snapshot()["engine_generation"]
        result = self.path.dispatch(self.path.transition(Transition.UNLOAD))
        self.assertEqual([r.completion.code for r in result.reports],
                         [self.code.PENDING, self.code.UNCERTAIN])
        self.assertEqual(self.path.snapshot()["engine_generation"], generation)
        self.assertFalse(self.backend._scopes["vision"].teardown_verified)
        self.assert_unknown()

    def test_teardown_rejects_replaced_job_before_targeting_it(self):
        self.make_path()
        self.load()
        scope = self.backend._scopes["engine"]
        successor = Mock()
        original = scope.owner.job
        scope.owner.job = successor
        try:
            with self.assertRaisesRegex(RuntimeError, "teardown identity mismatch"):
                self.path.dispatch(self.path.transition(Transition.UNLOAD))
            successor.terminate_and_wait.assert_not_called()
            successor.close.assert_not_called()
        finally:
            scope.owner.job = original
        self.assert_unknown()

    def test_second_constructor_failure_retains_both_scopes_without_release(self):
        self.make_path(vision=True)
        def fail_vision(root):
            if self.jobs[-1].role == "vision":
                raise OSError("second constructor failed")
            return root
        self.after_spawn = fail_vision
        with self.assertRaisesRegex(OSError, "second constructor failed"):
            self.path.dispatch(self.path.transition(Transition.LOAD))
        self.assertEqual(self.spawn.call_count, 2)
        self.probe.assert_not_called()
        for scope in self.backend._scopes.values():
            self.assertIsNotNone(scope.owner)
            self.assertTrue(scope.owner.snapshot()["closed"])
            self.assertFalse(scope.teardown_verified)
        self.assert_unknown()

    def test_late_resource_probe_cannot_clear_timed_out_operation(self):
        self.make_path()
        reservation = self.path.transition(Transition.LOAD)
        def late(target):
            if target.resource == "engine":
                self.assertIs(self.path.timeout(reservation.operation_id).code, self.code.UNCERTAIN)
            return self.observe(target)
        self.probe.side_effect = late
        outcome = self.path.dispatch(reservation)
        self.assertIsNot(outcome.reports[0].completion.code, self.code.OK)
        self.assert_unknown()
        self.spawn.assert_called_once()

    def test_engine_identity_is_rechecked_after_vision_probe(self):
        self.make_path(vision=True)
        def replace_engine(target):
            if target.resource == "vision":
                scope = self.backend._scopes["engine"]
                scope.owner.resource.proc = SimpleNamespace(poll=Mock(return_value=None))
            return self.observe(target)
        self.probe.side_effect = replace_engine
        outcome = self.path.dispatch(self.path.transition(Transition.LOAD))
        self.assertIs(outcome.reports[0].completion.code, self.code.UNCERTAIN)
        self.assert_unknown()
        self.assertEqual(self.spawn.call_count, 2)


class NativeRequestDispatchTests(unittest.TestCase):
    # Reuse R7D/R7E's actual constructors and portable job/process stubs.
    # No new native binary, model or GPU is started.
    job = NativeConstructorOwnershipTests.job
    popen = NativeConstructorOwnershipTests.popen
    scope = StrictTransitionTests.scope
    recovery_evidence = StrictTransitionTests.recovery_evidence
    recover = StrictTransitionTests.recover
    unlocked = StrictTransitionTests.unlocked
    make_path = NativeEffectBindingTests.make_path
    clean_fixture_owners = NativeEffectBindingTests.clean_fixture_owners
    observe = NativeEffectBindingTests.observe
    load = NativeEffectBindingTests.load
    assert_unknown = NativeEffectBindingTests.assert_unknown

    def setUp(self):
        NativeEffectBindingTests.setUp(self)
        self.start_lines = ("INFO engine=strata-q4-lite-serve-0\n", "READY 4096 stop\n")
        self.make_path()
        self.load()
        self.owner = self.backend._scopes["engine"].owner
        self.root = self.owner.proc
        self.original_write = self.root.stdin.write.side_effect

    def admit(self, ticket_id="native", deadline=30.0):
        decision = self.path.admission.submit(ticket_id, 1, deadline)
        self.assertIs(decision.result.code, self.code.OK)
        self.assertIsNotNone(decision.admitted)
        return decision.admitted

    def emit(self, *lines):
        for line in lines:
            self.root.fixture_lines.put_nowait(line)

    def write_replies(self, lines):
        def write(line):
            if line == "QUIT\n":
                return self.original_write(line)
            self.assertEqual(line, "GEN 8 1,2,3\n")
            self.emit(*lines)
            return len(line)
        self.root.stdin.write.side_effect = write

    def run_request(self, admitted, timeout=5.0):
        return self.backend.run_inference(self.path._coordinator, admitted,
                                          ids=(1, 2, 3), max_new=8, timeout=timeout)

    def assert_uncertain_request(self, outcome):
        self.assertIsNone(outcome.done)
        self.assertIsNotNone(outcome.error)
        self.assertIs(outcome.report.code, self.code.UNCERTAIN)
        self.assertEqual(self.path.snapshot()["in_flight"], 1)
        self.assert_unknown()
        self.assertFalse(self.owner.snapshot()["ready"])

    def test_native_gen_done_completes_request_not_resident_process(self):
        admitted = self.admit()
        self.write_replies(("PP 3 3 1 3000.0\n", "T 7\n", "T 8\n",
                            "STAT decode_tps=5.0 prefill_tps=3000.0\n",
                            "SPEC rounds=1 tokens=2 width=2 forced=0\n",
                            "SPEC2 depth=1/2,0/1\n",
                            "DONE 2 3 1.0 2.0 stop 1 2 0 0 0\n"))
        outcome = self.run_request(admitted)
        self.assertIs(outcome.report.code, self.code.OK)
        self.assertIsNone(outcome.error)
        self.assertEqual(outcome.tokens, (7, 8))
        self.assertEqual(outcome.done.admitted, admitted)
        self.assertEqual(outcome.done.job_scope_id, self.backend._scopes["engine"].job_scope_id)
        self.assertEqual(outcome.done.finish, "stop")
        self.assertEqual(outcome.done.generated, 2)
        self.assertFalse(outcome.done.stop_flushed)
        self.assertEqual(self.path.snapshot()["active_native_invocations"], 0)
        self.assertEqual(self.path.snapshot()["in_flight"], 0)
        self.assertIs(self.path.snapshot()["resource"], self.resource.OWNED)
        self.assertTrue(self.owner.snapshot()["ready"])
        self.assertIsNone(self.root.poll())
        self.root.stdin.write.assert_called_once_with("GEN 8 1,2,3\n")
        self.root.stdin.flush.assert_called_once()
        # Untagged DONE is not a reusable channel boundary.
        second = self.run_request(self.admit("second"))
        self.assertIs(second.report.code, self.code.OK)
        self.assertIsNone(second.done)
        self.assertEqual(second.error, "native subset or first-turn limit")
        self.assertEqual(self.path.snapshot()["in_flight"], 0)
        self.root.stdin.write.assert_called_once()
        unload = self.path.dispatch(self.path.transition(Transition.UNLOAD))
        self.assertIs(unload.reports[-1].completion.code, self.code.OK)
        self.assertTrue(self.owner.snapshot()["closed"])

    def test_native_cancel_sends_one_stop_and_requires_done(self):
        admitted = self.admit()
        def write(line):
            if line == "GEN 8 1,2,3\n":
                self.emit("T 7\n")
                self.assertIs(self.path.admission.cancel(admitted.attempt).code, self.code.PENDING)
            elif line == "STOP\n":
                self.assertEqual(self.path.snapshot()["in_flight"], 1)
                self.emit("T 8\n", "DONE 2 3 1.0 2.0 cancel 0 0 0 0 0\n")
            else:
                self.fail("unexpected write")
            return len(line)
        self.root.stdin.write.side_effect = write
        outcome = self.run_request(admitted)
        self.assertIs(outcome.report.code, self.code.OK)
        self.assertEqual(outcome.done.finish, "cancel")
        self.assertTrue(outcome.done.stop_flushed)
        self.assertEqual(outcome.tokens, (7, 8))
        self.assertEqual([x.args[0] for x in self.root.stdin.write.call_args_list],
                         ["GEN 8 1,2,3\n", "STOP\n"])
        self.assertEqual(self.path.snapshot()["in_flight"], 0)
        self.assertIsNone(self.root.poll())

    def test_native_wrong_generation_and_preexisting_claim_refused(self):
        admitted = self.admit()
        wrong = replace(admitted, generation=admitted.generation + 1)
        self.assertIs(self.run_request(wrong).report.code, self.code.STALE)
        self.assertIs(self.path.admission.claim_inference(admitted).code, self.code.OK)
        self.assertIs(self.run_request(admitted).report.code, self.code.CONFLICT)
        self.root.stdin.write.assert_not_called()
        self.assertFalse(self.backend._scopes["engine"].inference_used)
        self.assertEqual(self.path.snapshot()["active_native_invocations"], 0)
        self.assertEqual(self.path.snapshot()["in_flight"], 1)

    def test_native_hold_before_claim_never_writes_or_completes(self):
        admitted = self.admit()
        self.path.transition(Transition.LOCK)
        self.assertIs(self.run_request(admitted).report.code, self.code.REFUSED)
        self.root.stdin.write.assert_not_called()
        self.assertEqual(self.path.snapshot()["in_flight"], 1)

    def test_native_stale_output_before_first_gen_fences(self):
        self.owner._lines.put_nowait("DONE 0 3 1.0 2.0 stop 0 0 0 0 0\n")
        self.assert_uncertain_request(self.run_request(self.admit()))
        self.root.stdin.write.assert_not_called()

    def test_native_invalid_done_counts_retain_admitted_capacity(self):
        self.write_replies(("T 7\n", "DONE 2 3 1.0 2.0 stop 0 0 0 0 0\n"))
        self.assert_uncertain_request(self.run_request(self.admit()))
        self.root.stdin.write.assert_called_once()

    def test_native_done_rejects_speculative_accepts_above_generated(self):
        self.write_replies(("T 7\n", "DONE 1 3 1.0 2.0 stop 2 3 0 0 0\n"))
        self.assert_uncertain_request(self.run_request(self.admit()))
        self.root.stdin.write.assert_called_once()

    def test_native_done_with_buffered_extra_output_is_uncertain(self):
        def write(line):
            for reply in ("T 7\n", "DONE 1 3 1.0 2.0 stop 0 0 0 0 0\n",
                          "DONE 1 3 1.0 2.0 stop 0 0 0 0 0\n"):
                self.owner._lines.put_nowait(reply)
            return len(line)
        self.root.stdin.write.side_effect = write
        self.assert_uncertain_request(self.run_request(self.admit()))

    def test_native_ticket_deadline_is_not_extended_by_caller_timeout(self):
        admitted = self.admit(deadline=11.0)
        def flush():
            self.now = 12.0
        self.root.stdin.write.side_effect = len
        self.root.stdin.flush.side_effect = flush
        self.assert_uncertain_request(self.run_request(admitted, timeout=5.0))
        self.root.stdin.write.assert_called_once_with("GEN 8 1,2,3\n")

    def test_native_partial_write_failure_does_not_replay(self):
        self.root.stdin.write.side_effect = [4, OSError("pipe failure")]
        self.assert_uncertain_request(self.run_request(self.admit()))
        self.assertEqual([x.args[0] for x in self.root.stdin.write.call_args_list],
                         ["GEN 8 1,2,3\n", "8 1,2,3\n"])
        self.root.stdin.flush.assert_not_called()

    def test_native_process_replacement_cannot_redirect_stop(self):
        admitted = self.admit()
        successor = SimpleNamespace(stdin=Mock(), stdout=Mock(), poll=Mock(return_value=None))
        def write(line):
            self.owner.resource.proc = successor
            self.path.admission.cancel(admitted.attempt)
            return len(line)
        self.root.stdin.write.side_effect = write
        try:
            self.assert_uncertain_request(self.run_request(admitted))
            successor.stdin.write.assert_not_called()
            successor.stdin.flush.assert_not_called()
            self.root.stdin.write.assert_called_once_with("GEN 8 1,2,3\n")
        finally:
            self.owner.resource.proc = self.root

    def test_native_blocked_writer_prevents_recovery_seal_until_drained(self):
        entered, release = threading.Event(), threading.Event()
        def blocked(line):
            entered.set()
            if not release.wait(5):
                raise OSError("fixture writer wait expired")
            return len(line)
        self.root.stdin.write.side_effect = blocked
        try:
            outcome = self.run_request(self.admit(), timeout=1.0)
            self.assertTrue(entered.is_set())
            self.assert_uncertain_request(outcome)
            self.assertTrue(self.owner._writer.is_alive())
            self.assertEqual(self.path.snapshot()["active_native_invocations"], 1)
            recovery_owner = self.path.begin_recovery()
            with self.assertRaisesRegex(RuntimeError, "native inference invocations"):
                self.path.seal_recovery(recovery_owner)
            from .lifecycle import Effect
            with self.assertRaisesRegex(RuntimeError, "caller must be drained"):
                self.backend.dispatch(self.path._coordinator,
                                      Effect("teardown", "blocked", self.owner.generation,
                                             resource="engine"), object())
            self.owner.job.terminate_and_wait.assert_not_called()
            self.assertFalse(self.backend.drain_request_caller(self.path._coordinator))
        finally:
            release.set()
            if self.owner._writer is not None:
                self.owner._writer.join(5)
                self.assertFalse(self.owner._writer.is_alive())
        self.assertTrue(self.backend.drain_request_caller(self.path._coordinator))
        self.assertEqual(self.path.snapshot()["active_native_invocations"], 0)
        self.assertIsNotNone(self.path.seal_recovery(recovery_owner))
        self.assertEqual(self.path.snapshot()["in_flight"], 1)
        self.assertIs(self.path.snapshot()["resource"], self.resource.UNKNOWN)

    def test_native_missing_done_times_out_without_releasing_ticket(self):
        self.write_replies(("T 7\n",))
        outcome = self.run_request(self.admit(), timeout=1.0)
        self.assert_uncertain_request(outcome)
        self.assertEqual(outcome.tokens, (7,))
        self.root.stdin.write.assert_called_once_with("GEN 8 1,2,3\n")
        self.assertEqual(self.path.snapshot()["active_native_invocations"], 0)

    def test_native_busy_backend_refuses_without_consuming_claim(self):
        admitted = self.admit()
        self.assertTrue(self.backend._lock.acquire(blocking=False))
        try:
            with self.assertRaisesRegex(RuntimeError, "already owned"):
                self.run_request(admitted)
        finally:
            self.backend._lock.release()
        self.root.stdin.write.assert_not_called()
        self.assertEqual(self.path.snapshot()["active_native_invocations"], 0)
        self.write_replies(("T 7\n", "DONE 1 3 1.0 2.0 stop 0 0 0 0 0\n"))
        self.assertIs(self.run_request(admitted).report.code, self.code.OK)

    def test_native_unsupported_dialect_completes_only_local_nonstart(self):
        self.owner.resource.info["engine"] = "other-dialect"
        outcome = self.run_request(self.admit())
        self.assertIs(outcome.report.code, self.code.OK)
        self.assertIsNone(outcome.done)
        self.assertEqual(outcome.error, "native subset or first-turn limit")
        self.root.stdin.write.assert_not_called()
        self.assertEqual(self.path.snapshot()["in_flight"], 0)
        self.assertIs(self.path.snapshot()["resource"], self.resource.OWNED)


class NativeReusableBoundaryTests(unittest.TestCase):
    # Reuse the same actual constructor and coordinator setup. The native
    # C++ handler has its own CPU-only test; these are transport contract tests.
    job = NativeRequestDispatchTests.job
    popen = NativeRequestDispatchTests.popen
    scope = NativeRequestDispatchTests.scope
    recovery_evidence = NativeRequestDispatchTests.recovery_evidence
    recover = NativeRequestDispatchTests.recover
    unlocked = NativeRequestDispatchTests.unlocked
    make_path = NativeRequestDispatchTests.make_path
    clean_fixture_owners = NativeRequestDispatchTests.clean_fixture_owners
    observe = NativeRequestDispatchTests.observe
    load = NativeRequestDispatchTests.load
    assert_unknown = NativeRequestDispatchTests.assert_unknown
    admit = NativeRequestDispatchTests.admit
    emit = NativeRequestDispatchTests.emit
    assert_uncertain_request = NativeRequestDispatchTests.assert_uncertain_request

    def setUp(self):
        NativeEffectBindingTests.setUp(self)
        self.start_lines = ("INFO engine=strata-q4-lite-serve-0\n",
                            "READY 4096 stop mlr_fence_v1\n")
        self.make_path()
        self.load()
        self.owner = self.backend._scopes["engine"].owner
        self.root = self.owner.proc
        self.original_write = self.root.stdin.write.side_effect
        self.nonces = []
        self.turns = 0

    def run_request(self, ticket, *, ids=(1, 2, 3), timeout=5.0):
        return self.backend.run_inference(self.path._coordinator, ticket,
                                          ids=ids, max_new=8, timeout=timeout)

    def serve(self, transcripts, *, fence=None, stop=None):
        def write(line):
            if line == "QUIT\n":
                return self.original_write(line)
            if line.startswith("GEN "):
                replies = transcripts[self.turns]
                self.turns += 1
                self.emit(*replies)
            elif line.startswith("MLR_FENCE "):
                nonce = line.split()[1]
                self.assertEqual(len(nonce), 32)
                self.assertNotIn(nonce, self.nonces)
                self.nonces.append(nonce)
                if fence is None:
                    self.emit(f"MLR_FENCED {nonce}\n")
                else:
                    fence(nonce)
            elif line == "STOP\n" and stop is not None:
                stop()
            else:
                self.fail("unexpected native command")
            return len(line)
        self.root.stdin.write.side_effect = write

    def test_two_requests_reuse_exact_resident_process_and_prefix(self):
        self.serve([
            ("T 7\n", "DONE 1 3 1.0 2.0 stop 0 0 0 0 0\n"),
            ("RESUME 3\n", "PP 5 5 1 2000\n", "T 8\n",
             "DONE 1 5 1.0 2.0 stop 0 0 3 0 0\n"),
        ])
        first = self.run_request(self.admit("first"))
        second = self.run_request(self.admit("second"), ids=(1, 2, 3, 7, 9))
        for result in (first, second):
            self.assertIs(result.report.code, self.code.OK)
            self.assertIsNone(result.error)
            self.assertIsNotNone(result.done.boundary_nonce)
        self.assertEqual(first.done.reused, 0)
        self.assertEqual(second.done.reused, 3)
        self.assertEqual(second.tokens, (8,))
        self.assertNotEqual(first.done.boundary_nonce, second.done.boundary_nonce)
        self.assertEqual(self.nonces, [first.done.boundary_nonce, second.done.boundary_nonce])
        self.assertIs(self.owner.proc, self.root)
        self.assertIsNone(self.root.poll())
        self.spawn.assert_called_once()
        self.assertEqual(self.path.snapshot()["in_flight"], 0)
        self.assertEqual(self.path.snapshot()["active_native_invocations"], 0)
        self.assertTrue(self.owner.snapshot()["ready"])

    def test_fence_ack_is_required_before_ticket_completion(self):
        def ack(nonce):
            self.assertEqual(self.path.snapshot()["in_flight"], 1)
            self.assertEqual(self.path.snapshot()["active_native_invocations"], 1)
            self.emit(f"MLR_FENCED {nonce}\n")
        self.serve([("T 7\n", "DONE 1 3 1.0 2.0 stop 0 0 0 0 0\n")], fence=ack)
        outcome = self.run_request(self.admit())
        self.assertIs(outcome.report.code, self.code.OK)
        self.assertEqual(self.path.snapshot()["in_flight"], 0)

    def test_missing_fence_ack_retains_uncertainty(self):
        self.serve([("T 7\n", "DONE 1 3 1.0 2.0 stop 0 0 0 0 0\n")],
                   fence=lambda nonce: None)
        self.assert_uncertain_request(self.run_request(self.admit(), timeout=1.0))
        self.assertIsNone(self.backend._scopes["engine"].reusable_boundary)

    def test_wrong_fence_nonce_is_not_completion(self):
        self.serve([("T 7\n", "DONE 1 3 1.0 2.0 stop 0 0 0 0 0\n")],
                   fence=lambda nonce: self.emit(f"MLR_FENCED {'0' * 32 if nonce != '0' * 32 else '1' * 32}\n"))
        self.assert_uncertain_request(self.run_request(self.admit()))

    def test_late_done_before_fence_ack_is_not_a_boundary(self):
        def ack(nonce):
            self.emit("DONE 1 3 1.0 2.0 stop 0 0 0 0 0\n",
                      f"MLR_FENCED {nonce}\n")
        self.serve([("T 7\n", "DONE 1 3 1.0 2.0 stop 0 0 0 0 0\n")], fence=ack)
        self.assert_uncertain_request(self.run_request(self.admit()))

    def test_stale_ack_from_previous_turn_fences_second_request(self):
        def ack(nonce):
            self.emit(f"MLR_FENCED {self.nonces[0]}\n")
        self.serve([
            ("T 7\n", "DONE 1 3 1.0 2.0 stop 0 0 0 0 0\n"),
            ("T 8\n", "DONE 1 3 1.0 2.0 stop 0 0 0 0 0\n"),
        ], fence=ack)
        self.assertIs(self.run_request(self.admit("first")).report.code, self.code.OK)
        self.assert_uncertain_request(self.run_request(self.admit("second")))
        self.assertIsNone(self.backend._scopes["engine"].reusable_boundary)

    def test_first_turn_cannot_claim_reused_prefix(self):
        self.serve([("RESUME 1\n", "T 7\n", "DONE 1 3 1.0 2.0 stop 0 0 1 0 0\n")])
        self.assert_uncertain_request(self.run_request(self.admit()))
        self.assertEqual(self.nonces, [])

    def test_resume_and_done_reuse_must_agree(self):
        self.serve([
            ("T 7\n", "DONE 1 3 1.0 2.0 stop 0 0 0 0 0\n"),
            ("RESUME 1\n", "T 8\n", "DONE 1 3 1.0 2.0 stop 0 0 2 0 0\n"),
        ])
        self.assertIs(self.run_request(self.admit("first")).report.code, self.code.OK)
        self.assert_uncertain_request(self.run_request(self.admit("second")))
        self.assertEqual(len(self.nonces), 1)

    def test_resume_after_telemetry_is_not_valid_prefix_evidence(self):
        self.serve([
            ("T 7\n", "DONE 1 3 1.0 2.0 stop 0 0 0 0 0\n"),
            ("STAT decode_tps=5.0\n", "RESUME 1\n", "T 8\n",
             "DONE 1 3 1.0 2.0 stop 0 0 1 0 0\n"),
        ])
        self.assertIs(self.run_request(self.admit("first")).report.code, self.code.OK)
        self.assert_uncertain_request(self.run_request(self.admit("second")))
        self.assertEqual(len(self.nonces), 1)

    def test_cancelled_turn_is_fenced_before_next_gen(self):
        first = self.admit("first")
        def stop():
            self.emit("DONE 0 3 1.0 0.0 cancel 0 0 0 0 0\n")
        self.serve([(), ("T 8\n", "DONE 1 3 1.0 2.0 stop 0 0 0 0 0\n")], stop=stop)
        normal_write = self.root.stdin.write.side_effect
        def write(line):
            result = normal_write(line)
            if line.startswith("GEN ") and self.turns == 1:
                self.assertIs(self.path.admission.cancel(first.attempt).code, self.code.PENDING)
            return result
        self.root.stdin.write.side_effect = write
        cancelled = self.run_request(first)
        self.assertIs(cancelled.report.code, self.code.OK)
        self.assertTrue(cancelled.done.stop_flushed)
        self.assertIsNotNone(cancelled.done.boundary_nonce)
        second = self.run_request(self.admit("second"))
        self.assertIs(second.report.code, self.code.OK)
        self.assertEqual(second.tokens, (8,))
        self.assertEqual([x.args[0].split()[0] for x in self.root.stdin.write.call_args_list],
                         ["GEN", "STOP", "MLR_FENCE", "GEN", "MLR_FENCE"])

    def test_stale_output_between_fenced_turns_prevents_gen(self):
        self.serve([("T 7\n", "DONE 1 3 1.0 2.0 stop 0 0 0 0 0\n")])
        self.assertIs(self.run_request(self.admit("first")).report.code, self.code.OK)
        self.owner._lines.put_nowait("T 99\n")
        self.assert_uncertain_request(self.run_request(self.admit("second")))
        self.assertEqual(self.turns, 1)


class UnifiedNativeBoundaryTests(unittest.TestCase):
    # Same ownership harness; use the actual unified wire shape, not the
    # standalone dialect with extra fields silently ignored.
    job = NativeReusableBoundaryTests.job
    popen = NativeReusableBoundaryTests.popen
    scope = NativeReusableBoundaryTests.scope
    recovery_evidence = NativeReusableBoundaryTests.recovery_evidence
    recover = NativeReusableBoundaryTests.recover
    unlocked = NativeReusableBoundaryTests.unlocked
    make_path = NativeReusableBoundaryTests.make_path
    clean_fixture_owners = NativeReusableBoundaryTests.clean_fixture_owners
    observe = NativeReusableBoundaryTests.observe
    load = NativeReusableBoundaryTests.load
    assert_unknown = NativeReusableBoundaryTests.assert_unknown
    admit = NativeReusableBoundaryTests.admit
    emit = NativeReusableBoundaryTests.emit
    assert_uncertain_request = NativeReusableBoundaryTests.assert_uncertain_request
    run_request = NativeReusableBoundaryTests.run_request
    serve = NativeReusableBoundaryTests.serve

    def setUp(self):
        NativeEffectBindingTests.setUp(self)
        self.start_lines = ("INFO engine=0.1.96 context=4096\n",
                            "READY 4096 stop hold holdb mlr_fence_v1 mlr_unified_v1\n")
        self.make_path()
        self.load()
        self.owner = self.backend._scopes["engine"].owner
        self.root = self.owner.proc
        self.original_write = self.root.stdin.write.side_effect
        self.nonces = []
        self.turns = 0

    @staticmethod
    def done(*, generated=1, prompt=3, reuse=0, read=3, finish="stop", extra=""):
        return (f"DONE {generated} {prompt} 1.0 2.0 {finish} 0 0 {reuse} "
                f"0 0 2 3 4.5 {read} 6{extra} chunk=0 experts_streamed=0\n")

    def test_unified_two_turns_with_actual_extended_done(self):
        self.serve([
            ("RESUME 0\n", "PP 2 3 1 2000\n", "REUSED 0\n",
             "INFO pcie_frac=0.30\n", "T 7\n", self.done()),
            ("RESUME 3\n", "PP 4 5 1 1000\n", "REUSED 3\n", "T 8\n",
             self.done(prompt=5, reuse=3, read=2, extra=" 1 2 0 0 1")),
        ])
        first = self.run_request(self.admit("first"))
        second = self.run_request(self.admit("second"), ids=(1, 2, 3, 7, 9))
        for result in (first, second):
            self.assertIs(result.report.code, self.code.OK)
            self.assertIsNone(result.error)
            self.assertIsNotNone(result.done.boundary_nonce)
        self.assertEqual(second.done.reused, 3)
        self.assertEqual(second.tokens, (8,))
        self.assertEqual(self.owner.resource.last["prompt_read"], 2)
        self.assertEqual(self.owner.resource.last["offloaded"], 6)
        self.assertEqual(self.owner.resource.last["file_mb"], 4.5)
        self.assertEqual(self.owner.resource.info["pcie_frac"], "0.30")
        self.assertIs(self.owner.proc, self.root)
        self.assertIsNone(self.root.poll())
        self.spawn.assert_called_once()

    def test_unified_first_turn_can_restore_full_persisted_prompt(self):
        self.serve([("RESUME 3\n", "REUSED 3\n", "T 7\n",
                     self.done(reuse=3, read=0))])
        result = self.run_request(self.admit())
        self.assertIs(result.report.code, self.code.OK)
        self.assertEqual(result.done.reused, 3)
        self.assertEqual(result.done.prompt_tokens, 3)
        self.assertEqual(self.owner.resource.last["prompt_read"], 0)
        self.assertIsNotNone(result.done.boundary_nonce)

    def test_unified_first_turn_can_restore_persisted_prefix(self):
        self.serve([("RESUME 1\n", "REUSED 1\n", "T 7\n",
                     self.done(reuse=1, read=2))])
        result = self.run_request(self.admit())
        self.assertIs(result.report.code, self.code.OK)
        self.assertEqual(result.done.reused, 1)
        self.assertIsNotNone(result.done.boundary_nonce)

    def test_unified_refuses_standalone_done_shape(self):
        self.serve([("RESUME 0\n", "REUSED 0\n", "T 7\n",
                     "DONE 1 3 1.0 2.0 stop 0 0 0 0 0\n")])
        self.assert_uncertain_request(self.run_request(self.admit()))

    def test_unified_requires_resume_before_reused(self):
        self.serve([("REUSED 0\n", "T 7\n", self.done())])
        self.assert_uncertain_request(self.run_request(self.admit()))

    def test_unified_rejects_duplicate_zero_resume(self):
        self.serve([("RESUME 0\n", "RESUME 0\n", "REUSED 0\n", "T 7\n", self.done())])
        self.assert_uncertain_request(self.run_request(self.admit()))

    def test_unified_requires_reused_before_tokens(self):
        self.serve([("RESUME 0\n", "T 7\n", self.done())])
        self.assert_uncertain_request(self.run_request(self.admit()))

    def test_unified_reused_must_match_resume(self):
        self.serve([("RESUME 1\n", "REUSED 0\n", "T 7\n", self.done(reuse=1, read=2))])
        self.assert_uncertain_request(self.run_request(self.admit()))

    def test_unified_done_read_count_must_match_fresh_prompt(self):
        self.serve([("RESUME 1\n", "REUSED 1\n", "T 7\n", self.done(reuse=1, read=3))])
        self.assert_uncertain_request(self.run_request(self.admit()))

    def test_unified_done_requires_exact_named_fields(self):
        self.serve([("RESUME 0\n", "REUSED 0\n", "T 7\n",
                     self.done().replace("experts_streamed=0", "chunk=0"))])
        self.assert_uncertain_request(self.run_request(self.admit()))

    def test_unified_without_both_capabilities_refuses_local_nonstart(self):
        self.owner.resource._mlr_fence_v1 = False
        result = self.run_request(self.admit())
        self.assertIs(result.report.code, self.code.OK)
        self.assertIsNone(result.done)
        self.root.stdin.write.assert_not_called()

    def test_unified_cancel_partial_prompt_still_requires_fence(self):
        ticket = self.admit()
        def stop():
            self.emit("REUSED 0\n", self.done(generated=0, read=1, finish="cancel"))
        self.serve([("RESUME 0\n", "PP 1 3 1 1000\n")], stop=stop)
        normal_write = self.root.stdin.write.side_effect
        def write(line):
            result = normal_write(line)
            if line.startswith("GEN "):
                self.assertIs(self.path.admission.cancel(ticket.attempt).code, self.code.PENDING)
            return result
        self.root.stdin.write.side_effect = write
        result = self.run_request(ticket)
        self.assertIs(result.report.code, self.code.OK)
        self.assertEqual(result.done.finish, "cancel")
        self.assertTrue(result.done.stop_flushed)
        self.assertIsNotNone(result.done.boundary_nonce)
        self.assertEqual(self.path.snapshot()["in_flight"], 0)

    def test_unified_rejects_unknown_info_instead_of_changing_dialect(self):
        self.serve([("RESUME 0\n", "REUSED 0\n", "INFO engine=other\n", "T 7\n", self.done())])
        self.assert_uncertain_request(self.run_request(self.admit()))
        self.assertEqual(self.owner.resource.info["engine"], "0.1.96")


class NativeRecoveryTests(unittest.TestCase):
    job = NativeEffectBindingTests.job
    popen = NativeEffectBindingTests.popen
    scope = NativeEffectBindingTests.scope
    recovery_evidence = NativeEffectBindingTests.recovery_evidence
    recover = NativeEffectBindingTests.recover
    unlocked = NativeEffectBindingTests.unlocked
    make_path = NativeEffectBindingTests.make_path
    clean_fixture_owners = NativeEffectBindingTests.clean_fixture_owners
    observe = NativeEffectBindingTests.observe
    load = NativeEffectBindingTests.load
    assert_unknown = NativeEffectBindingTests.assert_unknown
    admit = NativeRequestDispatchTests.admit
    emit = NativeRequestDispatchTests.emit
    write_replies = NativeRequestDispatchTests.write_replies
    run_request = NativeRequestDispatchTests.run_request
    assert_uncertain_request = NativeRequestDispatchTests.assert_uncertain_request

    def setUp(self):
        NativeEffectBindingTests.setUp(self)
        self.start_lines = ("INFO engine=strata-q4-lite-serve-0\n", "READY 4096 stop\n")
        self.recovery_probe = Mock(side_effect=self.observe_recovery)

    def start(self, *, vision=False):
        self.make_path(vision=vision)
        self.load()
        self.owner = self.backend._scopes["engine"].owner
        self.root = self.owner.proc
        self.original_write = self.root.stdin.write.side_effect

    def uncertain_request(self):
        self.start()
        self.write_replies(("T 7\n", "DONE 2 3 1.0 2.0 stop 0 0 0 0 0\n"))
        ticket = self.admit()
        self.assert_uncertain_request(self.run_request(ticket))
        return ticket

    def observe_recovery(self, target, **changes):
        from .lifecycle_native_recovery import NativeRecoveryProbeResult
        observation = self.observation(target.resource, target.scope_identity, target.processes,
                                       self.ownership.RELEASED, True)
        return NativeRecoveryProbeResult(target, replace(observation, **changes))

    def recover_native(self, timeout=5.0):
        return self.backend.recover_unloaded(self.path, probe=self.recovery_probe, timeout=timeout)

    def test_exact_uncertain_attempt_recovered_without_logical_success(self):
        from .lifecycle import TicketState
        ticket = self.uncertain_request()
        generation = self.path.snapshot()["engine_generation"]
        report = self.recover_native()
        self.assertIs(report.code, self.code.OK)
        self.assertFalse(report.effects)
        snap = self.path.snapshot()
        self.assertEqual(snap["engine_generation"], generation + 1)
        self.assertIs(snap["resource"], self.resource.NOT_OWNED)
        self.assertTrue(snap["manual_hold"])
        self.assertEqual(snap["in_flight"], 0)
        self.assertFalse(snap["effect_recovery_closed"])
        receipt = self.path._coordinator.tickets[ticket.attempt.ticket_id]
        self.assertEqual(receipt.execution_id, ticket.attempt.execution_id)
        self.assertEqual(receipt.generation, generation)
        self.assertIs(receipt.state, TicketState.UNCERTAIN)
        self.assertTrue(self.owner.snapshot()["closed"])
        self.assertTrue(all(s.teardown_verified for s in self.backend._scopes.values()))
        self.assertIsNone(self.backend._native_recovery_owner)
        targets = [call.args[0] for call in self.recovery_probe.call_args_list]
        self.assertEqual([x.processes for x in targets],
                         [self.process.TERMINATED, self.process.NEVER_CREATED])
        self.assertIs(targets[0].attempt, targets[1].attempt)
        self.assertEqual(targets[0].checkpoint.admitted,
                         ((ticket.attempt.ticket_id, ticket.attempt.execution_id, generation),))
        self.root.stdin.write.assert_called_once_with("GEN 8 1,2,3\n")
        self.spawn.assert_called_once()
        self.orphans.assert_not_called()
        self.assertIs(self.path.transition(Transition.UNLOCK).code, self.code.OK)
        self.load()
        self.assertEqual(self.spawn.call_count, 2)
        self.assertIsNot(self.owner, self.backend._scopes["engine"].owner)

    def test_recovery_requires_release_of_both_scopes(self):
        self.start(vision=True)
        self.probe.side_effect = lambda target: self.observe(target, ownership=self.ownership.UNKNOWN)
        result = self.path.dispatch(self.path.transition(Transition.UNLOAD))
        self.assertIs(result.reports[-1].completion.code, self.code.UNCERTAIN)
        self.assert_unknown()
        self.recovery_probe.side_effect = lambda target: self.observe_recovery(
            target, ownership=self.ownership.UNKNOWN if target.resource == "vision" else self.ownership.RELEASED)
        with self.assertRaisesRegex(RuntimeError, "independent full resource release"):
            self.recover_native()
        self.assert_unknown()
        self.assertTrue(self.path.snapshot()["effect_recovery_closed"])
        self.assertTrue(all(s.owner.snapshot()["closed"] for s in self.backend._scopes.values()))
        self.assertFalse(any(s.teardown_verified for s in self.backend._scopes.values()))
        self.assertEqual(self.spawn.call_count, 2)
        self.recovery_probe.side_effect = self.observe_recovery
        self.assertIs(self.recover_native().code, self.code.OK)

    def test_process_termination_without_resource_evidence_keeps_ticket(self):
        self.uncertain_request()
        self.recovery_probe.side_effect = lambda target: self.observe_recovery(
            target, ownership=self.ownership.UNKNOWN)
        with self.assertRaisesRegex(RuntimeError, "independent full resource release"):
            self.recover_native()
        self.assertTrue(self.owner.snapshot()["closed"])
        self.assertEqual(self.path.snapshot()["in_flight"], 1)
        self.assert_unknown()

    def test_retry_cannot_reuse_probe_response_from_previous_attempt(self):
        self.uncertain_request()
        old = []
        def reject_second(target):
            result = self.observe_recovery(target)
            old.append(result)
            return result if target.resource == "engine" else None
        self.recovery_probe.side_effect = reject_second
        with self.assertRaisesRegex(RuntimeError, "probe target mismatch"):
            self.recover_native()
        self.recovery_probe.side_effect = lambda target: old[0]
        with self.assertRaisesRegex(RuntimeError, "probe target mismatch"):
            self.recover_native()
        self.assert_unknown()
        self.owner.job.terminate_and_wait.assert_called_once()
        self.recovery_probe.side_effect = self.observe_recovery
        self.assertIs(self.recover_native().code, self.code.OK)

    def test_late_ticket_report_invalidates_recovery_seal(self):
        ticket = self.uncertain_request()
        def late(target):
            self.path._coordinator.complete_ticket(
                ticket.attempt.ticket_id, execution_id=ticket.attempt.execution_id,
                generation=ticket.generation, physical_finished=False, success=False, uncertain=True)
            return self.observe_recovery(target)
        self.recovery_probe.side_effect = late
        with self.assertRaisesRegex(RuntimeError, "checkpoint is no longer current"):
            self.recover_native()
        self.assertEqual(self.path.snapshot()["in_flight"], 1)
        self.assert_unknown()

    def test_missing_captured_identity_refuses_before_cleanup(self):
        self.uncertain_request()
        scope = self.backend._scopes["engine"]
        original = scope.root
        scope.root = None
        try:
            with self.assertRaisesRegex(RuntimeError, "captured process identity mismatch"):
                self.recover_native()
            self.owner.job.terminate_and_wait.assert_not_called()
            self.recovery_probe.assert_not_called()
        finally:
            scope.root = original
        self.assert_unknown()

    def test_replaced_scope_during_probe_cannot_reconcile(self):
        self.uncertain_request()
        scope = self.backend._scopes["vision"]
        original = scope.identity
        def replace_scope(target):
            scope.identity = "replacement"
            return self.observe_recovery(target)
        self.recovery_probe.side_effect = replace_scope
        try:
            with self.assertRaisesRegex(RuntimeError, "scope replaced"):
                self.recover_native()
            self.assert_unknown()
        finally:
            scope.identity = original

    def test_live_scope_cannot_enter_uncertain_recovery(self):
        self.start()
        with self.assertRaisesRegex(RuntimeError, "requires uncertainty"):
            self.recover_native()
        self.owner.job.terminate_and_wait.assert_not_called()
        self.recovery_probe.assert_not_called()
        self.assertTrue(self.owner.snapshot()["ready"])
        self.assertFalse(self.path.snapshot()["effect_recovery_closed"])

    def test_cleanup_failure_retains_exact_owner_and_never_probes_release(self):
        self.uncertain_request()
        terminate = self.owner.job.terminate_and_wait
        original = terminate.side_effect
        terminate.side_effect = OSError("fixture termination failure")
        try:
            with self.assertRaisesRegex(OSError, "fixture termination failure"):
                self.recover_native()
            self.assertTrue(self.backend._cleanup_failed)
            self.recovery_probe.assert_not_called()
            self.assertIs(self.backend._scopes["engine"].owner, self.owner)
            self.assertEqual(self.path.snapshot()["in_flight"], 1)
            self.assert_unknown()
        finally:
            terminate.side_effect = original
        self.assertIs(self.recover_native().code, self.code.OK)
        self.assertFalse(self.backend._cleanup_failed)

    def test_late_probe_after_recovery_deadline_cannot_reconcile(self):
        from . import lifecycle_native_recovery
        self.uncertain_request()
        original_clock = self.time.monotonic
        offset = [0.0]
        def late(target):
            offset[0] = 100.0
            return self.observe_recovery(target)
        self.recovery_probe.side_effect = late
        clock = SimpleNamespace(monotonic=lambda: original_clock() + offset[0])
        with patch.object(lifecycle_native_recovery, "time", clock):
            with self.assertRaisesRegex(TimeoutError, "native recovery deadline"):
                self.recover_native()
        self.assertEqual(self.path.snapshot()["in_flight"], 1)
        self.assert_unknown()
        self.recovery_probe.side_effect = self.observe_recovery
        self.assertIs(self.recover_native().code, self.code.OK)

    def test_retained_writer_refuses_recovery_without_termination(self):
        self.start()
        entered, release = threading.Event(), threading.Event()
        def blocked(line):
            entered.set()
            if not release.wait(5):
                raise OSError("fixture writer deadline")
            return len(line)
        self.root.stdin.write.side_effect = blocked
        try:
            self.assert_uncertain_request(self.run_request(self.admit(), timeout=1.0))
            self.assertTrue(entered.is_set())
            with self.assertRaisesRegex(RuntimeError, "caller must be drained"):
                self.recover_native()
            self.owner.job.terminate_and_wait.assert_not_called()
            self.recovery_probe.assert_not_called()
        finally:
            release.set()
            if self.owner._writer is not None:
                self.owner._writer.join(5)
                self.assertFalse(self.owner._writer.is_alive())
        self.assertTrue(self.backend.drain_request_caller(self.path._coordinator))
        self.assertIs(self.recover_native().code, self.code.OK)


if __name__ == "__main__":
    unittest.main()
