"""Offline boundary tests; integration cases use the accepted pure coordinator."""

from enum import Enum
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from terminal.serve.lifecycle_adapter import (
    AdmissionDecision,
    AdmittedAttempt,
    LifecycleAdapter,
    TicketAttempt,
)


class Code(Enum):
    OK = "ok"
    PENDING = "pending"
    REFUSED = "refused"
    CONFLICT = "conflict"
    FULL = "full"


def response(code, ticket_id=None, execution_id=None, generation=None, **fields):
    return SimpleNamespace(code=code, ticket_id=ticket_id, execution_id=execution_id,
                           ticket_generation=generation, **fields)


class AdapterBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.coordinator = Mock(spec=["request", "admit_next", "cancel", "complete_ticket",
                                      "pending_cancellations"])
        self.adapter = LifecycleAdapter(self.coordinator)

    def test_submit_preserves_reservation_and_exact_attempt(self):
        effect = object()
        result = response(Code.PENDING, "client", "instance:ticket:1", effects=(effect,),
                          operation_id="instance:op:1")
        self.coordinator.request.return_value = result
        decision = self.adapter.submit("client", 100, 25.0)
        self.coordinator.request.assert_called_once_with("client", 100, 25.0)
        self.assertIs(decision.result, result)
        self.assertIs(decision.result.effects[0], effect)
        self.assertEqual(decision.attempt, TicketAttempt("client", "instance:ticket:1"))
        self.assertIsNone(decision.admitted)
        self.assertEqual(len(self.coordinator.mock_calls), 1)

    def test_admit_next_preserves_admitted_generation_zero(self):
        result = response(Code.OK, "client", "execution", 0)
        self.coordinator.admit_next.return_value = result
        decision = self.adapter.admit_next()
        self.assertIs(decision.result, result)
        self.assertEqual(decision.admitted, AdmittedAttempt(TicketAttempt("client", "execution"), 0))
        self.coordinator.admit_next.assert_called_once_with()

    def test_refused_conflict_full_never_produce_handle(self):
        for code in (Code.REFUSED, Code.CONFLICT, Code.FULL):
            with self.subTest(code=code):
                result = response(code, "client", "possibly-stale", 3)
                decision = AdmissionDecision.from_result(result)
                self.assertIs(decision.result, result)
                self.assertIsNone(decision.attempt)
                self.assertIsNone(decision.admitted)

    def test_inconsistent_accepted_result_fails_without_fabricating_identity(self):
        for result in (response(Code.OK, "client", None, 0),
                       response(Code.OK, "client", "execution", None),
                       response(Code.PENDING, "client", "execution", 0),
                       SimpleNamespace(code=None),
                       SimpleNamespace(code=Code.OK)):
            with self.subTest(result=result), self.assertRaises(ValueError):
                AdmissionDecision.from_result(result)

    def test_cancel_uses_retained_attempt_not_current_correlation_id(self):
        old = TicketAttempt("client", "old")
        self.assertIs(self.adapter.cancel(old), self.coordinator.cancel.return_value)
        self.coordinator.cancel.assert_called_once_with("client", execution_id="old")

    def test_complete_forwards_explicit_physical_evidence_without_replay(self):
        old = AdmittedAttempt(TicketAttempt("client", "old"), 7)
        result = self.adapter.complete(old, physical_finished=False, success=False, uncertain=True)
        self.assertIs(result, self.coordinator.complete_ticket.return_value)
        self.coordinator.complete_ticket.assert_called_once_with(
            "client", execution_id="old", generation=7, physical_finished=False,
            success=False, uncertain=True, cancelled=False)
        self.assertEqual(len(self.coordinator.mock_calls), 1)

    def test_cancel_and_complete_require_exact_handles(self):
        with self.assertRaises(TypeError):
            self.adapter.cancel("client")
        with self.assertRaises(TypeError):
            self.adapter.complete(TicketAttempt("client", "execution"), physical_finished=True, success=True)
        self.assertEqual(self.coordinator.mock_calls, [])

    def test_cancellation_intents_are_repeatable_and_exact(self):
        self.coordinator.pending_cancellations.return_value = (("client", "old"),)
        self.assertEqual(self.adapter.pending_cancellations(), (TicketAttempt("client", "old"),))
        self.assertEqual(self.adapter.pending_cancellations(), (TicketAttempt("client", "old"),))
        self.assertEqual(self.coordinator.pending_cancellations.call_count, 2)

    def test_handle_validation(self):
        for value in (None, "", "x" * 257, 1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TicketAttempt("client", value)
        for value in (None, -1, True, 0.0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                AdmittedAttempt(TicketAttempt("client", "execution"), value)


class CoordinatorContractTests(unittest.TestCase):
    def setUp(self):
        from terminal.serve.lifecycle import LifecycleCoordinator, Limits, Residency, ResourceState
        self.coordinator = LifecycleCoordinator(limits=Limits(4, 20, 1, 1, 4), clock=lambda: 10.0,
                                                residency=Residency.LOADED, resource=ResourceState.OWNED)
        self.adapter = LifecycleAdapter(self.coordinator)

    def test_evicted_attempt_cannot_complete_or_cancel_reused_id(self):
        from terminal.serve.lifecycle import ResultCode
        old = self.adapter.submit("a", 1, 30).admitted
        self.adapter.complete(old, physical_finished=True, success=True)
        other = self.adapter.submit("b", 1, 30).admitted
        self.adapter.complete(other, physical_finished=True, success=True)
        new = self.adapter.submit("a", 1, 30).admitted
        self.assertNotEqual(old.attempt, new.attempt)
        self.assertIs(self.adapter.complete(old, physical_finished=True, success=True).code, ResultCode.STALE)
        self.assertIs(self.adapter.cancel(old.attempt).code, ResultCode.STALE)
        self.assertEqual(self.coordinator.in_flight, 1)
        self.assertIs(self.adapter.complete(new, physical_finished=True, success=True).code, ResultCode.OK)

    def test_hold_queue_fake_spawn_and_admission(self):
        from terminal.serve.lifecycle import LifecycleCoordinator, Limits, ResultCode, Residency
        c = LifecycleCoordinator(limits=Limits(4, 20), clock=lambda: 10.0)
        adapter = LifecycleAdapter(c)
        c.lock()
        waiting = adapter.submit("a", 1, 30)
        self.assertIsNone(waiting.admitted)
        self.assertEqual(waiting.result.effects, ())
        effect, = c.unlock().effects
        self.assertIs(c.residency, Residency.LOADING)
        self.assertIs(c.authorize_spawn(effect).code, ResultCode.PENDING)
        self.assertIs(c.authorize_spawn(effect).code, ResultCode.CONFLICT)
        self.assertIs(c.spawn_started(effect).code, ResultCode.PENDING)
        self.assertIs(c.spawn_complete(effect, success=True, resource_acquired=True).code, ResultCode.OK)
        admitted = adapter.admit_next().admitted
        self.assertEqual(admitted.attempt, waiting.attempt)
        self.assertEqual(admitted.generation, effect.generation)

    def test_cancel_and_uncertain_completion_cannot_release_in_flight(self):
        from terminal.serve.lifecycle import ResultCode
        admitted = self.adapter.submit("a", 1, 30).admitted
        self.assertIs(self.adapter.cancel(admitted.attempt).code, ResultCode.PENDING)
        self.assertEqual(self.adapter.pending_cancellations(), (admitted.attempt,))
        self.assertIs(self.adapter.complete(admitted, physical_finished=False, success=False,
                                            uncertain=True).code, ResultCode.UNCERTAIN)
        self.assertEqual(self.coordinator.in_flight, 1)
        self.assertEqual(self.adapter.pending_cancellations(), (admitted.attempt,))


if __name__ == "__main__":
    unittest.main()
