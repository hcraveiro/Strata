"""Offline dispatch tests plus exact-coordinator contract tests."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from enum import Enum
from threading import Barrier, Event, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from terminal.serve.lifecycle_executor import EffectExecutor, PhysicalOutcome


class Code(Enum):
    PENDING = "pending"
    OK = "ok"
    REFUSED = "refused"
    CONFLICT = "conflict"
    UNCERTAIN = "uncertain"
    STALE = "stale"


@dataclass(frozen=True)
class Reservation:
    kind: str = "spawn"
    operation_id: str = "instance:op:1"
    generation: int = 0
    ticket_ids: tuple = ()
    resource: str | None = None


def result(code, effect):
    return SimpleNamespace(code=code, operation_id=effect.operation_id)


class ExecutorBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.effect = Reservation()
        self.c = Mock(spec=["authorize_spawn", "spawn_started", "spawn_complete",
                            "authorize_teardown", "teardown_started", "teardown_complete",
                            "report_effect_uncertain"])
        for method in (self.c.authorize_spawn, self.c.spawn_started,
                       self.c.authorize_teardown, self.c.teardown_started):
            method.side_effect = lambda effect: result(Code.PENDING, effect)
        self.c.spawn_complete.side_effect = lambda effect, **kw: result(Code.OK, effect)
        self.c.teardown_complete.side_effect = lambda effect, **kw: result(Code.OK, effect)
        self.c.report_effect_uncertain.side_effect = lambda effect: result(Code.UNCERTAIN, effect)
        self.backend = Mock(side_effect=lambda effect: PhysicalOutcome(effect, True, True))
        self.executor = EffectExecutor(self.c, self.backend)

    def test_exact_spawn_and_order(self):
        def backend(effect):
            self.c.authorize_spawn.assert_called_once_with(effect)
            self.c.spawn_started.assert_called_once_with(effect)
            self.c.spawn_complete.assert_not_called()
            return PhysicalOutcome(effect, True, True)
        self.backend.side_effect = backend
        report = self.executor.execute(self.effect)
        self.assertTrue(report.dispatched)
        self.assertIs(report.completion.code, Code.OK)
        self.c.spawn_complete.assert_called_once_with(self.effect, success=True, resource_acquired=True)

    def test_teardown_routes_exact_resource_and_generation(self):
        effect = replace(self.effect, kind="teardown", resource="vision", generation=9)
        report = self.executor.execute(effect)
        self.assertTrue(report.dispatched)
        self.backend.assert_called_once_with(effect)
        self.c.teardown_complete.assert_called_once_with(effect, success=True, resource_released=True)
        self.c.authorize_spawn.assert_not_called()

    def test_non_grant_never_dispatches_including_terminal_ok(self):
        for code in (Code.REFUSED, Code.CONFLICT, Code.STALE, Code.OK, Code.UNCERTAIN):
            with self.subTest(code=code):
                self.c.authorize_spawn.side_effect = None
                self.c.authorize_spawn.return_value = result(code, self.effect)
                report = self.executor.execute(self.effect)
                self.assertFalse(report.dispatched)
                self.assertIs(report.authorization.code, code)
        self.backend.assert_not_called()
        self.c.spawn_started.assert_not_called()
        self.c.report_effect_uncertain.assert_not_called()

    def test_mismatched_pending_grant_is_not_consumed(self):
        self.c.authorize_spawn.side_effect = None
        self.c.authorize_spawn.return_value = result(Code.PENDING, replace(self.effect, operation_id="other"))
        report = self.executor.execute(self.effect)
        self.assertFalse(report.dispatched)
        self.assertIs(report.completion.code, Code.UNCERTAIN)
        self.c.report_effect_uncertain.assert_called_once_with(self.effect)
        self.backend.assert_not_called()

    def test_malformed_authorization_fences_and_never_dispatches(self):
        for malformed in (None, SimpleNamespace(code=SimpleNamespace(value="unknown"))):
            with self.subTest(malformed=malformed):
                self.c.authorize_spawn.side_effect = None
                self.c.authorize_spawn.return_value = malformed
                with self.assertRaises((AttributeError, ValueError)):
                    self.executor.execute(self.effect)
        self.assertEqual(self.c.report_effect_uncertain.call_count, 2)
        self.backend.assert_not_called()

    def test_rejected_start_fences_committed_effect(self):
        self.c.spawn_started.side_effect = None
        self.c.spawn_started.return_value = result(Code.STALE, self.effect)
        report = self.executor.execute(self.effect)
        self.assertFalse(report.dispatched)
        self.assertIs(report.completion.code, Code.UNCERTAIN)
        self.backend.assert_not_called()
        self.c.report_effect_uncertain.assert_called_once_with(self.effect)

    def test_unknown_or_malformed_outcome_never_invents_receipt(self):
        for outcome in (None, PhysicalOutcome(self.effect, False, None),
                        PhysicalOutcome(self.effect, 1, True),
                        PhysicalOutcome(replace(self.effect, generation=1), True, True)):
            with self.subTest(outcome=outcome):
                self.backend.side_effect = None
                self.backend.return_value = outcome
                report = self.executor.execute(self.effect)
                self.assertTrue(report.dispatched)
                self.assertIs(report.completion.code, Code.UNCERTAIN)
        self.c.spawn_complete.assert_not_called()
        self.assertEqual(self.c.report_effect_uncertain.call_count, 4)

    def test_known_failed_spawn_passes_explicit_nonownership(self):
        self.backend.side_effect = lambda effect: PhysicalOutcome(effect, False, False)
        self.executor.execute(self.effect)
        self.c.spawn_complete.assert_called_once_with(self.effect, success=False, resource_acquired=False)
        self.c.report_effect_uncertain.assert_not_called()

    def test_exception_and_interrupt_are_fenced_and_propagated_without_retry(self):
        for error in (RuntimeError("failure"), KeyboardInterrupt()):
            with self.subTest(error=type(error)):
                self.backend.side_effect = error
                with self.assertRaises(type(error)):
                    self.executor.execute(self.effect)
        self.assertEqual(self.backend.call_count, 2)
        self.assertEqual(self.c.report_effect_uncertain.call_count, 2)
        self.c.spawn_complete.assert_not_called()

    def test_start_or_completion_exception_is_fenced(self):
        for method in (self.c.spawn_started, self.c.spawn_complete):
            with self.subTest(method=method):
                prior = method.side_effect
                method.side_effect = RuntimeError("failed report")
                with self.assertRaises(RuntimeError):
                    self.executor.execute(self.effect)
                method.side_effect = prior
        self.assertEqual(self.c.report_effect_uncertain.call_count, 2)
        self.assertEqual(self.backend.call_count, 1)

    def test_invalid_route_has_no_coordinator_or_backend_calls(self):
        for effect in (replace(self.effect, kind="unrecognized"),
                       replace(self.effect, kind="teardown", resource="unknown"),
                       replace(self.effect, resource="engine")):
            with self.assertRaises(ValueError):
                self.executor.execute(effect)
        self.assertEqual(self.c.mock_calls, [])
        self.backend.assert_not_called()

    def test_concurrent_dispatch_consumes_only_one_fake_grant(self):
        gate = Lock()
        claimed = False
        def authorize(effect):
            nonlocal claimed
            with gate:
                if claimed:
                    return result(Code.CONFLICT, effect)
                claimed = True
                return result(Code.PENDING, effect)
        self.c.authorize_spawn.side_effect = authorize
        barrier = Barrier(2, timeout=5)
        def execute():
            barrier.wait()
            return EffectExecutor(self.c, self.backend).execute(self.effect)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(execute) for _ in range(2)]
            reports = [f.result(timeout=5) for f in futures]
        self.assertCountEqual([r.dispatched for r in reports], [True, False])
        self.backend.assert_called_once_with(self.effect)


class CoordinatorExecutorTests(unittest.TestCase):
    def make(self, loaded=False):
        from terminal.serve.lifecycle import LifecycleCoordinator, Limits, Residency, ResourceState
        return LifecycleCoordinator(limits=Limits(4, 20), clock=lambda: 10.0,
                                    residency=Residency.LOADED if loaded else Residency.UNLOADED,
                                    resource=ResourceState.OWNED if loaded else ResourceState.NOT_OWNED)

    def test_two_executor_instances_consume_one_real_grant(self):
        c = self.make()
        effect, = c.load().effects
        barrier = Barrier(3, timeout=5)
        calls = []
        calls_lock = Lock()
        def backend(e):
            with calls_lock:
                calls.append(e)
            return PhysicalOutcome(e, True, True)
        executors = [EffectExecutor(c, backend), EffectExecutor(c, backend)]
        def run(executor):
            barrier.wait()
            return executor.execute(effect)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run, executor) for executor in executors]
            barrier.wait()
            reports = [future.result(timeout=5) for future in futures]
        self.assertCountEqual([report.dispatched for report in reports], [True, False])
        self.assertEqual(calls, [effect])

    def test_real_duplicate_dispatch_and_hold(self):
        from terminal.serve.lifecycle import Admission, Residency, ResultCode
        c = self.make()
        effect, = c.load().effects
        entered, release = Event(), Event()
        def backend(e):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("test synchronization")
            return PhysicalOutcome(e, True, True)
        runner = EffectExecutor(c, backend)
        with ThreadPoolExecutor(max_workers=1) as pool:
            f = pool.submit(runner.execute, effect)
            try:
                self.assertTrue(entered.wait(5))
                c.lock()
                other = runner.execute(effect)
                self.assertFalse(other.dispatched)
            finally:
                release.set()
            self.assertIs(f.result(timeout=5).completion.code, ResultCode.OK)
        self.assertIs(c.residency, Residency.LOADED)
        self.assertIs(c.admission, Admission.CLOSED)

    def test_hold_before_grant_does_not_dispatch(self):
        c = self.make()
        effect, = c.load().effects
        c.lock()
        backend = Mock()
        self.assertFalse(EffectExecutor(c, backend).execute(effect).dispatched)
        backend.assert_not_called()

    def test_backend_callback_runs_without_coordinator_state_lock(self):
        c = self.make()
        effect, = c.load().effects
        observed = Event()
        def backend(e):
            def inspect_state():
                c.snapshot()
                observed.set()
            with ThreadPoolExecutor(max_workers=1) as worker:
                future = worker.submit(inspect_state)
                self.assertTrue(observed.wait(5))
                future.result(timeout=5)
            return PhysicalOutcome(e, True, True)
        report = EffectExecutor(c, backend).execute(effect)
        self.assertTrue(report.dispatched)
        self.assertTrue(observed.is_set())

    def test_partial_teardown_unverified_fences_remaining_grant(self):
        from terminal.serve.lifecycle import RecoveryState, Residency
        c = self.make(loaded=True)
        engine, vision = c.lock_drain_unload().effects
        backend = Mock(side_effect=lambda e: PhysicalOutcome(e, False, None))
        runner = EffectExecutor(c, backend)
        self.assertTrue(runner.execute(engine).dispatched)
        self.assertFalse(runner.execute(vision).dispatched)
        backend.assert_called_once_with(engine)
        self.assertIs(c.residency, Residency.UNKNOWN)
        self.assertIs(c.recovery, RecoveryState.FENCED)

    def test_timeout_before_authorization_prevents_backend_dispatch(self):
        c = self.make()
        effect, = c.load().effects
        self.assertIs(c.operation_timeout(effect.operation_id).code.value, "failed")
        backend = Mock(return_value=PhysicalOutcome(effect, True, True))
        report = EffectExecutor(c, backend).execute(effect)
        self.assertFalse(report.dispatched)
        self.assertEqual(report.authorization.code.value, "stale")
        backend.assert_not_called()

    def test_timeout_and_late_result_remain_uncertain_no_replay(self):
        from terminal.serve.lifecycle import RecoveryState, Residency, ResultCode
        c = self.make()
        effect, = c.load().effects
        def backend(e):
            self.assertIs(c.operation_timeout(e.operation_id).code, ResultCode.UNCERTAIN)
            return PhysicalOutcome(e, True, True)
        callback = Mock(side_effect=backend)
        runner = EffectExecutor(c, callback)
        self.assertIs(runner.execute(effect).completion.code, ResultCode.STALE)
        self.assertFalse(runner.execute(effect).dispatched)
        callback.assert_called_once_with(effect)
        self.assertIs(c.residency, Residency.UNKNOWN)
        self.assertIs(c.recovery, RecoveryState.FENCED)

    def test_exception_fences_even_after_operation_timeout(self):
        from terminal.serve.lifecycle import RecoveryState, Residency
        c = self.make()
        effect, = c.load().effects
        def backend(e):
            c.operation_timeout(e.operation_id)
            raise RuntimeError("unknown physical outcome")
        runner = EffectExecutor(c, backend)
        with self.assertRaises(RuntimeError):
            runner.execute(effect)
        self.assertIs(c.residency, Residency.UNKNOWN)
        self.assertIs(c.recovery, RecoveryState.FENCED)

    def test_unverified_report_survives_matching_completion(self):
        from terminal.serve.lifecycle import RecoveryState, Residency, ResultCode
        c = self.make()
        effect, = c.load().effects
        runner = EffectExecutor(c, lambda e: PhysicalOutcome(e, False, None))
        self.assertIs(runner.execute(effect).completion.code, ResultCode.UNCERTAIN)
        self.assertIs(c.spawn_complete(effect, success=True, resource_acquired=True).code,
                      ResultCode.UNCERTAIN)
        self.assertIs(c.residency, Residency.UNKNOWN)
        self.assertIs(c.recovery, RecoveryState.FENCED)

    def test_successful_teardown_requires_both_receipts(self):
        from terminal.serve.lifecycle import ResourceState, ResultCode
        c = self.make(loaded=True)
        effects = c.lock_drain_unload().effects
        runner = EffectExecutor(c, lambda e: PhysicalOutcome(e, True, True))
        self.assertIs(runner.execute(effects[0]).completion.code, ResultCode.PENDING)
        self.assertIsNot(c.resource, ResourceState.NOT_OWNED)
        self.assertIs(runner.execute(effects[1]).completion.code, ResultCode.OK)
        self.assertIs(c.resource, ResourceState.NOT_OWNED)
        self.assertTrue(c.manual_hold)


if __name__ == "__main__":
    unittest.main()
