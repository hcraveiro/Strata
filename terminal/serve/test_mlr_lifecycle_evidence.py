"""Pure evidence classification and strict offline lifecycle contract tests."""

from dataclasses import dataclass, replace
import unittest

from terminal.serve.lifecycle_evidence import (
    EffectEvidence, OwnershipObservation as Ownership, ProcessObservation as Process,
    RecoveryEvidence, ScopeObservation, classify_effect, verified_unloaded_recovery,
)


@dataclass(frozen=True)
class Reservation:
    kind: str = "spawn"
    operation_id: str = "instance:op:1"
    generation: int = 0
    resource: str | None = None


def released(resource):
    return ScopeObservation(resource, resource + "-scope", Process.TERMINATED, Ownership.RELEASED, True)


def ready(resource):
    return ScopeObservation(resource, resource + "-scope", Process.READY, Ownership.OWNED, True)


def all_released():
    return (released("engine"), released("vision"))


class EvidenceTests(unittest.TestCase):
    def test_spawn_success_with_optional_vision(self):
        effect = Reservation()
        for vision in (ready("vision"), replace(released("vision"), processes=Process.NEVER_CREATED)):
            evidence = EffectEvidence(effect, True, (ready("engine"), vision))
            self.assertEqual(classify_effect(effect, evidence), (True, True))

    def test_failed_spawn_requires_both_scopes_released(self):
        effect = Reservation()
        self.assertEqual(classify_effect(effect, EffectEvidence(effect, False, all_released())), (False, False))
        self.assertIsNone(classify_effect(effect, EffectEvidence(effect, False, (released("engine"), ready("vision")))))

    def test_teardown_requires_correct_scope_and_complete_observation(self):
        effect = Reservation(kind="teardown", resource="vision")
        observation = released("vision")
        self.assertEqual(classify_effect(effect, EffectEvidence(effect, True, (observation,))), (True, True))
        for bad in (released("engine"), replace(observation, complete_scope=False),
                    replace(observation, processes=Process.UNKNOWN), replace(observation, processes=Process.PROBE_FAILED),
                    replace(observation, ownership=Ownership.UNKNOWN), replace(observation, scope_identity=""),
                    replace(observation, processes=Process.READY), replace(observation, complete_scope=1)):
            with self.subTest(bad=bad):
                self.assertIsNone(classify_effect(effect, EffectEvidence(effect, True, (bad,))))
        self.assertIsNone(classify_effect(effect, EffectEvidence(effect, False, (observation,))))

    def test_exact_effect_identity_and_no_duplicate_or_partial_scopes(self):
        effect = Reservation()
        evidence = EffectEvidence(effect, True, (ready("engine"), ready("vision")))
        for other in (replace(effect, generation=1), replace(effect, operation_id="other")):
            self.assertIsNone(classify_effect(other, evidence))
        for observations in ((), (ready("engine"),), (ready("engine"), ready("engine")),
                             (ready("engine"), ready("vision"), ready("vision"))):
            self.assertIsNone(classify_effect(effect, replace(evidence, observations=observations)))
        self.assertIsNone(classify_effect(effect, replace(evidence, success=1)))

    def test_recovery_requires_current_seal_incarnation_and_generation(self):
        seal = object()
        evidence = RecoveryEvidence("instance", seal, 2, all_released())
        args = dict(incarnation="instance", seal=seal, generation=2)
        self.assertTrue(verified_unloaded_recovery(evidence, **args))
        for bad in (replace(evidence, seal=object()), replace(evidence, incarnation="other"),
                    replace(evidence, observed_generation=3), replace(evidence, observed_generation=True),
                    replace(evidence, observations=(released("engine"), ready("vision")))):
            self.assertFalse(verified_unloaded_recovery(bad, **args))
        self.assertFalse(verified_unloaded_recovery(evidence, incarnation="instance", seal=None, generation=2))


class StrictLifecycleEvidenceTests(unittest.TestCase):
    def make(self):
        from terminal.serve.lifecycle import LifecycleCoordinator, Limits
        return LifecycleCoordinator.for_physical_evidence(limits=Limits(4, 20), clock=lambda: 10.0)

    def reconcile(self, c, evidence, **overrides):
        from terminal.serve.lifecycle import RecoveryState, Residency, ResourceState
        args = dict(manual_hold=False, residency=Residency.UNLOADED, resource=ResourceState.NOT_OWNED,
                    recovery=RecoveryState.RECONCILED, engine_generation=c.snapshot()["engine_generation"] + 1,
                    quiescence_proven=True, all_effects_resolved=True, recovery_token=evidence.seal,
                    recovery_evidence=evidence)
        args.update(overrides)
        return c.reconcile(**args)

    def recover(self, c):
        owner = c.begin_effect_recovery()
        seal = c.seal_effect_recovery(owner)
        return RecoveryEvidence(c.incarnation, seal, c.snapshot()["engine_generation"], all_released())

    def test_fresh_coordinator_fenced_and_hold_survives_recovery(self):
        from terminal.serve.lifecycle import Admission, RecoveryState, ResultCode
        c = self.make()
        self.assertTrue(c.manual_hold)
        self.assertIs(c.recovery, RecoveryState.FENCED)
        self.assertIs(c.load().code, ResultCode.REFUSED)
        evidence = self.recover(c)
        self.assertIs(self.reconcile(c, evidence, recovery_evidence=None).code, ResultCode.REFUSED)
        self.assertIs(self.reconcile(c, evidence).code, ResultCode.OK)
        self.assertTrue(c.manual_hold)
        self.assertIs(c.admission, Admission.CLOSED)
        c.unlock()
        self.assertIs(c.admission, Admission.OPEN)

    def test_invalidated_seal_and_replacement_reject_old_evidence(self):
        from terminal.serve.lifecycle import Effect, ResultCode
        c = self.make()
        owner = c.begin_effect_recovery()
        seal = c.seal_effect_recovery(owner)
        evidence = RecoveryEvidence(c.incarnation, seal, 0, all_released())
        c.report_effect_uncertain(Effect("spawn", "old:op:1", 0))
        current = c.seal_effect_recovery(owner)
        self.assertIs(self.reconcile(c, evidence, recovery_token=current).code, ResultCode.REFUSED)
        replacement = self.make()
        replacement_evidence = self.recover(replacement)
        self.assertIs(self.reconcile(replacement, evidence, recovery_token=replacement_evidence.seal).code,
                      ResultCode.REFUSED)

    def test_boolean_only_outcome_cannot_prove_ownership(self):
        from terminal.serve.lifecycle import RecoveryState, ResultCode
        from terminal.serve.lifecycle_executor import EffectExecutor, PhysicalOutcome
        c = self.make()
        self.reconcile(c, self.recover(c))
        c.unlock()
        effect, = c.load().effects
        report = EffectExecutor(c, lambda e: PhysicalOutcome(e, True, True)).execute(effect)
        self.assertIs(report.completion.code, ResultCode.UNCERTAIN)
        self.assertIs(c.recovery, RecoveryState.FENCED)

    def test_typed_spawn_and_teardown_require_exact_evidence(self):
        from terminal.serve.lifecycle import ResourceState, ResultCode
        from terminal.serve.lifecycle_executor import EffectExecutor
        c = self.make()
        self.reconcile(c, self.recover(c))
        c.unlock()
        effect, = c.load().effects
        runner = EffectExecutor(c, lambda e: EffectEvidence(e, True, (ready("engine"), released("vision"))
                                                         if e.kind == "spawn" else (released(e.resource),)))
        self.assertIs(runner.execute(effect).completion.code, ResultCode.OK)
        engine, vision = c.lock_drain_unload().effects
        self.assertIs(runner.execute(engine).completion.code, ResultCode.PENDING)
        self.assertIsNot(c.resource, ResourceState.NOT_OWNED)
        self.assertIs(runner.execute(vision).completion.code, ResultCode.OK)
        self.assertIs(c.resource, ResourceState.NOT_OWNED)
        self.assertTrue(c.manual_hold)

    def test_stale_effect_and_partial_evidence_fence(self):
        from terminal.serve.lifecycle import RecoveryState, ResultCode
        from terminal.serve.lifecycle_executor import EffectExecutor
        c = self.make()
        self.reconcile(c, self.recover(c))
        c.unlock()
        effect, = c.load().effects
        report = EffectExecutor(c, lambda e: EffectEvidence(replace(e, generation=e.generation + 1), True,
                                                           (ready("engine"),))).execute(effect)
        self.assertIs(report.completion.code, ResultCode.UNCERTAIN)
        self.assertIs(c.recovery, RecoveryState.FENCED)


    def test_teardown_never_created_cannot_replace_previously_ready_process(self):
        from terminal.serve.lifecycle import ProcessObservation, RecoveryState, ResultCode
        from terminal.serve.lifecycle_executor import EffectExecutor
        c = self.make()
        self.reconcile(c, self.recover(c))
        c.unlock()
        spawn = c.load().effects[0]
        runner = EffectExecutor(c, lambda e: EffectEvidence(e, True,
                                  (ready("engine"), released("vision"))))
        self.assertIs(runner.execute(spawn).completion.code, ResultCode.OK)
        engine, vision = c.lock_drain_unload().effects
        forged = EffectExecutor(c, lambda e: EffectEvidence(e, True,
                                  (replace(released(e.resource), processes=ProcessObservation.NEVER_CREATED),)))
        result = forged.execute(engine)
        self.assertIs(result.completion.code, ResultCode.UNCERTAIN)
        self.assertIs(c.recovery, RecoveryState.FENCED)
        self.assertFalse(forged.execute(vision).dispatched)

    def test_teardown_rejects_different_scope_identity(self):
        from terminal.serve.lifecycle import RecoveryState, ResultCode
        from terminal.serve.lifecycle_executor import EffectExecutor
        c = self.make()
        self.reconcile(c, self.recover(c))
        c.unlock()
        effect, = c.load().effects
        runner = EffectExecutor(c, lambda e: EffectEvidence(e, True, (ready("engine"), released("vision"))))
        self.assertIs(runner.execute(effect).completion.code, ResultCode.OK)
        engine, vision = c.lock_drain_unload().effects
        wrong = replace(released("engine"), scope_identity="unrelated-scope")
        runner = EffectExecutor(c, lambda e: EffectEvidence(e, True, (wrong,)))
        self.assertIs(runner.execute(engine).completion.code, ResultCode.UNCERTAIN)
        self.assertIs(c.recovery, RecoveryState.FENCED)
        self.assertFalse(runner.execute(vision).dispatched)

    def test_recovery_rejects_never_created_for_previously_ready_scope(self):
        from terminal.serve.lifecycle import ProcessObservation, ResultCode
        from terminal.serve.lifecycle_executor import EffectExecutor
        c = self.make()
        self.reconcile(c, self.recover(c))
        c.unlock()
        spawn = c.load().effects[0]
        outcome = EffectEvidence(spawn, True, (ready("engine"), released("vision")))
        self.assertIs(EffectExecutor(c, lambda _: outcome).execute(spawn).completion.code, ResultCode.OK)
        c.report_effect_uncertain(spawn)
        owner = c.begin_effect_recovery()
        seal = c.seal_effect_recovery(owner)
        recovery = RecoveryEvidence(c.incarnation, seal, c.engine_generation, (
            replace(released("engine"), processes=ProcessObservation.NEVER_CREATED),
            released("vision"),
        ))
        self.assertIs(self.reconcile(c, recovery).code, ResultCode.REFUSED)

    def test_strict_recovery_requires_all_scopes_and_new_generation(self):
        from terminal.serve.lifecycle import ResultCode
        c = self.make()
        evidence = self.recover(c)
        self.assertIs(self.reconcile(c, replace(evidence, observations=(released("engine"),))).code,
                      ResultCode.REFUSED)
        self.assertIs(self.reconcile(c, evidence, engine_generation=0).code, ResultCode.REFUSED)
        self.assertIs(self.reconcile(c, evidence).code, ResultCode.OK)

    def test_replacement_does_not_unlock_before_reconciliation(self):
        from terminal.serve.lifecycle import ResultCode
        c = self.make()
        self.assertIs(c.unlock().code, ResultCode.REFUSED)
        self.assertTrue(c.manual_hold)
        self.assertIs(c.load().code, ResultCode.REFUSED)


if __name__ == "__main__":
    unittest.main()
