"""Deterministic R0/R1 regression tests for the inactive MLR coordinator."""

from threading import Barrier, Thread
import unittest

from terminal.serve.lifecycle import (
    Admission,
    Effect,
    EffectReceipt,
    Fence,
    LifecycleCoordinator,
    Limits,
    OperationPhase,
    RecoveryState,
    Residency,
    ResourceState,
    ResultCode,
    ServiceAvailability,
    TicketState,
)


class Clock:
    def __init__(self):
        self.now = 10.0

    def __call__(self):
        return self.now

    def advance(self, amount):
        self.now += amount


def make(**kwargs):
    clock = Clock()
    return LifecycleCoordinator(limits=Limits(4, 20, 2, 4, 4), clock=clock, **kwargs), clock


def loaded(**kwargs):
    return make(residency=Residency.LOADED, resource=ResourceState.OWNED, **kwargs)


def reserve_spawn(coordinator, *, explicit=True):
    result = coordinator.load() if explicit else coordinator.request("demand", 1, 100)
    effect = result.effects[0]
    return effect


def start_spawn(coordinator, effect):
    result = coordinator.authorize_spawn(effect)
    assert result.code is ResultCode.PENDING
    assert coordinator.spawn_started(effect).code is ResultCode.PENDING


def start_teardown(coordinator, result):
    for effect in result.effects:
        assert coordinator.authorize_teardown(effect).code is ResultCode.PENDING
        assert coordinator.teardown_started(effect).code is ResultCode.PENDING


def finish_teardown(coordinator, result, *, success=True, released=True):
    start_teardown(coordinator, result)
    final = None
    for effect in result.effects:
        final = coordinator.teardown_complete(effect, success=success, resource_released=released)
    return final


class LifecycleCoordinatorTests(unittest.TestCase):
    def test_state_dimensions_and_initial_invariants(self):
        c, _ = make()
        state = c.snapshot()
        self.assertIs(state["service"], ServiceAvailability.READY)
        self.assertIs(state["residency"], Residency.UNLOADED)
        self.assertIs(state["admission"], Admission.OPEN)
        self.assertIs(state["resource"], ResourceState.NOT_OWNED)
        self.assertIs(state["recovery"], RecoveryState.RECONCILED)
        self.assertEqual((state["queued"], state["queued_bytes"], state["in_flight"]), (0, 0, 0))

    def test_explicit_load_and_fence_authorization(self):
        c, _ = make()
        effect = c.load().effects[0]
        c.set_fences(fence=Fence(thermal_ok=False))
        self.assertIs(c.authorize_spawn(effect).code, ResultCode.REFUSED)
        self.assertIs(c.residency, Residency.UNLOADED)
        self.assertIs(c.resource, ResourceState.NOT_OWNED)

    def test_load_explicit_during_lock_refused(self):
        c, _ = make()
        c.lock()
        self.assertIs(c.load().code, ResultCode.REFUSED)

    def test_concurrent_load_coalesces(self):
        c, _ = make()
        first = c.load()
        second = c.load()
        self.assertEqual(len(first.effects), 1)
        self.assertIs(second.code, ResultCode.PENDING)
        self.assertEqual(second.effects, ())
        self.assertEqual(second.operation_id, first.operation_id)

    def test_unlock_without_queue_does_not_load_and_repeated_unlock_is_safe(self):
        c, _ = make()
        c.lock()
        self.assertIs(c.unlock().code, ResultCode.OK)
        self.assertIs(c.residency, Residency.UNLOADED)
        self.assertIsNone(c.operation)
        self.assertIs(c.unlock().code, ResultCode.OK)

    def test_unlock_with_queue_coalesces_single_load(self):
        c, _ = make()
        c.lock()
        c.request("a", 3, 30)
        result = c.unlock()
        self.assertEqual(len(result.effects), 1)
        self.assertEqual(result.effects[0].kind, "spawn")
        self.assertIs(c.residency, Residency.LOADING)
        self.assertEqual(c.unlock().effects, ())

    def test_load_authorization_race_with_lock_cancels_before_authorization(self):
        c, _ = make()
        effect = reserve_spawn(c, explicit=False)
        c.lock()
        result = c.authorize_spawn(effect)
        self.assertIs(result.code, ResultCode.REFUSED)
        self.assertTrue(c.manual_hold)
        self.assertIs(c.residency, Residency.UNLOADED)

    def test_lock_during_started_load_reconciles_without_admission(self):
        c, _ = make()
        effect = c.load().effects[0]
        start_spawn(c, effect)
        c.lock()
        self.assertIs(c.spawn_complete(effect, success=True, resource_acquired=True).code, ResultCode.OK)
        self.assertIs(c.residency, Residency.LOADED)
        self.assertIs(c.admission, Admission.CLOSED)
        self.assertTrue(c.manual_hold)
        self.assertIs(c.request("x", 1, 30).code, ResultCode.PENDING)
        self.assertIs(c.tickets["x"].state, TicketState.QUEUED)

    def test_lock_then_unlock_during_authorized_load_restores_final_admission(self):
        c, _ = make()
        effect = c.load().effects[0]
        self.assertIs(c.authorize_spawn(effect).code, ResultCode.PENDING)
        c.lock()
        self.assertIs(c.unlock().code, ResultCode.OK)
        self.assertIs(c.spawn_started(effect).code, ResultCode.PENDING)
        self.assertIs(c.spawn_complete(effect, success=True, resource_acquired=True).code, ResultCode.OK)
        self.assertFalse(c.manual_hold)
        self.assertIs(c.admission, Admission.OPEN)

    def test_spawn_failure_does_not_replay_ticket_and_requires_reconcile(self):
        c, _ = make()
        effect = reserve_spawn(c, explicit=False)
        start_spawn(c, effect)
        result = c.spawn_complete(effect, success=False, resource_acquired=False)
        self.assertIs(result.code, ResultCode.FAILED)
        self.assertEqual(result.operation_id, effect.operation_id)
        self.assertIs(c.tickets["demand"].state, TicketState.QUEUED)
        self.assertIs(c.recovery, RecoveryState.RECOVERING)
        self.assertIs(c.load().code, ResultCode.REFUSED)

    def test_admission_and_lock_are_serialized(self):
        c, _ = loaded()
        self.assertIs(c.request("first", 2, 30).code, ResultCode.OK)
        c.lock()
        self.assertIs(c.request("parked", 2, 30).code, ResultCode.PENDING)
        self.assertIs(c.tickets["parked"].state, TicketState.QUEUED)
        self.assertIs(c.tickets["first"].state, TicketState.ADMITTED)

    def test_unload_closes_admission_then_starts_follow_up_load(self):
        c, _ = loaded()
        c.lock()
        c.unlock()
        result = c.unload()
        self.assertIs(c.admission, Admission.CLOSED)
        c.request("parked", 2, 30)
        final = finish_teardown(c, result)
        self.assertIs(final.code, ResultCode.OK)
        self.assertEqual(final.operation_id, result.operation_id)
        self.assertIsNotNone(final.follow_up_operation_id)
        self.assertEqual(final.effects[0].operation_id, final.follow_up_operation_id)
        recorded = c.operation_result(result.operation_id)
        self.assertEqual(recorded.operation_id, result.operation_id)
        self.assertEqual(recorded.follow_up_operation_id, final.follow_up_operation_id)
        self.assertIs(c.residency, Residency.LOADING)
        self.assertFalse(c.manual_hold)

    def test_lock_drain_waits_only_for_admitted_tickets(self):
        c, _ = loaded()
        c.request("active", 2, 30)
        c.lock_drain_unload()
        self.assertIs(c.operation.phase, OperationPhase.DRAINING)
        c.request("parked", 2, 30)
        self.assertIs(c.drain_progress().code, ResultCode.PENDING)
        c.complete_ticket("active", generation=c.engine_generation, success=True)
        result = c.drain_progress()
        self.assertIs(result.code, ResultCode.PENDING)
        self.assertEqual({e.resource for e in result.effects}, {"engine", "vision"})
        self.assertIs(c.tickets["parked"].state, TicketState.QUEUED)

    def test_lock_drain_unload_success_requires_both_releases(self):
        c, _ = loaded()
        result = c.lock_drain_unload()
        self.assertTrue(c.manual_hold)
        self.assertIs(c.admission, Admission.CLOSED)
        self.assertIs(finish_teardown(c, result).code, ResultCode.OK)
        self.assertIs(c.residency, Residency.UNLOADED)
        self.assertIs(c.resource, ResourceState.NOT_OWNED)
        self.assertTrue(c.manual_hold)

    def test_drain_timeout_retains_hold_and_unlock_conflicts_mid_transition(self):
        c, _ = loaded()
        c.request("active", 1, 30)
        operation_id = c.lock_drain_unload().operation_id
        self.assertIs(c.unlock().code, ResultCode.CONFLICT)
        result = c.drain_timeout(operation_id)
        self.assertIs(result.code, ResultCode.FAILED)
        self.assertEqual(result.operation_id, operation_id)
        self.assertTrue(c.manual_hold)
        self.assertIs(c.admission, Admission.CLOSED)
        self.assertIs(c.unlock().code, ResultCode.OK)

    def test_partial_teardown_and_vision_failure_fence_resources(self):
        c, _ = loaded()
        result = c.lock_drain_unload()
        start_teardown(c, result)
        c.teardown_complete(result.effects[0], success=True, resource_released=True)
        failed = c.teardown_complete(result.effects[1], success=False, resource_released=False)
        self.assertIs(failed.code, ResultCode.UNCERTAIN)
        self.assertTrue(c.manual_hold)
        self.assertIs(c.residency, Residency.UNKNOWN)
        self.assertIs(c.resource, ResourceState.UNKNOWN)
        self.assertIs(c.recovery, RecoveryState.FENCED)
        self.assertIs(c.load().code, ResultCode.REFUSED)

    def test_unload_failure_never_claims_success_or_sets_hold(self):
        c, _ = loaded()
        result = c.unload()
        start_teardown(c, result)
        c.teardown_complete(result.effects[0], success=True, resource_released=True)
        failure = c.teardown_complete(result.effects[1], success=False, resource_released=False)
        self.assertIs(failure.code, ResultCode.UNCERTAIN)
        self.assertFalse(c.manual_hold)
        self.assertIs(c.residency, Residency.UNKNOWN)
        self.assertIs(c.admission, Admission.CLOSED)

    def test_queue_saturation_aggregate_bytes_fifo_and_accounting(self):
        c, _ = make()
        c.lock()
        c.request("a", 12, 30)
        c.request("b", 8, 30)
        self.assertIs(c.request("c", 1, 30).code, ResultCode.FULL)
        self.assertEqual((c.queued_bytes, c.queued_count), (20, 2))
        c.unlock()
        effect = c.operation.effects["spawn"]
        start_spawn(c, effect)
        c.spawn_complete(effect, success=True, resource_acquired=True)
        self.assertEqual(c.admit_next().ticket_id, "a")
        self.assertEqual(c.admit_next().ticket_id, "b")
        self.assertIs(c.admit_next().code, ResultCode.FULL)
        self.assertEqual(c.queued_bytes, 0)

    def test_new_request_cannot_bypass_older_queued_ticket(self):
        c, _ = loaded()
        c.request("active-1", 1, 30)
        c.request("active-2", 1, 30)
        c.request("older", 1, 30)
        c.complete_ticket("active-1", generation=c.engine_generation, success=True)
        c.request("newer", 1, 30)
        self.assertEqual(c.admit_next().ticket_id, "older")

    def test_cancel_and_deadline_expiry_accounting(self):
        c, clock = make()
        c.lock()
        c.request("a", 5, 11)
        c.request("b", 4, 30)
        self.assertIs(c.cancel("a").code, ResultCode.OK)
        self.assertIs(c.cancel("a").code, ResultCode.NOT_FOUND)
        clock.advance(21)
        c.expire()
        self.assertIs(c.tickets["b"].state, TicketState.EXPIRED)
        self.assertEqual((c.queued_count, c.queued_bytes), (0, 0))

    def test_in_flight_expiry_requests_cancel_without_releasing_capacity(self):
        c, clock = loaded()
        c.request("active", 1, 11)
        clock.advance(2)
        result = c.expire()
        self.assertEqual(result.cancel_ticket_ids, ("active",))
        self.assertEqual(c.in_flight, 1)
        self.assertIs(c.tickets["active"].state, TicketState.ADMITTED)
        c.complete_ticket("active", generation=c.engine_generation, success=False, cancelled=True)
        self.assertEqual(c.in_flight, 0)
        self.assertIs(c.tickets["active"].state, TicketState.CANCELLED)

    def test_cancel_all_demand_before_authorization_prevents_spawn(self):
        c, _ = make()
        c.lock()
        c.request("a", 1, 30)
        c.unlock()
        operation_id = c.operation.operation_id
        c.cancel("a")
        self.assertIs(c.cancel_before_effect(operation_id).code, ResultCode.STALE)
        self.assertIs(c.operation_result(operation_id).code, ResultCode.OK)
        self.assertIs(c.residency, Residency.UNLOADED)
        self.assertIsNone(c.operation)

    def test_cancel_after_authorization_cannot_erase_operation(self):
        c, _ = make()
        effect = c.load().effects[0]
        c.authorize_spawn(effect)
        result = c.cancel_before_effect(effect.operation_id)
        self.assertIs(result.code, ResultCode.CONFLICT)
        self.assertIs(c.operation.phase, OperationPhase.AUTHORIZED)
        self.assertIs(c.resource, ResourceState.ACQUIRING)

    def test_duplicate_authorization_is_rejected(self):
        c, _ = make()
        effect = c.load().effects[0]
        self.assertIs(c.authorize_spawn(effect).code, ResultCode.PENDING)
        self.assertIs(c.authorize_spawn(effect).code, ResultCode.CONFLICT)

    def test_concurrent_authorization_is_one_shot_with_barrier(self):
        c, _ = make()
        effect = c.load().effects[0]
        barrier = Barrier(3)
        results = []

        def authorize():
            barrier.wait()
            results.append(c.authorize_spawn(effect).code)

        threads = [Thread(target=authorize), Thread(target=authorize)]
        for thread in threads:
            thread.start()
        barrier.wait()
        for thread in threads:
            thread.join()
        self.assertCountEqual(results, [ResultCode.PENDING, ResultCode.CONFLICT])

    def test_authorization_then_all_demand_cancelled_keeps_effect_reconcilable(self):
        c, _ = make()
        effect = c.request("demand", 1, 50).effects[0]
        self.assertIs(c.authorize_spawn(effect).code, ResultCode.PENDING)
        self.assertIs(c.cancel("demand").code, ResultCode.OK)
        self.assertIs(c.cancel_before_effect(effect.operation_id).code, ResultCode.CONFLICT)
        self.assertIs(c.operation.phase, OperationPhase.AUTHORIZED)
        self.assertIs(c.resource, ResourceState.ACQUIRING)
        c.spawn_started(effect)
        c.spawn_complete(effect, success=True, resource_acquired=True)
        self.assertIs(c.residency, Residency.LOADED)
        self.assertIs(c.tickets["demand"].state, TicketState.CANCELLED)

    def test_authorize_then_lock_and_reauthorization_preserves_uncertainty(self):
        c, _ = make()
        effect = c.load().effects[0]
        c.authorize_spawn(effect)
        c.lock()
        self.assertIs(c.authorize_spawn(effect).code, ResultCode.CONFLICT)
        self.assertIs(c.operation.phase, OperationPhase.AUTHORIZED)
        self.assertIs(c.residency, Residency.LOADING)
        self.assertIs(c.resource, ResourceState.ACQUIRING)

    def test_malformed_wrong_kind_wrong_resource_effects_fail_closed(self):
        c, _ = make()
        effect = c.load().effects[0]
        malformed = Effect("teardown", effect.operation_id, effect.generation, effect.ticket_ids, None)
        self.assertIs(c.authorize_spawn(malformed).code, ResultCode.STALE)
        self.assertIs(c.residency, Residency.UNKNOWN)
        c2, _ = loaded()
        teardown = c2.unload()
        wrong = Effect("teardown", teardown.operation_id, c2.engine_generation, (), "draft")
        self.assertIs(c2.authorize_teardown(wrong).code, ResultCode.STALE)
        self.assertIs(c2.recovery, RecoveryState.FENCED)
        c3, _ = make()
        spawn = c3.load().effects[0]
        wrong_kind = Effect("teardown", spawn.operation_id, spawn.generation, spawn.ticket_ids, None)
        self.assertIs(c3.spawn_complete(wrong_kind, success=True, resource_acquired=True).code, ResultCode.STALE)
        self.assertGreater(c3.unresolved_effect_count, 0)
        c4, _ = loaded()
        unload = c4.unload()
        wrong_resource = Effect("teardown", unload.operation_id, c4.engine_generation, (), "vision-draft")
        self.assertIs(c4.teardown_complete(wrong_resource, success=True, resource_released=True).code,
                      ResultCode.STALE)

    def test_duplicate_completion_and_conflicting_duplicate_receipt(self):
        c, _ = make()
        effect = c.load().effects[0]
        start_spawn(c, effect)
        self.assertIs(c.spawn_complete(effect, success=True, resource_acquired=True).code, ResultCode.OK)
        self.assertIs(c.spawn_complete(effect, success=True, resource_acquired=True).code, ResultCode.CONFLICT)
        self.assertIs(c.spawn_complete(effect, success=False, resource_acquired=False).code, ResultCode.UNCERTAIN)
        self.assertIs(c.recovery, RecoveryState.FENCED)

    def test_generation_mismatch_fences_without_new_generation_spawn(self):
        c, _ = loaded()
        result = c.unload()
        c.engine_generation += 1
        self.assertIs(c.authorize_teardown(result.effects[0]).code, ResultCode.STALE)
        self.assertIs(c.residency, Residency.UNKNOWN)
        self.assertIs(c.recovery, RecoveryState.FENCED)

    def test_unknown_resource_and_recovery_hold_fail_closed(self):
        c, _ = make(residency=Residency.UNKNOWN, resource=ResourceState.UNKNOWN,
                    recovery=RecoveryState.UNKNOWN)
        self.assertIs(c.load().code, ResultCode.REFUSED)
        self.assertIs(c.lock_drain_unload().code, ResultCode.REFUSED)
        self.assertTrue(c.manual_hold)

    def test_recovered_persisted_hold_prevents_automatic_spawn(self):
        c, _ = make()
        self.assertIs(c.reconcile(manual_hold=True, residency=Residency.UNLOADED,
                                  resource=ResourceState.NOT_OWNED, recovery=RecoveryState.RECONCILED,
                                  engine_generation=7).code, ResultCode.OK)
        c.request("a", 1, 30)
        self.assertIsNone(c.operation)
        self.assertIs(c.unlock().effects[0].kind, "spawn")
        self.assertEqual(c.engine_generation, 7)

    def test_thermal_and_preflight_fences_block_unlock_load_then_progress(self):
        c, _ = make()
        c.lock()
        c.request("a", 1, 30)
        c.set_fences(fence=Fence(thermal_ok=False))
        self.assertIs(c.unlock().code, ResultCode.OK)
        self.assertIsNone(c.operation)
        result = c.set_fences(fence=Fence(thermal_ok=True, preflight_ok=True))
        self.assertIs(result.code, ResultCode.PENDING)
        self.assertEqual(len(result.effects), 1)
        self.assertEqual(c.operation.kind, "load")
        self.assertEqual(c.set_fences(fence=Fence()).effects, ())

    def test_fence_clear_does_not_clear_recovery_unknown(self):
        c, _ = make(residency=Residency.UNKNOWN, resource=ResourceState.UNKNOWN,
                    recovery=RecoveryState.FENCED)
        self.assertIs(c.set_fences(fence=Fence()).code, ResultCode.OK)
        self.assertIs(c.recovery, RecoveryState.FENCED)
        self.assertIs(c.set_fences(recovery=RecoveryState.RECONCILED).code, ResultCode.REFUSED)
        self.assertIs(c.load().code, ResultCode.REFUSED)

    def test_stale_evidence_survives_matching_current_completion(self):
        c, _ = make()
        effect = c.load().effects[0]
        c.authorize_spawn(effect)
        c.spawn_started(effect)
        stale = Effect("spawn", "old-op", effect.generation, (), None)
        self.assertIs(c.spawn_complete(stale, success=True, resource_acquired=True).code, ResultCode.STALE)
        self.assertIs(c.spawn_complete(stale, success=True, resource_acquired=True).code, ResultCode.CONFLICT)
        result = c.spawn_complete(effect, success=True, resource_acquired=True)
        self.assertIs(result.code, ResultCode.UNCERTAIN)
        self.assertIs(c.residency, Residency.UNKNOWN)
        self.assertGreater(c.unresolved_effect_count, 0)

    def test_reconcile_during_authorized_spawn_requires_evidence(self):
        c, _ = make()
        effect = c.load().effects[0]
        c.authorize_spawn(effect)
        self.assertIs(c.reconcile(manual_hold=False, residency=Residency.UNLOADED,
                                  resource=ResourceState.NOT_OWNED, recovery=RecoveryState.RECONCILED,
                                  engine_generation=1).code, ResultCode.REFUSED)
        proof = EffectReceipt(effect, False, False)
        self.assertIs(c.reconcile(manual_hold=False, residency=Residency.UNLOADED,
                                  resource=ResourceState.NOT_OWNED, recovery=RecoveryState.RECONCILED,
                                  engine_generation=1, quiescence_proven=True,
                                  resolved_effects=(proof,)).code, ResultCode.OK)
        self.assertIsNone(c.operation)
        self.assertIs(c.residency, Residency.UNLOADED)

    def test_reconcile_during_teardown_requires_all_effect_resolution(self):
        c, _ = loaded()
        result = c.unload()
        start_teardown(c, result)
        self.assertIs(c.reconcile(manual_hold=False, residency=Residency.UNLOADED,
                                  resource=ResourceState.NOT_OWNED, recovery=RecoveryState.RECONCILED,
                                  engine_generation=1).code, ResultCode.REFUSED)
        receipts = tuple(EffectReceipt(e, True, True) for e in result.effects)
        resolved = c.reconcile(manual_hold=False, residency=Residency.UNLOADED,
                               resource=ResourceState.NOT_OWNED, recovery=RecoveryState.RECONCILED,
                               engine_generation=1, quiescence_proven=True, resolved_effects=receipts)
        self.assertIs(resolved.code, ResultCode.OK)
        self.assertIs(c.residency, Residency.UNLOADED)

    def test_reconcile_preserves_admitted_tickets_until_terminal_evidence(self):
        c, _ = loaded()
        c.request("active", 1, 50)
        self.assertIs(c.reconcile(manual_hold=False, residency=Residency.LOADED,
                                  resource=ResourceState.OWNED, recovery=RecoveryState.RECONCILED,
                                  engine_generation=0).code, ResultCode.REFUSED)
        self.assertIs(c.tickets["active"].state, TicketState.ADMITTED)
        self.assertIs(c.reconcile(manual_hold=False, residency=Residency.LOADED,
                                  resource=ResourceState.OWNED, recovery=RecoveryState.RECONCILED,
                                  engine_generation=0,
                                  terminal_tickets=(("active", TicketState.UNCERTAIN),)).code, ResultCode.OK)
        self.assertIs(c.tickets["active"].state, TicketState.UNCERTAIN)

    def test_generation_regression_is_rejected(self):
        c, _ = make(engine_generation=4)
        self.assertIs(c.reconcile(manual_hold=False, residency=Residency.UNLOADED,
                                  resource=ResourceState.NOT_OWNED, recovery=RecoveryState.RECONCILED,
                                  engine_generation=3).code, ResultCode.REFUSED)
        self.assertEqual(c.engine_generation, 4)

    def test_recovery_hold_and_insufficient_quiescence(self):
        c, _ = make()
        effect = c.load().effects[0]
        c.authorize_spawn(effect)
        c.operation_timeout(effect.operation_id)
        self.assertIs(c.recovery, RecoveryState.FENCED)
        self.assertIs(c.reconcile(manual_hold=True, residency=Residency.UNLOADED,
                                  resource=ResourceState.NOT_OWNED, recovery=RecoveryState.RECONCILED,
                                  engine_generation=1).code, ResultCode.REFUSED)
        proof = EffectReceipt(effect, False, False)
        result = c.reconcile(manual_hold=True, residency=Residency.UNLOADED,
                             resource=ResourceState.NOT_OWNED, recovery=RecoveryState.RECONCILED,
                             engine_generation=1, quiescence_proven=True, resolved_effects=(proof,))
        self.assertIs(result.code, ResultCode.OK)
        self.assertTrue(c.manual_hold)
        self.assertIs(c.admission, Admission.CLOSED)

    def test_teardown_timeout_is_uncertain_not_proof_of_release(self):
        c, _ = loaded()
        operation = c.unload()
        start_teardown(c, operation)
        result = c.operation_timeout(operation.operation_id)
        self.assertIs(result.code, ResultCode.UNCERTAIN)
        self.assertEqual(result.operation_id, operation.operation_id)
        self.assertIs(c.resource, ResourceState.UNKNOWN)
        self.assertIs(c.recovery, RecoveryState.FENCED)

    def test_partial_teardown_timeout_remains_unknown_after_one_release(self):
        c, _ = loaded()
        operation = c.unload()
        start_teardown(c, operation)
        first = operation.effects[0]
        c.teardown_complete(first, success=True, resource_released=True)
        result = c.operation_timeout(operation.operation_id)
        self.assertIs(result.code, ResultCode.UNCERTAIN)
        self.assertIs(c.residency, Residency.UNKNOWN)
        self.assertIs(c.resource, ResourceState.UNKNOWN)
        self.assertIs(c.recovery, RecoveryState.FENCED)
        self.assertGreater(c.unresolved_effect_count, 0)

    def test_reserved_teardown_timeout_can_cancel_without_physical_effect(self):
        c, _ = loaded()
        operation = c.unload()
        result = c.operation_timeout(operation.operation_id)
        self.assertIs(result.code, ResultCode.FAILED)
        self.assertIs(c.residency, Residency.LOADED)
        self.assertIs(c.resource, ResourceState.OWNED)
        self.assertEqual(result.operation_id, operation.operation_id)

    def test_load_timeout_before_authorization_is_terminal_and_bounded(self):
        c, _ = make()
        operation_ids = []
        for _ in range(12):
            operation = c.load()
            operation_ids.append(operation.operation_id)
            result = c.operation_timeout(operation.operation_id)
            self.assertIs(result.code, ResultCode.FAILED)
            self.assertEqual(result.operation_id, operation.operation_id)
        state = c.snapshot()
        self.assertEqual(state["operation_receipts"], 4)
        self.assertIsNone(c.operation_result(operation_ids[0]))
        self.assertIsNotNone(c.operation_result(operation_ids[-1]))

    def test_known_load_failure_requires_reconcile_then_resumes_valid_queue(self):
        c, _ = make()
        effect = c.request("queued", 1, 50).effects[0]
        start_spawn(c, effect)
        c.spawn_complete(effect, success=False, resource_acquired=False)
        self.assertIsNone(c.operation)
        self.assertIs(c.recovery, RecoveryState.RECOVERING)
        self.assertIs(c.set_fences(fence=Fence()).code, ResultCode.OK)
        self.assertIsNone(c.operation)
        result = c.reconcile(manual_hold=False, residency=Residency.UNLOADED,
                             resource=ResourceState.NOT_OWNED, recovery=RecoveryState.RECONCILED,
                             engine_generation=c.engine_generation)
        self.assertIs(result.code, ResultCode.PENDING)
        self.assertEqual(len(result.effects), 1)

    def test_unknown_snapshot_reconciliation_requires_quiescence_proof(self):
        c, _ = make(residency=Residency.UNKNOWN, resource=ResourceState.UNKNOWN,
                    recovery=RecoveryState.FENCED)
        refused = c.reconcile(manual_hold=False, residency=Residency.UNLOADED,
                              resource=ResourceState.NOT_OWNED, recovery=RecoveryState.RECONCILED,
                              engine_generation=0)
        self.assertIs(refused.code, ResultCode.REFUSED)
        accepted = c.reconcile(manual_hold=True, residency=Residency.UNLOADED,
                               resource=ResourceState.NOT_OWNED, recovery=RecoveryState.RECONCILED,
                               engine_generation=0, quiescence_proven=True)
        self.assertIs(accepted.code, ResultCode.OK)
        self.assertTrue(c.manual_hold)
        self.assertIs(c.admission, Admission.CLOSED)

    def test_load_timeout_after_authorization_is_uncertain(self):
        c, _ = make()
        effect = c.load().effects[0]
        c.authorize_spawn(effect)
        result = c.operation_timeout(effect.operation_id)
        self.assertIs(result.code, ResultCode.UNCERTAIN)
        self.assertIs(c.resource, ResourceState.UNKNOWN)
        self.assertEqual(result.operation_id, effect.operation_id)

    def test_stale_effect_overflow_is_bounded_and_requires_global_quiescence(self):
        c, _ = make()
        for index in range(20):
            stale = Effect("spawn", f"stale-{index}", 0)
            c.spawn_complete(stale, success=True, resource_acquired=True)
        state = c.snapshot()
        self.assertLessEqual(len(c._unresolved_effects), c.limits.max_operation_receipts)
        self.assertTrue(state["unresolved_overflow"])
        self.assertIs(c.load().code, ResultCode.REFUSED)
        refused = c.reconcile(manual_hold=True, residency=Residency.UNLOADED,
                              resource=ResourceState.NOT_OWNED, recovery=RecoveryState.RECONCILED,
                              engine_generation=0, quiescence_proven=True)
        self.assertIs(refused.code, ResultCode.REFUSED)
        accepted = c.reconcile(manual_hold=True, residency=Residency.UNLOADED,
                               resource=ResourceState.NOT_OWNED, recovery=RecoveryState.RECONCILED,
                               engine_generation=0, quiescence_proven=True, all_effects_resolved=True)
        self.assertIs(accepted.code, ResultCode.OK)
        self.assertFalse(c.snapshot()["unresolved_overflow"])

    def test_mixed_ticket_cycles_keep_active_and_terminal_state_bounded(self):
        c, clock = loaded()
        for index in range(18):
            ticket_id = f"cycle-{index}"
            mode = index % 3
            if mode == 0:
                c.request(ticket_id, 1, clock.now + 5)
                c.complete_ticket(ticket_id, generation=c.engine_generation, success=True)
            elif mode == 1:
                c.lock()
                c.request(ticket_id, 1, clock.now + 5)
                c.cancel(ticket_id)
                c.unlock()
            else:
                c.lock()
                c.request(ticket_id, 1, clock.now + 1)
                clock.advance(2)
                c.expire()
                c.unlock()
                clock.advance(2)
        state = c.snapshot()
        self.assertEqual(state["active_tickets"], 0)
        self.assertLessEqual(state["ticket_receipts"], c.limits.max_ticket_receipts)
        self.assertEqual((c.queued_count, c.queued_bytes, c.in_flight), (0, 0, 0))

    def test_ticket_and_operation_receipts_are_bounded(self):
        c, _ = make()
        c.lock()
        for i in range(20):
            ticket_id = f"t-{i}"
            c.request(ticket_id, 1, 100)
            c.cancel(ticket_id)
        state = c.snapshot()
        self.assertEqual(state["active_tickets"], 0)
        self.assertLessEqual(state["ticket_receipts"], 4)
        self.assertNotIn("t-0", c.tickets)
        self.assertIs(c.request("t-0", 1, 100).code, ResultCode.PENDING)

    def test_limits_and_request_values_reject_invalid_numeric_inputs(self):
        for values in ((0, 1, 1), (-1, 1, 1), (True, 1, 1), (1.5, 1, 1), (1, float("nan"), 1)):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    Limits(values[0], values[1], values[2])
        c, _ = make()
        for size in (0, -1, True, 1.5):
            self.assertIs(c.request(f"size-{size}", size, 30).code, ResultCode.REFUSED)
        for deadline in (float("nan"), float("inf"), float("-inf")):
            self.assertIs(c.request(f"deadline-{deadline}", 1, deadline).code, ResultCode.REFUSED)

    def test_no_automatic_replay_and_legacy_source_preserved(self):
        c, _ = make()
        effect = c.request("queued", 1, 30).effects[0]
        start_spawn(c, effect)
        c.spawn_complete(effect, success=False, resource_acquired=False)
        self.assertIs(c.tickets["queued"].state, TicketState.QUEUED)
        self.assertIsNone(c.operation)
        from pathlib import Path
        source = Path(__file__).with_name("server.py").read_text(encoding="utf-8")
        self.assertNotIn("LifecycleCoordinator", source)
        self.assertNotIn("mlr_lifecycle", source)


if __name__ == "__main__":
    unittest.main()
