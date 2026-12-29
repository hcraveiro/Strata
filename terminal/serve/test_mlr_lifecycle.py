"""Deterministic tests for the inactive MLR lifecycle coordinator."""

import unittest

from terminal.serve.lifecycle import (
    Admission,
    Fence,
    LifecycleCoordinator,
    Limits,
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
    coordinator = LifecycleCoordinator(limits=Limits(4, 20, 2), clock=clock, **kwargs)
    return coordinator, clock


def loaded(**kwargs):
    return make(residency=Residency.LOADED, resource=ResourceState.OWNED, **kwargs)


def issue_load(coordinator):
    result = coordinator.load()
    assert result.code is ResultCode.PENDING
    effect = result.effects[0]
    assert coordinator.authorize_spawn(effect).code is ResultCode.PENDING
    return effect



class LifecycleCoordinatorTests(unittest.TestCase):
    def test_state_dimensions_and_initial_invariants(self):
        c, _ = make()
        s = c.snapshot()
        assert s["service"] is ServiceAvailability.READY
        assert s["residency"] is Residency.UNLOADED
        assert s["admission"] is Admission.OPEN
        assert s["resource"] is ResourceState.NOT_OWNED
        assert s["recovery"] is RecoveryState.RECONCILED
        assert s["queued"] == s["queued_bytes"] == s["in_flight"] == 0


    def test_explicit_load_and_fence_authorization(self):
        c, _ = make()
        effect = c.load().effects[0]
        c.set_fences(fence=Fence(thermal_ok=False))
        assert c.authorize_spawn(effect).code is ResultCode.REFUSED
        assert c.residency is Residency.UNLOADED
        assert c.resource is ResourceState.NOT_OWNED


    def test_load_explicit_during_lock_refused(self):
        c, _ = make()
        assert c.lock().code is ResultCode.OK
        assert c.load().code is ResultCode.REFUSED


    def test_concurrent_load_coalesces(self):
        c, _ = make()
        first = c.load()
        second = c.load()
        assert len(first.effects) == 1
        assert second.code is ResultCode.PENDING
        assert not second.effects
        assert second.operation_id == first.operation_id


    def test_unlock_without_queue_does_not_load_and_repeated_unlock_is_safe(self):
        c, _ = make()
        c.lock()
        assert c.unlock().code is ResultCode.OK
        assert c.residency is Residency.UNLOADED
        assert c.operation is None
        assert c.unlock().code is ResultCode.OK


    def test_unlock_with_queue_coalesces_single_load(self):
        c, _ = make()
        c.lock()
        assert c.request("a", 3, 30).code is ResultCode.PENDING
        result = c.unlock()
        assert len(result.effects) == 1
        assert result.effects[0].kind == "spawn"
        assert c.residency is Residency.LOADING
        assert c.unlock().effects == ()


    def test_load_authorization_race_with_lock_cancels_before_spawn(self):
        c, _ = make()
        c.request("a", 2, 30)
        effect = c.operation and next(iter(c._valid_queued()))
        assert effect is not None
        spawn = c.operation
        c.lock()
        result = c.authorize_spawn(type("E", (), {"operation_id": spawn.operation_id,
                                                "generation": spawn.generation})())
        assert result.code is ResultCode.REFUSED
        assert c.manual_hold and c.residency is Residency.UNLOADED


    def test_lock_during_emitted_load_reconciles_without_admission(self):
        c, _ = make()
        load_effect = c.load().effects[0]
        assert c.authorize_spawn(load_effect).code is ResultCode.PENDING
        c.lock()
        result = c.spawn_complete(load_effect, success=True, resource_acquired=True)
        assert result.code is ResultCode.OK
        assert c.residency is Residency.LOADED
        assert c.admission is Admission.CLOSED
        assert c.manual_hold
        assert c.request("x", 1, 30).code is ResultCode.PENDING
        assert c.tickets["x"].state is TicketState.QUEUED


    def test_spawn_failure_does_not_replay_ticket(self):
        c, _ = make()
        c.request("a", 2, 30)
        effect = c.operation
        assert effect is not None
        from terminal.serve.lifecycle import Effect
        spawn = Effect("spawn", effect.operation_id, effect.generation, tuple(effect.requested))
        c.authorize_spawn(spawn)
        assert c.spawn_complete(spawn, success=False, resource_acquired=False).code is ResultCode.FAILED
        assert c.tickets["a"].state is TicketState.QUEUED
        assert c.operation is None


    def test_admission_and_lock_are_serialized(self):
        c, _ = loaded()
        assert c.request("first", 2, 30).code is ResultCode.OK
        assert c.lock().code is ResultCode.OK
        assert c.request("parked", 2, 30).code is ResultCode.PENDING
        assert c.tickets["parked"].state is TicketState.QUEUED
        assert c.tickets["first"].state is TicketState.ADMITTED


    def test_unload_closes_admission_then_allows_on_demand_load(self):
        c, _ = loaded()
        result = c.unload()
        assert c.admission is Admission.CLOSED
        assert c.request("parked", 2, 30).code is ResultCode.PENDING
        op = result.operation_id
        for effect in result.effects:
            final = c.teardown_complete(effect, success=True, resource_released=True)
        assert final.code is ResultCode.PENDING or final.code is ResultCode.OK
        assert c.residency is Residency.LOADING
        assert c.operation is not None and c.operation.kind == "load"
        assert c.manual_hold is False
        assert op != c.operation.operation_id


    def test_lock_drain_waits_only_for_admitted_tickets(self):
        c, _ = loaded()
        c.request("active", 2, 30)
        c.lock_drain_unload()
        assert c.operation.phase == "draining"
        c.request("parked", 2, 30)
        assert c.drain_progress().code is ResultCode.PENDING
        c.complete_ticket("active", generation=c.engine_generation, success=True)
        result = c.drain_progress()
        assert result.code is ResultCode.PENDING
        assert result.effects and {e.resource for e in result.effects} == {"engine", "vision"}
        assert c.tickets["parked"].state is TicketState.QUEUED


    def test_lock_drain_unload_success_requires_both_releases(self):
        c, _ = loaded()
        result = c.lock_drain_unload()
        assert c.manual_hold and c.admission is Admission.CLOSED
        assert result.code is ResultCode.PENDING
        first, second = result.effects
        assert c.teardown_complete(first, success=True, resource_released=True).code is ResultCode.PENDING
        done = c.teardown_complete(second, success=True, resource_released=True)
        assert done.code is ResultCode.OK
        assert c.residency is Residency.UNLOADED
        assert c.resource is ResourceState.NOT_OWNED
        assert c.manual_hold


    def test_drain_timeout_retains_hold_and_unlock_conflicts_mid_transition(self):
        c, _ = loaded()
        c.request("active", 1, 30)
        operation = c.lock_drain_unload().operation_id
        assert c.unlock().code is ResultCode.CONFLICT
        assert c.drain_timeout(operation).code is ResultCode.FAILED
        assert c.manual_hold and c.admission is Admission.CLOSED
        assert c.unlock().code is ResultCode.OK


    def test_partial_teardown_and_vision_failure_fence_resources(self):
        c, _ = loaded()
        result = c.lock_drain_unload()
        c.teardown_complete(result.effects[0], success=True, resource_released=True)
        failed = c.teardown_complete(result.effects[1], success=False, resource_released=False)
        assert failed.code is ResultCode.FAILED
        assert c.manual_hold
        assert c.residency is Residency.UNKNOWN
        assert c.resource is ResourceState.UNKNOWN
        assert c.recovery is RecoveryState.FENCED
        assert c.load().code is ResultCode.REFUSED


    def test_unload_failure_never_claims_success_or_sets_hold(self):
        c, _ = loaded()
        result = c.unload()
        c.teardown_complete(result.effects[0], success=True, resource_released=True)
        failure = c.teardown_complete(result.effects[1], success=False, resource_released=False)
        assert failure.code is ResultCode.FAILED
        assert not c.manual_hold
        assert c.residency is Residency.UNKNOWN
        assert c.admission is Admission.CLOSED
        assert c.load().code is ResultCode.REFUSED


    def test_new_request_cannot_bypass_older_queued_ticket(self):
        c, _ = loaded()
        c.request("active-1", 1, 30)
        c.request("active-2", 1, 30)
        c.request("older", 1, 30)
        c.complete_ticket("active-1", generation=c.engine_generation, success=True)
        c.request("newer", 1, 30)
        assert c.admit_next().ticket_id == "older"

    def test_queue_saturation_aggregate_bytes_fifo_and_accounting(self):
        c, _ = make()
        c.lock()
        assert c.request("a", 12, 30).code is ResultCode.PENDING
        assert c.request("b", 8, 30).code is ResultCode.PENDING
        assert c.request("c", 1, 30).code is ResultCode.FULL
        assert c.queued_bytes == 20 and c.queued_count == 2
        c.unlock()
        # The load is in progress; tickets are not admitted until load completion.
        from terminal.serve.lifecycle import Effect
        op = c.operation
        spawn = Effect("spawn", op.operation_id, op.generation, tuple(op.requested))
        c.authorize_spawn(spawn)
        c.spawn_complete(spawn, success=True, resource_acquired=True)
        assert c.admit_next().ticket_id == "a"
        assert c.admit_next().ticket_id == "b"
        assert c.admit_next().code is ResultCode.FULL
        assert c.queued_bytes == 0


    def test_in_flight_cancellation_waits_for_confirmed_terminal_result(self):
        c, _ = loaded()
        c.request("active", 1, 30)
        assert c.cancel("active").code is ResultCode.PENDING
        assert c.in_flight == 1
        assert c.cancel("active").code is ResultCode.PENDING
        c.complete_ticket("active", generation=c.engine_generation, success=False, cancelled=True)
        assert c.tickets["active"].state is TicketState.CANCELLED
        assert c.in_flight == 0

    def test_cancel_and_deadline_expiry_remove_queue_accounting_once(self):
        c, clock = make()
        c.lock()
        c.request("a", 5, 11)
        c.request("b", 4, 30)
        assert c.cancel("a").code is ResultCode.OK
        assert c.cancel("a").code is ResultCode.CONFLICT
        clock.advance(21)
        c.expire()
        assert c.tickets["b"].state is TicketState.EXPIRED
        assert c.queued_count == 0 and c.queued_bytes == 0


    def test_all_demand_cancelled_before_spawn_prevents_load(self):
        c, _ = make()
        c.lock()
        c.request("a", 1, 30)
        c.unlock()
        op = c.operation
        assert op is not None
        c.cancel("a")
        result = c.cancel_before_effect(op.operation_id)
        assert result.code is ResultCode.OK
        assert c.residency is Residency.UNLOADED
        assert c.operation is None


    def test_explicit_load_is_not_cancelled_when_queue_is_empty(self):
        c, _ = make()
        effect = c.load().effects[0]
        assert c.cancel_before_effect(effect.operation_id).code is ResultCode.PENDING


    def test_duplicate_and_stale_completion_fail_closed(self):
        from terminal.serve.lifecycle import Effect

        c, _ = loaded()
        result = c.unload()
        effect = result.effects[0]
        assert c.teardown_complete(effect, success=True, resource_released=True).code is ResultCode.PENDING
        assert c.teardown_complete(effect, success=True, resource_released=True).code is ResultCode.CONFLICT
        final_effect = result.effects[1]
        assert c.teardown_complete(final_effect, success=True, resource_released=True).code is ResultCode.OK
        assert c.teardown_complete(effect, success=True, resource_released=True).code is ResultCode.CONFLICT
        assert c.resource is ResourceState.NOT_OWNED
        stale_effect = Effect("teardown", "old-operation", 0, resource="engine")
        stale = c.teardown_complete(stale_effect, success=True, resource_released=True)
        assert stale.code is ResultCode.STALE
        assert c.resource is ResourceState.UNKNOWN and c.recovery is RecoveryState.FENCED


    def test_generation_mismatch_fences_without_starting_new_generation(self):
        c, _ = loaded()
        result = c.unload()
        effect = result.effects[0]
        c.engine_generation += 1
        assert c.teardown_complete(effect, success=True, resource_released=True).code is ResultCode.STALE
        assert c.residency is Residency.UNKNOWN
        assert c.recovery is RecoveryState.FENCED


    def test_unknown_resource_and_recovery_hold_fail_closed(self):
        c, _ = make(residency=Residency.UNKNOWN, resource=ResourceState.UNKNOWN,
                recovery=RecoveryState.UNKNOWN)
        assert c.load().code is ResultCode.REFUSED
        assert c.lock_drain_unload().code is ResultCode.REFUSED
        assert c.manual_hold


    def test_recovered_persisted_hold_prevents_automatic_spawn(self):
        c, _ = make()
        c.reconcile(manual_hold=True, residency=Residency.UNLOADED, resource=ResourceState.NOT_OWNED,
                recovery=RecoveryState.RECONCILED, engine_generation=7)
        c.request("a", 1, 30)
        assert c.operation is None
        assert c.unlock().effects
        assert c.engine_generation == 7


    def test_thermal_preflight_and_recovery_fences_block_unlock_load(self):
        c, _ = make()
        c.lock()
        c.request("a", 1, 30)
        c.set_fences(fence=Fence(thermal_ok=False, preflight_ok=True), recovery=RecoveryState.RECOVERING)
        result = c.unlock()
        assert result.code is ResultCode.REFUSED
        assert c.operation is None
        assert c.admission is Admission.CLOSED


    def test_ticket_generation_mismatch_is_uncertain_and_fences_admission(self):
        c, _ = loaded()
        c.request("a", 1, 30)
        result = c.complete_ticket("a", generation=c.engine_generation + 1, success=True)
        assert result.code is ResultCode.STALE
        assert c.tickets["a"].state is TicketState.UNCERTAIN
        assert c.admission is Admission.CLOSED
        assert c.recovery is RecoveryState.FENCED

    def test_uncertain_ticket_is_terminal_and_not_replayed(self):
        c, _ = loaded()
        c.request("a", 1, 30)
        assert c.complete_ticket("a", generation=c.engine_generation, success=False, uncertain=True).code is ResultCode.OK
        assert c.tickets["a"].state is TicketState.UNCERTAIN
        assert c.admit_next().code is ResultCode.REFUSED


    def test_repeated_lock_does_not_unload_and_unlock_conflict_is_explicit(self):
        c, _ = loaded()
        c.lock()
        assert c.lock().code is ResultCode.OK
        assert c.residency is Residency.LOADED
        combined = c.lock_drain_unload()
        assert combined.code is ResultCode.PENDING
        assert c.unlock().code is ResultCode.CONFLICT


    def test_service_and_unknown_states_are_not_load_authorized(self):
        c, _ = make(service=ServiceAvailability.UNKNOWN)
        assert c.load().code is ResultCode.REFUSED
        c.reconcile(manual_hold=False, residency=Residency.UNLOADED, resource=ResourceState.NOT_OWNED,
                recovery=RecoveryState.UNKNOWN, engine_generation=1)
        assert c.load().code is ResultCode.REFUSED


    def test_legacy_server_source_is_not_wired_or_modified(self):
        from pathlib import Path

        source = Path(__file__).with_name("server.py").read_text(encoding="utf-8")
        assert "LifecycleCoordinator" not in source
        assert "mlr_lifecycle" not in source
