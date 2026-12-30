"""Offline physical-evidence contract, not an OS probe or containment authority.

A trusted future probe must identify the entire owned scope (including every
native helper/descendant) and independently verify process and resource state.
Neither PID absence nor free-memory telemetry alone satisfies this contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .lifecycle import Effect


class ProcessObservation(Enum):
    READY = "ready"
    TERMINATED = "terminated"
    NEVER_CREATED = "never_created"
    UNKNOWN = "unknown"
    PROBE_FAILED = "probe_failed"


class OwnershipObservation(Enum):
    OWNED = "owned"
    RELEASED = "released"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ScopeObservation:
    resource: str
    scope_identity: str
    processes: ProcessObservation
    ownership: OwnershipObservation
    complete_scope: bool

    def is_valid(self) -> bool:
        return (self.resource in ("engine", "vision")
                and isinstance(self.scope_identity, str)
                and 0 < len(self.scope_identity) <= 256
                and isinstance(self.processes, ProcessObservation)
                and isinstance(self.ownership, OwnershipObservation)
                and self.complete_scope is True)

    def released(self) -> bool:
        return (self.is_valid() and self.ownership is OwnershipObservation.RELEASED
                and self.processes in (ProcessObservation.TERMINATED,
                                       ProcessObservation.NEVER_CREATED))

    def ready(self) -> bool:
        return (self.is_valid() and self.processes is ProcessObservation.READY
                and self.ownership is OwnershipObservation.OWNED)


@dataclass(frozen=True)
class EffectEvidence:
    effect: Effect
    success: bool
    observations: tuple[ScopeObservation, ...]


@dataclass(frozen=True)
class RecoveryEvidence:
    incarnation: str
    seal: object
    observed_generation: int
    observations: tuple[ScopeObservation, ...]


def _scopes(observations, expected):
    if type(observations) is not tuple or len(observations) != len(expected):
        return None
    scopes = {}
    for observation in observations:
        if type(observation) is not ScopeObservation or not observation.is_valid():
            return None
        if observation.resource not in expected or observation.resource in scopes:
            return None
        scopes[observation.resource] = observation
    return scopes


def classify_effect(effect: Effect, evidence: EffectEvidence) -> tuple[bool, bool] | None:
    """Derive legacy completion flags only from coherent scope evidence."""
    if type(evidence) is not EffectEvidence or evidence.effect != effect or type(evidence.success) is not bool:
        return None
    if effect.kind == "spawn" and effect.resource is None:
        scopes = _scopes(evidence.observations, ("engine", "vision"))
        if scopes is None:
            return None
        engine, vision = scopes["engine"], scopes["vision"]
        if evidence.success and engine.ready() and (vision.ready() or vision.released()):
            return True, True
        if not evidence.success and engine.released() and vision.released():
            return False, False
    elif effect.kind == "teardown" and effect.resource in ("engine", "vision"):
        scopes = _scopes(evidence.observations, (effect.resource,))
        if scopes is not None and evidence.success and scopes[effect.resource].released():
            return True, True
    return None


def verified_unloaded_recovery(evidence: RecoveryEvidence, *, incarnation: str,
                               seal: object, generation: int) -> bool:
    """Validate binding and coverage, never independently attest physical truth."""
    if (type(evidence) is not RecoveryEvidence or seal is None or evidence.seal is not seal
            or evidence.incarnation != incarnation or type(evidence.observed_generation) is not int
            or evidence.observed_generation != generation):
        return False
    scopes = _scopes(evidence.observations, ("engine", "vision"))
    return scopes is not None and all(scope.released() for scope in scopes.values())
