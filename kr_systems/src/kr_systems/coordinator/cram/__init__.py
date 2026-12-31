"""
Connects the coordinator to the five systems, to physics, to the digital twin and to
Coraplex, for one action, whichever it is.
"""

from __future__ import annotations

from kr_systems.coordinator.cram.describing import described, open_speeds, summary
from kr_systems.coordinator.cram.experts import (
    CausesExpert,
    FlanaganExpert,
    FramesExpert,
    ImageSchemasExpert,
    PropertiesExpert,
    all_five,
)
from kr_systems.coordinator.cram.holding import WayOfHolding, WaysOfHolding, pick_up_as_decided
from kr_systems.coordinator.cram.measuring import (
    Observable,
    WorldBefore,
    simulation_without_forces,
)
from kr_systems.coordinator.cram.one_action import OneAction, PuttingAway
from kr_systems.coordinator.cram.candidates import Candidates
from kr_systems.coordinator.cram.physics import PhysicsGuard, PhysicsTopic, SettingName, SpeedField
from kr_systems.coordinator.cram.places import PlacesFromCoordinator
from kr_systems.coordinator.cram.spots import Side, SpotInWords
from kr_systems.coordinator.cram.structures import (
    CanTakeMore,
    ConditionOf,
    CorrectionOf,
    DispositionOf,
    FingerInTheContents,
    FitsBetweenTheFingers,
    HandOverTheOpening,
    HasRoom,
    HasRoomForTheHand,
    HazardAround,
    IsAtHand,
    IsOpen,
    MechanismOf,
    PhaseOf,
    QuantityOf,
    RuleOf,
    SceneOf,
    SchemaOf,
    ShownVariable,
    SlotFiller,
    VariableIs,
)
from kr_systems.coordinator.cram.ways import Helpers, NumberName, Way, WayName

__all__ = [
    "CanTakeMore",
    "Candidates",
    "CausesExpert",
    "ConditionOf",
    "CorrectionOf",
    "DispositionOf",
    "FingerInTheContents",
    "FitsBetweenTheFingers",
    "FlanaganExpert",
    "FramesExpert",
    "HandOverTheOpening",
    "HasRoom",
    "HasRoomForTheHand",
    "HazardAround",
    "Helpers",
    "ImageSchemasExpert",
    "IsAtHand",
    "IsOpen",
    "MechanismOf",
    "NumberName",
    "Observable",
    "OneAction",
    "PhaseOf",
    "PhysicsGuard",
    "PhysicsTopic",
    "PlacesFromCoordinator",
    "PropertiesExpert",
    "PuttingAway",
    "QuantityOf",
    "RuleOf",
    "SceneOf",
    "SchemaOf",
    "ShownVariable",
    "Side",
    "SlotFiller",
    "SettingName",
    "SpeedField",
    "SpotInWords",
    "VariableIs",
    "Way",
    "WayName",
    "WayOfHolding",
    "WaysOfHolding",
    "WorldBefore",
    "all_five",
    "described",
    "open_speeds",
    "pick_up_as_decided",
    "simulation_without_forces",
    "summary",
]
