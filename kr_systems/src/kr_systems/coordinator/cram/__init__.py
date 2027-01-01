"""
Connects the coordinator to the five systems, to physics, to the digital twin and to
Coraplex, for one action, whichever it is.
"""

from __future__ import annotations

from kr_systems.coordinator.cram.action.describing import (
    described,
    open_speeds,
    summary,
)
from kr_systems.coordinator.cram.systems.experts import (
    CausesExpert,
    FlanaganExpert,
    FollowingExpert,
    FramesExpert,
    ImageSchemasExpert,
    PropertiesExpert,
    all_five,
)
from kr_systems.coordinator.cram.grasping.holding import (
    WayOfHolding,
    WaysOfHolding,
    pick_up_as_decided,
)
from kr_systems.coordinator.cram.action.measuring import (
    Observable,
    WorldBefore,
    simulation_without_forces,
)
from kr_systems.coordinator.cram.action.one_action import OneAction, PuttingAway
from kr_systems.coordinator.cram.action.candidates import Candidates
from kr_systems.coordinator.cram.systems.physics import (
    PhysicsGuard,
    PhysicsTopic,
    SettingName,
    SpeedField,
)
from kr_systems.coordinator.cram.placing.places import PlacesFromCoordinator
from kr_systems.coordinator.cram.placing.spots import Side, SpotInWords
from kr_systems.coordinator.cram.systems.structures import (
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
    IsWithinReach,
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
from kr_systems.coordinator.cram.action.ways import Helpers, NumberName, Way, WayName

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
    "FollowingExpert",
    "FramesExpert",
    "HandOverTheOpening",
    "HasRoom",
    "HasRoomForTheHand",
    "HazardAround",
    "Helpers",
    "ImageSchemasExpert",
    "IsAtHand",
    "IsOpen",
    "IsWithinReach",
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
