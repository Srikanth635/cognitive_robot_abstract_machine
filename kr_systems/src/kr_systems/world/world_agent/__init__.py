"""
Answers questions about CRAM's digital twin as it is now, in one place for all systems.

A question is one of CRAM's predicates, one of this package where CRAM has none, or a
query of the entity query language with any of them::

    world = WorldAgent(world=twin)
    world.prepare()
    world.ask(SupportedBy(supported=milk.root, supporting=table.root)).holds
"""

from __future__ import annotations

from kr_systems.world.world_agent.agent import WorldAgent, agent_for
from kr_systems.world.world_agent.earlier_steps import (
    CarrierBefore,
    ChangedDuring,
    KeptStep,
    PositionBefore,
)
from kr_systems.world.world_agent.exceptions import (
    AskedAboutAnotherWorld,
    AskingChangedTheWorld,
    NotThereBefore,
    SurfaceNotPrepared,
    WorldAgentError,
)
from kr_systems.world.world_agent.footing import HasWholeFootOn
from kr_systems.world.world_agent.grasps import (
    Approach,
    ApproachOf,
    FitsBetweenFingers,
    GraspedPart,
    GraspsOn,
    HasRoomForHand,
    InTheWayOfHand,
    OpenHand,
    ReachesIntoContents,
    ShareOfOpeningCovered,
    WidthBetweenFingers,
    LEVEL_BELOW_THE_TOP,
    ROOM_UNDER_THE_HAND,
    open_hand_of,
)
from kr_systems.world.world_agent.predicates import (
    DoorsOf,
    FillLevelGainSince,
    FreePlacesOn,
    HasMovedSince,
    HasRoomFor,
    IsHousingOf,
    IsOpen,
    IsUpright,
    OpeningOf,
    RestsOn,
    RiseSince,
    ShelvesOf,
    ShutDoorBefore,
    StandsOn,
    TiltOf,
)
from kr_systems.world.world_agent.places import (
    CarrierOf,
    DistanceBeside,
    GapBelow,
    IsShutAway,
    IsStraightAbove,
    MovesWith,
    PositionOf,
    RoomOf,
    StandsOpen,
)
from kr_systems.world.world_agent.reach import CanReach
from kr_systems.world.world_agent.recognition import (
    BodiesWithoutMeaning,
    IsRecognised,
    WhenToRecognise,
)
from kr_systems.world.world_agent.in_hand import IsInHand, ThingsInHands
from kr_systems.world.world_agent.robots import (
    CanDrive,
    DrivesWhileReaching,
    HandsOf,
    HasCamera,
    HeldBy,
    HighestReachOf,
    IsFree,
    OpeningWidthOf,
)
from kr_systems.world.world_agent.snapshot import Snapshot
from kr_systems.world.world_agent.taking_part import (
    CanAct,
    CanBeTaken,
    annotation_of,
    is_in_world,
)
from kr_systems.world.world_agent.things import (
    AnnotationsOf,
    Box,
    BoxAround,
    FillLevelOf,
    HangsFrom,
    HeightOfTopOf,
    KnownMassOf,
    MassDensityOf,
    MassOf,
    MaterialElasticityOf,
    NamesNotedOf,
    NotedOf,
    NotesOn,
    PartsOf,
    RoomInside,
    ShownColor,
    SlidingFrictionOf,
    WholesOf,
)
from kr_systems.world.world_agent.visibility import BodiesInViewOf, HiddenBy, IsVisible
from kr_systems.world.world_agent.getting_there import CanStandAt, HasWayTo
