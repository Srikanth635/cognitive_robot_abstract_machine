"""An action as a chain of motion phases and the events that end them, after Flanagan, Bowman and Johansson (2006).  See the README."""

from kr_systems import Claude, Evidence, IsHypothesis, NoAnswer, Prepared, SaidBy, Standing, StandingOf, Statement

from kr_systems.knowledge_systems.sensorimotor.actions import Carrying, MovingAndPickingUp, MovingAndPlacing, PickingAndPlacing, PickingUp, Placing, Pouring, Transporting
from kr_systems.knowledge_systems.sensorimotor.comparing import advice, compare, look_before
from kr_systems.knowledge_systems.sensorimotor.events import (
    Belief,
    ContactBroken,
    ContactMade,
    Correction,
    Expectation,
    FlowBegins,
    FlowEnds,
    ForceChange,
    GoalStateReached,
    GraspContact,
    LettingGo,
    LiftOff,
    Movement,
    Observation,
    PredictedTime,
    SensorimotorEvent,
    SensoryPrediction,
    Slip,
    SurfaceContact,
    Surprise,
)
from kr_systems.knowledge_systems.sensorimotor.memory import Remembered, SensorimotorMemory
from kr_systems.knowledge_systems.sensorimotor.phases import Action, Condition, Motion, Phase
from kr_systems.knowledge_systems.sensorimotor.predicates import (
    CorrectionFor,
    DependsOn,
    HappenedAsPredicted,
    HasBegun,
    HasHappened,
    Holds,
    IsFelt,
    IsHeard,
    IsHeldDuring,
    IsMissing,
    IsOver,
    IsReadyToStart,
    IsSeen,
    MakesContact,
    PredictedAt,
    PredictedValue,
    Prepares,
    WasChecked,
    WentOtherwise,
)
from kr_systems.knowledge_systems.sensorimotor.system import SensorimotorSystem
from kr_systems.knowledge_systems.sensorimotor.words import (
    FLANAGAN_2006,
    JOHANSSON_2009,
    OURS,
    CannotTakePart,
    Change,
    Force,
    ImpossibleValue,
    NoSuchAction,
    NoSuchProperty,
    Outcome,
    Property,
    Relation,
    Role,
    Sense,
    SensorimotorError,
    Source,
    Way,
)
