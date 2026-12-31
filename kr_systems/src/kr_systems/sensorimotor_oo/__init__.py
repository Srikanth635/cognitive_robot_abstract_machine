"""An action as a chain of motion phases and the events that end them, after Flanagan, Bowman and Johansson (2006).  See the README."""

from kr_systems.knowledge_core import Claude, Evidence, IsHypothesis, NoAnswer, Prepared, SaidBy, Standing, StandingOf, Statement

from .actions import Carrying, PickingUp, Placing, Pouring
from .comparing import advice, compare, look_before
from .events import (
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
from .memory import Remembered, SensorimotorMemory
from .phases import Action, Condition, Motion, Phase
from .predicates import (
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
)
from .system import SensorimotorSystem
from .words import (
    FLANAGAN_2006,
    JOHANSSON_2009,
    OURS,
    Change,
    Force,
    NoSuchAction,
    Outcome,
    Property,
    Relation,
    Role,
    Sense,
    SensorimotorError,
    Source,
    Way,
)
