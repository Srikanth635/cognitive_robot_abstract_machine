"""Everyday events as scenes of image schemas, after Johnson (1987) and the work of Hedblom, Pomarlan, Beetz and others on robots.  See the README."""

from kr_systems.knowledge_core import Claude, Evidence, IsHypothesis, NoAnswer, Prepared, SaidBy, Standing, StandingOf, Statement

from .actions import ACTIONS, NamedAction
from .ahead import Course, Expected, expected_after
from .comparing import compare, scenes_like_now
from .events import Event, Scene
from .following import Change, Following, Glimpse, Run
from .likeness import counterparts
from .predicates import (
    BeginsIn,
    EndsIn,
    GoesInto,
    GoesOutOf,
    HoldsIn,
    IsFalling,
    IsImplied,
    Requires,
    ResemblesEvent,
    TakesPartIn,
)
from .schemas import (
    LAWS,
    RELATIONS,
    Above,
    Blockage,
    Compulsion,
    Contact,
    Containment,
    Covering,
    ImageSchema,
    Law,
    Link,
    Opening,
    PartWhole,
    SourcePathGoal,
    Support,
    Tilted,
)
from .system import ImageSchemas
from .words import (
    DHANABALACHANDRAN_2022,
    HEDBLOM_2017,
    HEDBLOM_2019,
    HEDBLOM_2021,
    JOHNSON_1987,
    LAKOFF_1987,
    MANDLER_2014,
    OURS,
    POMARLAN_2023,
    POMARLAN_2024,
    ImageSchemaError,
    Kind,
    NoSuchEvent,
    Way,
)
