"""Everyday events as scenes of image schemas, after Johnson (1987) and the work of Hedblom, Pomarlan, Beetz and others on robots.  See the README."""

from kr_systems import Claude, Evidence, IsHypothesis, NoAnswer, Prepared, SaidBy, Standing, StandingOf, Statement

from kr_systems.knowledge_systems.image_schemas.actions import ACTIONS, NamedAction
from kr_systems.knowledge_systems.image_schemas.ahead import Course, Expected, expected_after
from kr_systems.knowledge_systems.image_schemas.comparing import cannot_be_told, compare, scenes_like_now
from kr_systems.knowledge_systems.image_schemas.events import Event, Scene
from kr_systems.knowledge_systems.image_schemas.following import Change, Following, Glimpse, Run
from kr_systems.knowledge_systems.image_schemas.likeness import counterparts
from kr_systems.knowledge_systems.image_schemas.predicates import (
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
from kr_systems.knowledge_systems.image_schemas.schemas import (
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
from kr_systems.knowledge_systems.image_schemas.system import ImageSchemas
from kr_systems.knowledge_systems.image_schemas.words import (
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
    CannotTakePart,
    ImageSchemaError,
    Kind,
    NoSuchEvent,
    Way,
)
