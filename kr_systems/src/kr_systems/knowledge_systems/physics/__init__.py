"""
What will physically happen to a thing, and which press or speed is enough.

The laws of mechanics are written down here. What a thing is like comes from the digital
twin, from observations, or as an estimate from a language model.
"""

from __future__ import annotations

from kr_systems.knowledge_systems.physics.exceptions import NotPositive, PhysicsError, ThingNotRecognized
from kr_systems.knowledge_systems.physics.forecasts import (
    Case,
    CrushForecast,
    Forecast,
    GripForecast,
    LandingForecast,
    PushForecast,
    SpillForecast,
)
from kr_systems.knowledge_systems.physics.predicates import (
    BearsPress,
    CanBeHeldSafely,
    GoesWell,
    KeepsItsContents,
    LandingSpeedBorneOf,
    PhysicsOf,
    PressBorneOf,
    PressNeededOf,
    SlidesWhenPushed,
    SpeedWithoutSpillingOf,
    StaysInGrip,
    SurvivesLanding,
)
from kr_systems.knowledge_systems.physics.questions import EstimateTraits
from kr_systems.knowledge_systems.physics.system import Description, PhysicsSystem
from kr_systems.knowledge_systems.physics.things import Origin, PhysicalThing, Trait, TraitName
