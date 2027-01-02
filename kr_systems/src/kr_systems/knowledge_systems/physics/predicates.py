"""
What can be asked in a query, in the same form as CRAM's own predicates::

    entity(mug).where(
        SupportedBy(supported=mug.root, supporting=table.root),    # CRAM's
        StaysInGrip(thing=mug, press=12.0),
        PressNeededOf(thing=mug) < 20.0,
    )

A predicate holds only if it is so in every case that the traits allow. ``== False``
finds what is not so in any case, and ``== None`` what nobody can tell.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from kr_systems import NOT_KNOWN, NotKnown, ValueOf, YesOrNo
from krrood.patterns.classproperty import classproperty
from typing_extensions import Any

from kr_systems.knowledge_systems.physics.forecasts import (
    CrushForecast,
    Forecast,
    GripForecast,
    LandingForecast,
    PushForecast,
    SpillForecast,
)
from kr_systems.knowledge_systems.physics.system import PhysicsSystem
from kr_systems.knowledge_systems.physics.things import PhysicalThing

# %% whether it goes well


@dataclass(eq=False, kw_only=True)
class GoesWell(YesOrNo):
    """
    Whether a forecast says that it goes well.
    """

    forecast: Forecast
    """
    The forecast.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "forecast"

    @property
    def said(self) -> bool | NotKnown:
        """
        Yes, no or not known.
        """
        return self.forecast.goes_well


@dataclass(eq=False, kw_only=True)
class AsksForForecast(YesOrNo, ABC):
    """
    Whether something goes well with a thing at a certain setting.
    """

    thing: Any
    """
    An annotation of the digital twin, or whatever else the system in use takes.
    """

    @abstractmethod
    def look_ahead(self, *, physics: PhysicsSystem) -> Forecast:
        """
        :return: The forecast that answers it.
        """

    @property
    def said(self) -> bool | NotKnown:
        """
        Yes, no or not known.
        """
        return self.look_ahead(physics=PhysicsSystem.in_use()).goes_well


@dataclass(eq=False, kw_only=True)
class StaysInGrip(AsksForForecast):
    """
    Whether a thing stays in the hand by friction and does not slip out.
    """

    press: float
    """
    How hard each finger presses, in newtons.
    """

    acceleration: float = 0.0
    """
    How fast the hand speeds up while it lifts, in metres per second squared.
    """

    sideways_force: float = 0.0
    """
    How hard something pushes the thing along the fingertips, in newtons.
    """

    def look_ahead(self, *, physics: PhysicsSystem) -> Forecast:
        return physics.forecast(
            forecast_type=GripForecast,
            thing=self.thing,
            setting=self.press,
            acceleration=self.acceleration,
            sideways_force=self.sideways_force,
        )


@dataclass(eq=False, kw_only=True)
class BearsPress(AsksForForecast):
    """
    Whether a thing takes no harm from the press of the fingers.
    """

    press: float
    """
    How hard each finger presses, in newtons.
    """

    def look_ahead(self, *, physics: PhysicsSystem) -> Forecast:
        return physics.forecast(
            forecast_type=CrushForecast, thing=self.thing, setting=self.press
        )


@dataclass(eq=False, kw_only=True)
class SlidesWhenPushed(AsksForForecast):
    """
    Whether a thing slides aside when something runs into it, rather than tipping over.
    """

    push_height: float
    """
    How high above its base it is pushed, in metres.
    """

    def look_ahead(self, *, physics: PhysicsSystem) -> Forecast:
        return physics.forecast(
            forecast_type=PushForecast, thing=self.thing, setting=self.push_height
        )


@dataclass(eq=False, kw_only=True)
class SurvivesLanding(AsksForForecast):
    """
    Whether a thing takes no harm when it lands on something hard.
    """

    lowering_speed: float
    """
    How fast it goes down as it touches down or is let go, in metres per second.
    """

    drop_height: float = 0.0
    """
    How far it falls after that, in metres.
    """

    def look_ahead(self, *, physics: PhysicsSystem) -> Forecast:
        landing_speed = LandingForecast.speed_at_landing(
            lowering_speed=self.lowering_speed, drop_height=self.drop_height
        )
        return physics.forecast(
            forecast_type=LandingForecast, thing=self.thing, setting=landing_speed
        )


@dataclass(eq=False, kw_only=True)
class KeepsItsContents(AsksForForecast):
    """
    Whether nothing spills out of an upright vessel, however suddenly it reaches a speed
    or stops.
    """

    speed: float
    """
    The speed, in metres per second.
    """

    def look_ahead(self, *, physics: PhysicsSystem) -> Forecast:
        return physics.forecast(
            forecast_type=SpillForecast, thing=self.thing, setting=self.speed
        )


# %% how much is enough


@dataclass(eq=False, kw_only=True)
class CarefulSettingOf(ValueOf, ABC):
    """
    The setting at which it goes well with a margin, even in the worst case.
    """

    thing: Any
    """
    An annotation of the digital twin, or whatever else the system in use takes.
    """

    margin: float = 1.5
    """
    How many times as much there has to be as is needed.

    In MuJoCo, things slid by 26 mm at 1.1 before they were held, and by 4 mm at 1.4.
    """

    @classproperty
    @abstractmethod
    def forecast_type(cls) -> type[Forecast]:
        """
        What tells whether it goes well.
        """

    def __call__(self) -> float:
        known = PhysicsSystem.in_use().look_up(thing=self.thing)
        # The margin is in proportion to the setting, so any setting tells the same.
        forecast = self.forecast_type(thing=known, setting=1.0)
        return forecast.careful_setting(wanted_margin=self.margin)


@dataclass(eq=False, kw_only=True)
class PressNeededOf(CarefulSettingOf):
    """
    How hard each finger has to press at least, in newtons, so that it stays in the
    hand.
    """

    @classproperty
    def forecast_type(cls) -> type[Forecast]:
        return GripForecast


@dataclass(eq=False, kw_only=True)
class PressBorneOf(CarefulSettingOf):
    """
    How hard each finger may press at most, in newtons.
    """

    margin: float = 1.0
    """
    How many times as much it has to bear, on top of its range.
    """

    @classproperty
    def forecast_type(cls) -> type[Forecast]:
        return CrushForecast


@dataclass(eq=False, kw_only=True)
class LandingSpeedBorneOf(CarefulSettingOf):
    """
    How fast it may land at most, in metres per second.
    """

    @classproperty
    def forecast_type(cls) -> type[Forecast]:
        return LandingForecast


@dataclass(eq=False, kw_only=True)
class SpeedWithoutSpillingOf(CarefulSettingOf):
    """
    The speed, in metres per second, that a vessel can reach or leave however suddenly
    without anything spilling.
    """

    @classproperty
    def forecast_type(cls) -> type[Forecast]:
        return SpillForecast


# %% both at once


@dataclass(eq=False, kw_only=True)
class CanBeHeldSafely(YesOrNo):
    """
    Whether there is a press that holds a thing and does it no harm.
    """

    thing: Any
    """
    An annotation of the digital twin, or whatever else the system in use takes.
    """

    margin: float = 1.5
    """
    The margin that the grip should have.
    """

    @property
    def said(self) -> bool | NotKnown:
        """
        Yes, no or not known.
        """
        known = PhysicsSystem.in_use().look_up(thing=self.thing)
        # The margin is in proportion to the setting, so any setting tells the same.
        grip = GripForecast(thing=known, setting=1.0)
        crush = CrushForecast(thing=known, setting=1.0)
        needed = grip.careful_setting(wanted_margin=self.margin)
        borne = crush.careful_setting(wanted_margin=1.0)
        if isinstance(needed, NotKnown):
            return needed
        if isinstance(borne, NotKnown):
            return borne
        if needed <= borne:
            return True
        least_needed = grip.favourable_setting(wanted_margin=self.margin)
        most_borne = crush.favourable_setting(wanted_margin=1.0)
        return False if least_needed > most_borne else NOT_KNOWN


@dataclass(eq=False, kw_only=True)
class PhysicsOf(ValueOf):
    """
    All that is known of a thing for mechanics.
    """

    thing: Any
    """
    An annotation of the digital twin, or whatever else the system in use takes.
    """

    def __call__(self) -> PhysicalThing:
        return PhysicsSystem.in_use().look_up(thing=self.thing)
