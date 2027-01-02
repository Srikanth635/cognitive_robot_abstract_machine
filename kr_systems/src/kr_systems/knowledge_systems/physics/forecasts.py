"""
What will happen to a thing, worked out by the laws of mechanics.

Each forecast compares what there is with what is needed, such as the friction in the
hand with the weight. The quotient is its margin: above 1 it goes well, below 1 it does
not. The traits are ranges, so the margin is one too.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, StrEnum, auto

from kr_systems import (
    DOES_NOT_APPLY,
    NOT_KNOWN,
    DoesNotApply,
    Evidence,
    NotKnown,
    Statement,
)
from krrood.patterns.classproperty import classproperty
from krrood.random_events.interval import SimpleInterval
from scipy.constants import g as standard_gravity
from scipy.special import jnp_zeros

from kr_systems.knowledge_systems.physics.exceptions import NotPositive
from kr_systems.knowledge_systems.physics.things import PhysicalThing, Trait, TraitName

# %% the two ends of what is possible


class Case(Enum):
    """
    Which end of each range is taken.
    """

    WORST = auto()
    """
    Everything that helps is as small as it can be, and everything that harms as large.
    """

    BEST = auto()
    """
    The other way round.
    """

    def helping_value(self, *, trait: Trait) -> float:
        """
        :param trait: A trait of which more is better.
        """
        return trait.value.lower if self is Case.WORST else trait.value.upper

    def harming_value(self, *, trait: Trait) -> float:
        """
        :param trait: A trait of which more is worse.
        """
        return trait.value.upper if self is Case.WORST else trait.value.lower


# %% what it matters for


class AffectedAction(StrEnum):
    """
    The actions that something can go wrong in, as the other systems call them.
    """

    PICKING_UP = "PickingUp"
    PLACING = "Placing"
    TRANSPORTING = "Transporting"


# %% what all forecasts have in common


@dataclass(eq=False, kw_only=True)
class Forecast(Statement, ABC):
    """
    What will happen to a thing at a certain setting, such as a press or a speed.

    Only an observation can tell whether it was right, so it always counts as a
    hypothesis.
    """

    thing: PhysicalThing
    """
    The thing, as it was known when this was worked out.
    """

    setting: float
    """
    What whoever acts can choose, in the units of the SI.
    """

    evidence: list[Evidence] = field(default_factory=list, init=False)
    """
    What was seen for it and against it.
    """

    def __post_init__(self) -> None:
        """
        :raises NotPositive: If the setting is zero or less.
        """
        if self.setting <= 0:
            raise NotPositive(quantity_name=self.setting_name, given=self.setting)

    @classproperty
    @abstractmethod
    def setting_name(cls) -> str:
        """
        What the setting is, in words.
        """

    @classproperty
    @abstractmethod
    def improves_with_setting(cls) -> bool:
        """
        Whether a larger setting makes the margin larger, in proportion.

        Otherwise it makes it smaller, in proportion.
        """

    @classproperty
    @abstractmethod
    def used_trait_names(cls) -> tuple[TraitName, ...]:
        """
        The names of the traits that it rests on.
        """

    @classproperty
    @abstractmethod
    def affected_actions(cls) -> tuple[AffectedAction, ...]:
        """
        The actions that go wrong if it does.
        """

    @property
    def used_traits(self) -> tuple[Trait | NotKnown, ...]:
        """
        The traits that it rests on, also those that are not known.
        """
        return tuple(
            self.thing.trait_called(trait_name=each) for each in self.used_trait_names
        )

    @property
    def missing_traits(self) -> tuple[TraitName, ...]:
        """
        The names of the traits that it rests on and that nobody knows.
        """
        return tuple(
            name
            for name in self.used_trait_names
            if self.thing.trait_called(trait_name=name) is NOT_KNOWN
        )

    @abstractmethod
    def margin_in_case(self, *, case: Case) -> float:
        """
        :return: What there is, divided by what is needed.
        """

    @property
    def margin(self) -> SimpleInterval | NotKnown:
        """
        What there is, divided by what is needed, from the worst to the best case.
        """
        if any(isinstance(each, DoesNotApply) for each in self.used_traits):
            return DOES_NOT_APPLY
        if any(isinstance(each, NotKnown) for each in self.used_traits):
            return NOT_KNOWN
        return Trait.closed_range(
            lower=self.margin_in_case(case=Case.WORST),
            upper=self.margin_in_case(case=Case.BEST),
        )

    @property
    def goes_well(self) -> bool | NotKnown:
        """
        Yes or no if it is so in every case, and otherwise not known.
        """
        margin = self.margin
        if isinstance(margin, NotKnown):
            return margin
        if margin.lower >= 1:
            return True
        return False if margin.upper < 1 else NOT_KNOWN

    def careful_setting(self, *, wanted_margin: float) -> float | NotKnown:
        """
        :param wanted_margin: The margin that is wanted.
        :return: The setting that has this margin even in the worst case: the least if
            more of it helps, and else the most.
        :raises NotPositive: If the margin is zero or less.
        """
        return self._setting(case_is_worst=True, wanted_margin=wanted_margin)

    def _setting(
        self, *, case_is_worst: bool, wanted_margin: float
    ) -> float | NotKnown:
        """
        :param case_is_worst: Whether the margin is wanted in the worst case, and not
            only in the best.
        :return: The setting that has the margin then.
        :raises NotPositive: If the margin is zero or less.
        """
        if wanted_margin <= 0:
            raise NotPositive(quantity_name="wanted margin", given=wanted_margin)
        margin = self.margin
        if isinstance(margin, NotKnown):
            return margin
        reached = margin.lower if case_is_worst else margin.upper
        if not self.improves_with_setting:
            return self.setting * reached / wanted_margin
        return self.setting * wanted_margin / reached

    def favourable_setting(self, *, wanted_margin: float) -> float | NotKnown:
        """
        :param wanted_margin: The margin that is wanted.
        :return: The setting that has this margin only in the best case. One that is
            less careful than this goes wrong for sure.
        :raises NotPositive: If the margin is zero or less.
        """
        return self._setting(case_is_worst=False, wanted_margin=wanted_margin)

    @property
    def uncertain_traits(self) -> list[Trait]:
        """
        The traits that are not exactly known, the least certain first.

        If the forecast cannot tell, these are worth measuring.
        """
        uncertain = [
            each
            for each in self.used_traits
            if isinstance(each, Trait) and not each.value.is_singleton()
        ]
        return sorted(
            uncertain, key=lambda each: self._spread(trait=each), reverse=True
        )

    @staticmethod
    def _spread(*, trait: Trait) -> float:
        """
        :return: How many times as large the largest possible value is as the smallest.
        """
        if trait.value.lower == 0:
            return math.inf
        return trait.value.upper / trait.value.lower

    @property
    def said_by(self) -> str | None:
        """
        The language model that estimated one of the traits, if any did.
        """
        said = (each.said_by for each in self.used_traits if isinstance(each, Trait))
        return next((each for each in said if each is not None), None)

    @property
    def is_carried_over(self) -> bool:
        """
        Whether one of the traits was only said of something more general.
        """
        return any(
            isinstance(each, Trait) and each.is_carried_over
            for each in self.used_traits
        )

    @property
    def is_hypothesis(self) -> bool:
        """
        Always, since it is about what has not happened yet.
        """
        return True

    def compare(
        self,
        *,
        went_well: bool,
        source: str,
        is_simulation: bool = True,
        rests_on: tuple[str, ...] = (),
    ) -> Evidence | None:
        """
        Holds what happened against the forecast.

        :param went_well: Whether it went well.
        :param source: Who or what has seen it.
        :param is_simulation: Whether nothing real was looked at.
        :param rests_on: The language models whose estimates went into it.
        :return: The evidence; none if the forecast could not tell.
        """
        expected = self.goes_well
        if isinstance(expected, NotKnown):
            return None
        evidence = Evidence(
            agrees=went_well is expected,
            what="it went well" if went_well else "it did not go well",
            source=source,
            is_simulation=is_simulation,
            rests_on=rests_on,
        )
        self.evidence.append(evidence)
        return evidence

    def __str__(self) -> str:
        """
        :return: The forecast in words.
        """
        margin = self.margin
        if not isinstance(margin, NotKnown):
            margin = f"{margin.lower:.2g} to {margin.upper:.2g}"
        return (
            f"{type(self).__name__} for {self.thing.thing_name}, {self.setting_name} "
            f"{self.setting:.3g}: margin {margin}"
        )


# %% in the hand


@dataclass(eq=False, kw_only=True)
class GripForecast(Forecast):
    r"""
    Whether a thing stays in the hand by friction alone:

    .. math::

        \text{margin} = \frac{n \mu P}{\sqrt{(m (g + a))^2 + F^2}}

    with the press :math:`P` of each of :math:`n` fingers, the sideways force :math:`F`
    and the acceleration :math:`a` upwards.
    """

    acceleration: float = 0.0
    """
    How fast the hand speeds up while it lifts, in metres per second squared.
    """

    sideways_force: float = 0.0
    """
    How hard something pushes the thing along the fingertips, in newtons.
    """

    pressing_fingers: int = 2
    """
    How many fingers press on it.
    """

    @classproperty
    def setting_name(cls) -> str:
        return "press of each finger"

    @classproperty
    def improves_with_setting(cls) -> bool:
        return True

    @classproperty
    def used_trait_names(cls) -> tuple[TraitName, ...]:
        return TraitName.FRICTION_IN_HAND, TraitName.MASS

    @classproperty
    def affected_actions(cls) -> tuple[AffectedAction, ...]:
        return AffectedAction.PICKING_UP, AffectedAction.TRANSPORTING

    def margin_in_case(self, *, case: Case) -> float:
        friction = case.helping_value(trait=self.thing.friction_in_hand)
        mass = case.harming_value(trait=self.thing.mass)
        weight = mass * (standard_gravity + self.acceleration)
        load = math.hypot(weight, self.sideways_force)
        return self.pressing_fingers * friction * self.setting / load


@dataclass(eq=False, kw_only=True)
class CrushForecast(Forecast):
    """
    Whether a thing bears the press of the fingers.
    """

    @classproperty
    def setting_name(cls) -> str:
        return "press of each finger"

    @classproperty
    def improves_with_setting(cls) -> bool:
        return False

    @classproperty
    def used_trait_names(cls) -> tuple[TraitName, ...]:
        return (TraitName.BEARABLE_PRESS,)

    @classproperty
    def affected_actions(cls) -> tuple[AffectedAction, ...]:
        return AffectedAction.PICKING_UP, AffectedAction.TRANSPORTING

    def margin_in_case(self, *, case: Case) -> float:
        return case.helping_value(trait=self.thing.bearable_press) / self.setting


# %% on a surface


@dataclass(eq=False, kw_only=True)
class PushForecast(Forecast):
    r"""
    Whether a thing slides aside when something pushes it, rather than tipping over:

    .. math::

        \text{margin} = \frac{r}{\mu h}

    with the radius :math:`r` of its base and the height :math:`h` of the push. How
    heavy it is and how hard it is pushed make no difference to that.
    """

    @classproperty
    def setting_name(cls) -> str:
        return "height of the push"

    @classproperty
    def improves_with_setting(cls) -> bool:
        return False

    @classproperty
    def used_trait_names(cls) -> tuple[TraitName, ...]:
        return TraitName.BASE_RADIUS, TraitName.FRICTION_ON_SURFACE

    @classproperty
    def affected_actions(cls) -> tuple[AffectedAction, ...]:
        return AffectedAction.PICKING_UP, AffectedAction.PLACING

    def margin_in_case(self, *, case: Case) -> float:
        base_radius = case.helping_value(trait=self.thing.base_radius)
        friction = case.harming_value(trait=self.thing.friction_on_surface)
        return base_radius / (friction * self.setting)


@dataclass(eq=False, kw_only=True)
class LandingForecast(Forecast):
    """
    Whether a thing bears the speed with which it lands on something hard.
    """

    @classproperty
    def setting_name(cls) -> str:
        return "landing speed"

    @classproperty
    def improves_with_setting(cls) -> bool:
        return False

    @classproperty
    def used_trait_names(cls) -> tuple[TraitName, ...]:
        return (TraitName.BEARABLE_LANDING_SPEED,)

    @classproperty
    def affected_actions(cls) -> tuple[AffectedAction, ...]:
        return (AffectedAction.PLACING,)

    def margin_in_case(self, *, case: Case) -> float:
        bearable = case.helping_value(trait=self.thing.bearable_landing_speed)
        return bearable / self.setting

    @classmethod
    def speed_at_landing(cls, *, lowering_speed: float, drop_height: float) -> float:
        """
        :param lowering_speed: How fast the hand goes down as it lets go, or as the
            thing touches down, in metres per second.
        :param drop_height: How far the thing falls after that, in metres.
        :return: How fast it lands, in metres per second.
        """
        return math.sqrt(lowering_speed**2 + 2 * standard_gravity * drop_height)


# %% liquid


@dataclass(eq=False, kw_only=True)
class SpillForecast(Forecast):
    r"""
    Whether liquid stays in an upright round vessel that suddenly changes its speed:

    .. math::

        \text{margin} = \frac{H (1 - f)}{R \omega v / g}, \qquad
        \omega^2 = \frac{\epsilon g}{R} \tanh\frac{\epsilon f H}{R}

    with the change of speed :math:`v` and the frequency :math:`\omega` of the liquid.
    It never says that something spills, since a gentler start makes it rise less.
    """

    @classproperty
    def setting_name(cls) -> str:
        return "sudden change of speed"

    @classproperty
    def improves_with_setting(cls) -> bool:
        return False

    @classproperty
    def used_trait_names(cls) -> tuple[TraitName, ...]:
        return TraitName.INNER_RADIUS, TraitName.INNER_HEIGHT, TraitName.FILL_LEVEL

    @classproperty
    def affected_actions(cls) -> tuple[AffectedAction, ...]:
        return AffectedAction.PICKING_UP, AffectedAction.TRANSPORTING

    @property
    def goes_well(self) -> bool | NotKnown:
        """
        As :meth:`Forecast.goes_well`, but not known instead of no.
        """
        expected = super().goes_well
        return NOT_KNOWN if expected is False else expected

    def margin_in_case(self, *, case: Case) -> float:
        thing = self.thing
        fill_level = case.harming_value(trait=thing.fill_level)
        free_height = case.helping_value(trait=thing.inner_height) * (1 - fill_level)
        depth = case.harming_value(trait=thing.inner_height) * fill_level
        if depth == 0:
            return math.inf
        inner_radius = case.harming_value(trait=thing.inner_radius)
        return free_height / self._rise(inner_radius=inner_radius, depth=depth)

    def _rise(self, *, inner_radius: float, depth: float) -> float:
        """
        :return: How far the liquid rises at the wall at most, in metres.
        """
        # The first zero of the derivative of the Bessel function of the first order
        # describes the slowest wave that goes from wall to wall.
        shape = float(jnp_zeros(1, 1)[0])
        frequency = math.sqrt(
            shape
            * standard_gravity
            / inner_radius
            * math.tanh(shape * depth / inner_radius)
        )
        return inner_radius * frequency * self.setting / standard_gravity
