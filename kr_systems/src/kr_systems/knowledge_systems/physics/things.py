"""
What has to be known of a thing to work out what happens to it.

Everything is in the units of the SI. A trait is a range and not a number, since hardly
anything about a real thing is known exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import StrEnum

from kr_systems import NOT_KNOWN, Evidence, NotKnown, Statement
from krrood.random_events.interval import Bound, SimpleInterval
from typing_extensions import Self

from kr_systems.knowledge_systems.physics.exceptions import NoSuchTrait

# %% one trait


class Origin(StrEnum):
    """
    Where a trait is from.
    """

    WORLD = "world"
    """
    The digital twin says so.
    """

    OBSERVED = "observed"
    """
    It was seen on this very thing, in a simulation or by a robot.
    """

    ESTIMATED = "estimated"
    """
    A language model takes it to be so for such things.
    """

    DERIVED = "derived"
    """
    It follows from other traits of the same thing.
    """


class TraitName(StrEnum):
    """
    The traits by the names of their fields in :class:`PhysicalThing`.
    """

    FRICTION_IN_HAND = "friction_in_hand"
    FRICTION_ON_SURFACE = "friction_on_surface"
    EMPTY_MASS = "empty_mass"
    FULL_MASS = "full_mass"
    MEASURED_MASS = "measured_mass"
    FILL_LEVEL = "fill_level"
    BASE_RADIUS = "base_radius"
    INNER_RADIUS = "inner_radius"
    INNER_HEIGHT = "inner_height"
    BEARABLE_PRESS = "bearable_press"
    BEARABLE_LANDING_SPEED = "bearable_landing_speed"
    MASS = "mass"

    @classmethod
    def from_name(cls, *, name: str) -> Self:
        """
        :param name: The name of a trait.
        :raises NoSuchTrait: If there is none of that name.
        """
        if name not in cls:
            raise NoSuchTrait(given=name, possible=tuple(map(str, cls)))
        return cls(name)

    @property
    def is_state(self) -> bool:
        """
        Whether it says how a single thing is now, so that it tells nothing of others.
        """
        return self in (TraitName.MEASURED_MASS, TraitName.FILL_LEVEL, TraitName.MASS)

    @property
    def depends_on_material(self) -> bool:
        """
        Whether it can be very different for a thing of the same form but another
        material.
        """
        forms = (TraitName.BASE_RADIUS, TraitName.INNER_RADIUS, TraitName.INNER_HEIGHT)
        return not self.is_state and self not in forms

    @property
    def possible_range(self) -> SimpleInterval:
        """
        What it can be at all, in the units of the SI.

        No pair of materials in a household has a friction coefficient above 2.
        """
        match self:
            case TraitName.FRICTION_IN_HAND | TraitName.FRICTION_ON_SURFACE:
                lowest, highest = Bound.OPEN, 2.0
            case TraitName.FILL_LEVEL:
                lowest, highest = Bound.CLOSED, 1.0
            case _:
                lowest, highest = Bound.OPEN, math.inf
        return SimpleInterval.from_data(
            lower=0.0, upper=highest, left=lowest, right=Bound.CLOSED
        )


@dataclass(frozen=True, kw_only=True)
class Trait(Statement):
    """
    One physical trait of one thing, as a range.
    """

    trait_name: TraitName
    """
    Which trait it is.
    """

    value: SimpleInterval
    """
    The range that it lies in, a single point if it was measured.
    """

    origin: Origin
    """
    Where it is from.
    """

    said_by: str | None = None
    """
    The language model whose word it rests on, if any.
    """

    evidence: tuple[Evidence, ...] = ()
    """
    What was seen for it and against it.
    """

    is_carried_over: bool = False
    """
    Whether it was said of a more general kind, or seen on another thing of the same
    sort, and is only taken to hold here.
    """

    @classmethod
    def from_measurement(
        cls,
        *,
        trait_name: TraitName,
        measured: float,
        origin: Origin = Origin.WORLD,
        evidence: tuple[Evidence, ...] = (),
    ) -> Self:
        """
        :param measured: The measured value.
        :param evidence: Who measured it, if that is known.
        :return: A trait that is known exactly.
        """
        return cls(
            trait_name=trait_name,
            value=Trait.closed_range(lower=measured, upper=measured),
            origin=origin,
            evidence=evidence,
        )

    @staticmethod
    def closed_range(*, lower: float, upper: float) -> SimpleInterval:
        """
        :return: The range between two values, both of which belong to it.
        """
        return SimpleInterval.from_data(
            lower=lower, upper=upper, left=Bound.CLOSED, right=Bound.CLOSED
        )

    def confront(
        self,
        *,
        observed: float,
        source: str,
        is_simulation: bool,
        rests_on: tuple[str, ...] = (),
    ) -> Self:
        """
        Holds an observation of a thing of the same sort against the range.

        :param observed: What was seen.
        :param source: Who or what has seen it.
        :param is_simulation: Whether nothing real was looked at.
        :param rests_on: The language models whose estimates went into it.
        :return: The trait with the evidence, and with a range that is wide enough for
            the observation. It never gets narrower, since one thing does not tell how
            much others of its sort differ.
        """
        evidence = Evidence(
            agrees=self.value.contains(item=observed),
            what=f"{self.trait_name} {observed:.3g}",
            source=source,
            is_simulation=is_simulation,
            rests_on=rests_on,
        )
        widened = Trait.closed_range(
            lower=min(self.value.lower, observed), upper=max(self.value.upper, observed)
        )
        return replace(self, value=widened, evidence=(*self.evidence, evidence))

    def __str__(self) -> str:
        """
        :return: The trait in words.
        """
        return (
            f"{self.trait_name} {self.value.lower:.3g} to {self.value.upper:.3g} "
            f"({self.origin})"
        )


# %% a thing


@dataclass(frozen=True, eq=False, kw_only=True)
class PhysicalThing:
    """
    A thing with all that is known of it for mechanics.

    What nobody has said is ``NOT_KNOWN``, and what makes no sense for it, such as the
    inside of a knife, is ``DOES_NOT_APPLY``.
    """

    thing_name: str
    """
    What it is called.
    """

    sort: str
    """
    The sort of thing that it is, such as ``Mug``.
    """

    identity: str | None = None
    """
    What tells this very thing from all others, or None for a sort of thing.
    """

    friction_in_hand: Trait | NotKnown = NOT_KNOWN
    """
    Friction coefficient between it and the fingertips.
    """

    friction_on_surface: Trait | NotKnown = NOT_KNOWN
    """
    Friction coefficient between it and what it stands on.
    """

    empty_mass: Trait | NotKnown = NOT_KNOWN
    """
    What it weighs with nothing in it, in kilograms.
    """

    full_mass: Trait | NotKnown = NOT_KNOWN
    """
    What it weighs when it is full, in kilograms.

    The same if nothing goes into it.
    """

    measured_mass: Trait | NotKnown = NOT_KNOWN
    """
    What it weighs now, with its contents, in kilograms.
    """

    fill_level: Trait | NotKnown = NOT_KNOWN
    """
    How full it is, from 0 to 1.
    """

    base_radius: Trait | NotKnown = NOT_KNOWN
    """
    How far its middle is from the nearest edge of what it stands on, in metres.
    """

    inner_radius: Trait | NotKnown = NOT_KNOWN
    """
    Half the width of its inside, in metres, if liquid could spill from its open top.
    """

    inner_height: Trait | NotKnown = NOT_KNOWN
    """
    The height of its inside, in metres, if liquid could spill from its open top.
    """

    bearable_press: Trait | NotKnown = NOT_KNOWN
    """
    How hard a finger may press on it before it takes harm, in newtons.
    """

    bearable_landing_speed: Trait | NotKnown = NOT_KNOWN
    """
    How fast it may land on something hard before it takes harm, in metres per second.
    """

    @property
    def mass(self) -> Trait | NotKnown:
        """
        What it weighs now: as measured, or else from how full it is.

        If nobody knows how full it is, it can be anything from empty to full.
        """
        if isinstance(self.measured_mass, Trait):
            return self.measured_mass
        empty, full = self.empty_mass, self.full_mass
        if not (isinstance(empty, Trait) and isinstance(full, Trait)):
            return NOT_KNOWN
        least_full, fullest = 0.0, 1.0
        if isinstance(self.fill_level, Trait):
            least_full, fullest = (
                self.fill_level.value.lower,
                self.fill_level.value.upper,
            )
        return Trait(
            trait_name=TraitName.MASS,
            value=Trait.closed_range(
                lower=self._interpolate(
                    start=empty.value.lower, end=full.value.lower, share=least_full
                ),
                upper=self._interpolate(
                    start=empty.value.upper, end=full.value.upper, share=fullest
                ),
            ),
            origin=Origin.DERIVED,
            said_by=empty.said_by or full.said_by,
            is_carried_over=empty.is_carried_over or full.is_carried_over,
        )

    @staticmethod
    def _interpolate(*, start: float, end: float, share: float) -> float:
        """
        :return: The number at a share of the way from one to another.
        """
        return math.fsum((start * (1 - share), end * share))

    def is_same(self, *, other: PhysicalThing) -> bool:
        """
        :return: Whether exactly the same is known of both.
        """
        return [*vars(self).values()] == [*vars(other).values()]

    def trait_called(self, *, trait_name: TraitName) -> Trait | NotKnown:
        """
        :return: One trait by its name, also one that follows from others.
        """
        if trait_name is TraitName.MASS:
            return self.mass
        return vars(self)[trait_name]

    @property
    def traits(self) -> list[Trait]:
        """
        All traits of which something is known.
        """
        return [each for each in vars(self).values() if isinstance(each, Trait)]
