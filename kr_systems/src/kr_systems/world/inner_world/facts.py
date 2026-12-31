"""
How heavy a thing is and how much friction it has, as one likely value with its range.

Both are facts of the world and nothing to be chosen. Whoever knows most says what they
are: the digital twin, then what was measured on this very thing, then the most probable
value for such a thing. The range stays beside the value, since a careful trial and the
strength of a grip need its ends.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.physics import Origin, PhysicsSystem, Trait
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Self

try:
    from kr_systems.knowledge_systems.properties.digital_twin import WeightOf
except ImportError:  # the property system need not be installed
    WeightOf = None


@dataclass(frozen=True, kw_only=True)
class LikelyValue:
    """
    One value with its range, in the units of the SI.
    """

    value: float
    """
    The most probable value.
    """

    low: float
    """
    The lower end of what is possible.
    """

    high: float
    """
    The upper end of what is possible.
    """

    origin: Origin
    """
    Where it is from.
    """

    said_by: str | None = None
    """
    Who said it, if it is an estimate.
    """

    @property
    def is_hypothesis(self) -> bool:
        """
        Whether it may well be another value.
        """
        return self.high > self.low or self.origin is Origin.ESTIMATED

    @classmethod
    def from_trait(cls, *, trait: Trait) -> Self:
        """
        :param trait: A range from the physics system.
        :return: Its middle, by ratio: a range from 0.2 to 4 kg has 0.9 kg in its middle.
        """
        low, high = trait.value.lower, trait.value.upper
        middle = math.sqrt(low * high) if low > 0 else (low + high) / 2
        origin = Origin.ESTIMATED if trait.said_by else trait.origin
        return cls(
            value=middle, low=low, high=high, origin=origin, said_by=trait.said_by
        )


@dataclass(kw_only=True)
class Facts:
    """
    Says what a thing weighs and how much friction it has.
    """

    physics: PhysicsSystem = field(default_factory=lambda: PhysicsSystem.in_use())
    """
    Knows the digital twin, what was measured, and the ranges for sorts of things.
    """

    usual_density: float = 400.0
    """
    How heavy a thing is of which nobody knows anything, in kg per cubic metre with its
    hollows filled.
    """

    usual_friction: tuple[float, float] = (0.2, 0.6)
    """
    The range of friction on a table for a thing of which nobody knows anything.
    """

    friction_of_fingers: tuple[float, float] = (0.5, 1.2)
    """
    The same between it and a rubber finger.
    """

    def weight_of(self, *, body: Body) -> LikelyValue:
        """
        :return: What the thing weighs, in kilograms.
        """
        thing = self._annotation_of(body=body)
        known = None if thing is None else self.physics.look_up(thing=thing).mass
        if isinstance(known, Trait) and known.origin in (Origin.WORLD, Origin.OBSERVED):
            return LikelyValue.from_trait(trait=known)
        typical = self._typical_weight(thing=thing)
        if typical is None:
            if isinstance(known, Trait):
                return LikelyValue.from_trait(trait=known)
            return self._assumed_weight(body=body)
        if not isinstance(known, Trait):
            return typical
        return LikelyValue(
            value=typical.value,
            low=min(typical.low, known.value.lower),
            high=max(typical.high, known.value.upper),
            origin=typical.origin,
            said_by=typical.said_by,
        )

    def friction_on_surface(self, *, body: Body) -> LikelyValue:
        """
        :return: The friction between the thing and what it stands on.
        """
        return self._friction(
            body=body, trait_name="friction_on_surface", otherwise=self.usual_friction
        )

    def friction_in_hand(self, *, body: Body) -> LikelyValue:
        """
        :return: The friction between the thing and a finger.
        """
        return self._friction(
            body=body,
            trait_name="friction_in_hand",
            otherwise=self.friction_of_fingers,
        )

    def _friction(
        self, *, body: Body, trait_name: str, otherwise: tuple[float, float]
    ) -> LikelyValue:
        """
        :return: What the physics system knows of it, or the usual range.
        """
        thing = self._annotation_of(body=body)
        if thing is not None:
            trait = getattr(self.physics.look_up(thing=thing), trait_name)
            if isinstance(trait, Trait):
                return LikelyValue.from_trait(trait=trait)
        low, high = otherwise
        return LikelyValue(
            value=math.sqrt(low * high),
            low=low,
            high=high,
            origin=Origin.ESTIMATED,
            said_by="usual for things",
        )

    @staticmethod
    def _annotation_of(*, body: Body) -> HasRootBody | None:
        """
        :return: The thing that the body is the root of. If several annotations share
            it, the most special one.
        """
        found = [
            each
            for each in body._world.semantic_annotations
            if isinstance(each, HasRootBody) and each.root is body
        ]
        return max(found, key=lambda each: len(type(each).__mro__), default=None)

    @staticmethod
    def _typical_weight(*, thing: HasRootBody | None) -> LikelyValue | None:
        """
        :return: What the property system says; none if it is not there or does not know
            the thing.
        """
        if thing is None or WeightOf is None:
            return None
        said = WeightOf(thing=thing)()
        try:
            value, low, high = float(said), float(said.low), float(said.high)
        except (TypeError, ValueError, AttributeError):
            return None
        return LikelyValue(
            value=value,
            low=low,
            high=high,
            origin=Origin.ESTIMATED,
            said_by="property system",
        )

    def _assumed_weight(self, *, body: Body) -> LikelyValue:
        """
        :return: A guess from the size alone, with a wide range.
        """
        value = self.usual_density * float(body.combined_mesh.convex_hull.volume)
        return LikelyValue(
            value=value,
            low=value / 4,
            high=value * 4,
            origin=Origin.ESTIMATED,
            said_by="guess from the size",
        )
