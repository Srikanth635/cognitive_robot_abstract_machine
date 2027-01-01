"""
What can be seen in the digital twin of something having been spilled or having fallen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from krrood.entity_query_language.factories import entity, or_, variable
from kr_systems.cram_interface.robots import AbstractRobot
from kr_systems.cram_interface.things import HasRootBody, IsGraspable
from kr_systems.cram_interface.world import Body
from kr_systems.world.world_agent import HeldBy, IsUpright, PositionOf, Snapshot
from typing_extensions import Self


@dataclass(frozen=True, eq=False, kw_only=True)
class ThingBefore:
    """
    How a thing was before the robot began, to hold it against how it is now.
    """

    thing: HasRootBody
    """
    The thing.
    """

    height: float
    """
    How high it was in the world, in m.
    """

    was_upright: bool
    """
    Whether it stood upright.
    """

    fill_level: float | None
    """
    How full it was, as a part of it.

    None if nobody measures that.
    """

    lowest_fall: float = 0.3
    """
    How much lower it has to be to count as fallen, in m.
    """

    smallest_loss: float = 0.02
    """
    How much has to be missing to count as spilled, as a part of the vessel.
    """

    @classmethod
    def from_thing(cls, *, thing: HasRootBody) -> Self:
        """
        :return: How a thing is now.
        """
        return cls(
            thing=thing,
            height=cls._height_of(thing=thing),
            was_upright=cls._is_upright(thing=thing),
            fill_level=Snapshot.measured_level_of(thing=thing),
        )

    @property
    def is_spilled(self) -> bool:
        """
        Whether less is in it than before.
        """
        if self.fill_level is None:
            return False
        lost = self.fill_level - Snapshot.measured_level_of(thing=self.thing)
        return lost > self.smallest_loss

    @property
    def is_fallen(self) -> bool:
        """
        Whether it is no longer held, and lies lower than before or on its side.
        """
        if HeldBy(thing=self.thing)() is not None:
            return False
        is_lower = self.height - self._height_of(thing=self.thing) > self.lowest_fall
        return is_lower or (self.was_upright and not self._is_upright(thing=self.thing))

    @staticmethod
    def _height_of(*, thing: HasRootBody) -> float:
        """
        :return: How high a thing is in the world now, in m.
        """
        return float(PositionOf(thing=thing)()[2])

    @staticmethod
    def _is_upright(*, thing: HasRootBody, at_most: float = np.radians(45)) -> bool:
        """
        :param at_most: Up to which angle it does not count as lying, in radians.
        :return: Whether a thing stands now.
        """
        return IsUpright(thing=thing, at_most=at_most).said

    def __str__(self) -> str:
        """
        :return: What happened to it, in words.
        """
        what = "has lost some of its contents" if self.is_spilled else "has fallen"
        return f"{self.thing.root.name.name} {what}"


@dataclass(frozen=True, eq=False, kw_only=True)
class WorldBeforeTheAttempt:
    """
    Everything that can be spilled or can fall, as it was before the robot began.
    """

    things: list[ThingBefore]
    """
    The things.
    """

    pours: bool
    """
    Whether the action pours, so that a vessel may lose something.
    """

    @classmethod
    def from_robot(cls, *, robot: AbstractRobot, pours: bool) -> Self:
        """
        :return: How the world of a robot is now.
        """
        things = robot._world.get_semantic_annotations_by_type(
            semantic_annotation_type=IsGraspable
        )
        loose = {each.root: each for each in things if _is_loose(body=each.root)}
        return cls(
            things=[ThingBefore.from_thing(thing=each) for each in loose.values()],
            pours=pours,
        )

    def measures(self, *, thing: HasRootBody) -> bool:
        """
        :return: Whether the digital twin can tell how full something is.
        """
        return any(
            each.thing.root is thing.root and each.fill_level is not None
            for each in self.things
        )

    def damaged(self) -> list[ThingBefore]:
        """
        What is poured from one vessel into another is not spilled.

        :return: The things that have lost something or have fallen since.
        """
        each = variable(ThingBefore, domain=self.things)
        if self.pours and not self._is_something_lost():
            return entity(each).where(each.is_fallen).tolist()
        return entity(each).where(or_(each.is_spilled, each.is_fallen)).tolist()

    def _is_something_lost(self) -> bool:
        """
        :return: Whether all vessels together hold less than before.
        """
        lost = sum(
            (each.fill_level - each.thing.fill_level) * each.thing.capacity
            for each in self.things
            if each.fill_level is not None
        )
        whole = max(
            (
                each.thing.capacity
                for each in self.things
                if each.fill_level is not None
            ),
            default=0.0,
        )
        return lost > ThingBefore.smallest_loss * whole


# %% what is looked at


def _is_loose(*, body: Body) -> bool:
    """
    :return: Whether nothing holds a body in its place, as furniture holds a drawer.
    """
    world = body._world
    return body.parent_kinematic_structure_entity in (None, world.root) or (
        HeldBy(thing=body)() is not None
    )
