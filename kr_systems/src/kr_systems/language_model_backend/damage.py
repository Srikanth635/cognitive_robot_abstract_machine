"""
What can be seen in the digital twin of something having been spilled or having fallen.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.entity_query_language.factories import entity, or_, variable
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.mixins import (
    HasFillLevel,
    HasRootBody,
    IsGraspable,
)
from semantic_digital_twin.world_description.world_entity import Body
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
            height=_height(body=thing.root),
            was_upright=_is_upright(body=thing.root),
            fill_level=_fill_level(thing=thing),
        )

    @property
    def is_spilled(self) -> bool:
        """
        Whether less is in it than before.
        """
        if self.fill_level is None:
            return False
        lost = self.fill_level - _fill_level(thing=self.thing)
        return lost > self.smallest_loss

    @property
    def is_fallen(self) -> bool:
        """
        Whether it is no longer held, and lies lower than before or on its side.
        """
        body = self.thing.root
        if _is_held(body=body):
            return False
        is_lower = self.height - _height(body=body) > self.lowest_fall
        return is_lower or (self.was_upright and not _is_upright(body=body))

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


def _height(*, body: Body) -> float:
    """
    :return: How high the middle of a body is in the world, in m.
    """
    return float(body.global_transform.to_np()[2, 3])


def _is_upright(*, body: Body, least: float = 0.7) -> bool:
    """
    :param least: How much of its own upward direction has to point up in the world.
    """
    return float(body.global_transform.to_np()[2, 2]) > least


def _fill_level(*, thing: HasRootBody) -> float | None:
    """
    :return: How full something is; none if nobody measures that.
    """
    if not isinstance(thing, HasFillLevel) or thing.fill_connection is None:
        return None
    return thing.fill_level


def _is_loose(*, body: Body) -> bool:
    """
    :return: Whether nothing holds a body in its place, as furniture holds a drawer.
    """
    world = body._world
    return body.parent_kinematic_structure_entity in (None, world.root) or _is_held(
        body=body
    )


def _is_held(*, body: Body) -> bool:
    """
    :return: Whether a body hangs on a robot.
    """
    robots = body._world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )
    parts = {part for robot in robots for part in robot.bodies}
    above = body.parent_kinematic_structure_entity
    while above is not None:
        if above in parts:
            return True
        above = above.parent_kinematic_structure_entity
    return False
