"""
Which doors and drawers have to be open to get at a thing.

The questions of the world agent tell how the world is now. What a plan expects of a
door is up to :class:`~kr_systems.planner.goals.needs.PartIsOpen`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh
from scipy.linalg import expm
from semantic_digital_twin.semantic_annotations.mixins import (
    HasMovableJoint,
    HasRootBody,
)
from semantic_digital_twin.semantic_annotations.part_whole.furniture_parts import (
    HasDoors,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import Drawer
from semantic_digital_twin.world import World
from kr_systems.world.world_agent import DoorsOf, IsOpen, ShutDoorBefore, StandsOn


@dataclass(kw_only=True)
class PartsBefore:
    """
    Finds what is shut in front of things.
    """

    world: World
    """
    The digital twin.
    """

    _known: dict[HasRootBody, tuple[HasMovableJoint, ...]] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    What was found since the world was last looked at.
    """

    _earlier: dict[HasRootBody, tuple[np.ndarray, tuple[HasMovableJoint, ...]]] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    What was found before that, and where the thing was then.
    """

    _covers: dict[HasMovableJoint, tuple[HasMovableJoint, ...]] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    For doors and drawers, which others are in front of them. That never changes, since
    it is looked at with all others shut.
    """

    def look_again(self) -> None:
        """
        Forget what is shut, since the world has changed, but not what was in front of
        things that have not moved.
        """
        self._known.clear()

    def of(self, *, thing: HasRootBody) -> tuple[HasMovableJoint, ...]:
        """
        :return: The doors and drawers in front of a thing, each once: those that are
            shut now, and those that were and have been opened since.
        """
        if thing not in self._known:
            place = thing.root.global_transform.to_np()[:3, 3]
            parts = [*self._doors(thing=thing), *self._drawers(thing=thing)]
            earlier_place, earlier = self._earlier.get(thing, (place, ()))
            if np.allclose(place, earlier_place, atol=0.01):
                parts += earlier
            self._known[thing] = tuple(dict.fromkeys(parts))
            self._earlier[thing] = place, self._known[thing]
        return self._known[thing]

    @staticmethod
    def of_place(*, furniture: HasRootBody) -> tuple[HasMovableJoint, ...]:
        """
        :return: What has to be open to put something there: the doors of a cupboard,
            or a drawer itself.
        """
        doors = DoorsOf(furniture=furniture)()
        return (*doors, furniture) if isinstance(furniture, Drawer) else tuple(doors)

    def that_cover(self, *, part: HasMovableJoint) -> tuple[HasMovableJoint, ...]:
        """
        :return: What a door or a drawer would run into on its way if it were shut, and
            would not if it were open, such as the door before a drawer.
        """
        if part not in self._covers:
            others = [each for each in self._movable if each is not part]
            self._covers[part] = tuple(
                each
                for each in others
                if self._is_in_the_way(part=part, other=each)
                and not self._is_in_the_way(part=each, other=part)
            )
        return self._covers[part]

    def covered_by(self, *, part: HasMovableJoint) -> tuple[HasMovableJoint, ...]:
        """
        :return: The doors and drawers that this one is in front of. They have to be
            shut before it can be.
        """
        return tuple(
            each
            for each in self._movable
            if each is not part and part in self.that_cover(part=each)
        )

    @property
    def _movable(self) -> list[HasMovableJoint]:
        """
        The parts of the furniture that move along a joint of their own.
        """
        return [
            each
            for each in self.world.get_semantic_annotations_by_type(
                semantic_annotation_type=HasMovableJoint
            )
            if each.movable_joint is not None
            and each.movable_joint.child is each.root
            and each.root.has_collision()
        ]

    def _is_in_the_way(
        self, *, part: HasMovableJoint, other: HasMovableJoint, steps: int = 8
    ) -> bool:
        """
        :param steps: At how many points of its way the part is looked at.
        """
        ways = np.linspace(0, 1, steps + 1)
        shut, wide_open = (self._placed(part=other, opening=each) for each in (0, 1))
        moving = [self._placed(part=part, opening=each, less=0.01) for each in ways]
        low = np.min([each.bounds[0] for each in moving], axis=0)
        high = np.max([each.bounds[1] for each in moving], axis=0)
        if (shut.bounds[0] > high).any() or (shut.bounds[1] < low).any():
            return False
        along = trimesh.collision.CollisionManager()
        for number, each in enumerate(moving):
            along.add_object(str(number), each)
        return along.in_collision_single(shut) and not along.in_collision_single(
            wide_open
        )

    @staticmethod
    def _placed(
        *, part: HasMovableJoint, opening: float, less: float = 0.0
    ) -> trimesh.Trimesh:
        """
        :param opening: How far it is open, from 0 to 1.
        :param less: How much smaller it is taken on each side, in m, so that what it
            only slides along does not count.
        :return: The shape of a door or a drawer in the world.
        """
        joint = part.movable_joint
        limits = joint.dof.limits.lower.position, joint.dof.limits.upper.position
        shut, wide_open = sorted(limits, key=abs)
        change = shut + opening * (wide_open - shut) - float(joint.position)
        turn, shift = (
            np.asarray(each.to_np(), dtype=float).ravel()[:3]
            for each in (
                joint.screw_axis.rotation_per_unit_position,
                joint.screw_axis.translation_per_unit_position,
            )
        )
        x, y, z = turn
        motion = np.zeros((4, 4))
        motion[:3, :3] = [[0, -z, y], [z, 0, -x], [-y, x, 0]]
        motion[:3, 3] = shift
        world_T_joint = (
            joint.parent.global_transform.to_np()
            @ joint.parent_T_connection_expression.to_np()
        )
        shape = part.root.combined_mesh.copy()
        middle, extents = shape.bounds.mean(axis=0), shape.extents
        smaller = np.maximum(extents - 2 * less, extents * 0.1) / extents
        shape.vertices = (shape.vertices - middle) * smaller + middle
        shape.apply_transform(
            world_T_joint
            @ expm(motion * change)
            @ np.linalg.inv(world_T_joint)
            @ part.root.global_transform.to_np()
        )
        return shape

    def _doors(self, *, thing: HasRootBody) -> list[HasMovableJoint]:
        """
        :return: The shut doors that cover the place where a thing stands.
        """
        place = thing.root.global_transform.position
        found = []
        for furniture in self.world.get_semantic_annotations_by_type(
            semantic_annotation_type=HasDoors
        ):
            if not furniture.doors or thing in furniture.doors:
                continue
            if not StandsOn(thing=thing, furniture=furniture).said:
                continue
            door = ShutDoorBefore(furniture=furniture, thing=thing, places=[place])()
            if door is not None:
                found.append(door)
        return found

    def _drawers(self, *, thing: HasRootBody) -> list[HasMovableJoint]:
        """
        :return: The shut drawers that a thing lies in.
        """
        return [
            drawer
            for drawer in self.world.get_semantic_annotations_by_type(
                semantic_annotation_type=Drawer
            )
            if drawer is not thing
            and StandsOn(thing=thing, furniture=drawer).said
            and IsOpen(part=drawer).said is False
        ]
