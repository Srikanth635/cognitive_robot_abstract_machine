"""
What is in a hand, whether the digital twin says so or only the fingers hold it.

In CRAM's simulation, a thing hangs on the hand that has taken it. In a simulation with
forces, nothing but the fingers on both sides of it holds it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from krrood.patterns.classproperty import classproperty

from kr_systems import ValueOf, YesOrNo
from kr_systems.cram_interface.robots import (
    AbstractRobot,
    EndEffector,
    GripperHolds,
    HasTwoFingers,
)
from kr_systems.cram_interface.things import HasRootBody, IsGraspable
from kr_systems.cram_interface.world import Body, Connection6DoF
from kr_systems.world.world_agent.things import body_of


@dataclass(eq=False, kw_only=True)
class IsInHand(YesOrNo):
    """
    Whether a hand holds something: it hangs on the hand, as Coraplex's ``GripperHolds``
    tells, or it is loose and both fingers touch it.
    """

    thing: HasRootBody | Body
    """
    What may be held, or its body.
    """

    hand: EndEffector
    """
    The hand.
    """

    gap: float = 0.003
    """
    How far a finger may be from a thing and still count as touching it, in m.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "thing"

    @property
    def said(self) -> bool:
        """
        Yes or no.
        """
        body = body_of(self.thing)
        if GripperHolds(end_effector=self.hand, body=body)():
            return True
        is_loose = isinstance(body.parent_connection, Connection6DoF)
        if not is_loose or not isinstance(self.hand, HasTwoFingers):
            return False
        return body.has_collision() and all(
            self._touches(body=body, parts=each.bodies_with_collision)
            for each in self.hand.fingers
        )

    def _touches(self, *, body: Body, parts: list[Body]) -> bool:
        """
        :return: Whether any of some parts touches a body.
        """
        low, high = self._bounds(body=body)
        near = []
        for each in parts:
            lowest, highest = self._bounds(body=each)
            apart = np.maximum(lowest - high, low - highest)
            if (apart <= self.gap).all():
                near.append(each)
        if not near:
            return False
        shapes = trimesh.collision.CollisionManager()
        for number, each in enumerate(near):
            pose = each.global_transform.to_np()
            shapes.add_object(str(number), each.combined_mesh, transform=pose)
        pose = body.global_transform.to_np()
        return shapes.min_distance_single(body.combined_mesh, pose) <= self.gap

    @staticmethod
    def _bounds(*, body: Body) -> tuple[np.ndarray, np.ndarray]:
        """
        :return: The lowest and the highest corner of a box around a body in the world.
        """
        corners = trimesh.transform_points(
            trimesh.bounds.corners(body.combined_mesh.bounds),
            body.global_transform.to_np(),
        )
        return corners.min(axis=0), corners.max(axis=0)


@dataclass(eq=False, kw_only=True)
class ThingsInHands(ValueOf):
    """
    The bodies of all things that the hands of a robot hold and that can be grasped.
    """

    robot: AbstractRobot
    """
    The robot.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "robot"

    def __call__(self) -> list[Body]:
        graspable = self.robot._world.get_semantic_annotations_by_type(
            semantic_annotation_type=IsGraspable
        )
        bodies = dict.fromkeys(each.root for each in graspable)
        return [
            each
            for each in bodies
            if any(
                IsInHand(thing=each, hand=arm.end_effector).said
                for arm in self.robot.all_arms
            )
        ]
