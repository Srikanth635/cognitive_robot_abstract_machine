"""
Poses that a plan lists, sorted by the place that they are at, and by how directly a
hand reaches them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from kr_systems.coordinator.cram.action.left_to_coraplex import ReachOfTheHand
from krrood.entity_query_language.predicate import RenderedFields, SymbolicFunction
from krrood.entity_query_language.verbalization.fragments.base import (
    VerbalizationFragment,
)
from krrood.entity_query_language.verbalization.vocabulary.parts_of_speech import (
    FunctionVerbalizationTemplates,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.world import World
from typing_extensions import Iterable


@dataclass(eq=False, frozen=True, kw_only=True)
class ListedPlace:
    """
    One point, with every way that the plan lets a thing be turned there.
    """

    poses: tuple[Pose3Dimensional, ...]
    """
    The poses, as the plan lists them.
    """

    @property
    def first_pose(self) -> Pose3Dimensional:
        """
        The pose for the first way.
        """
        return self.poses[0]

    @classmethod
    def sorted_from(
        cls, *, poses: Iterable[Pose3Dimensional], world: World
    ) -> list[ListedPlace]:
        """
        :return: The places of some poses, in the order of the poses.
        """
        found: dict[tuple[float, ...], list[Pose3Dimensional]] = {}
        for pose in poses:
            there = world.transform(spatial_object=pose, target_frame=world.root)
            point = tuple(np.round(there.to_np()[:3, 3], 3).tolist())
            found.setdefault(point, []).append(pose)
        return [cls(poses=tuple(each)) for each in found.values()]


@dataclass(eq=False, kw_only=True)
class MostDirectPose(SymbolicFunction):
    """
    The pose at a place that the hand which holds a thing reaches most directly from
    where the robot stands.
    """

    place: ListedPlace
    """
    The place.
    """

    thing: IsGraspable
    """
    What is put there.
    """

    arm: Arm
    """
    The arm that holds it.
    """

    standing_position: Pose2Dimensional
    """
    Where the robot stands on the floor.
    """

    def __call__(self) -> list[Pose3Dimensional]:
        """
        :return: Only that pose. The others are the most direct ones from elsewhere.
        """
        world = self.thing.root._world
        reach = ReachOfTheHand.from_holding(
            thing=self.thing, arm=self.arm, standing_position=self.standing_position
        )

        def distance(pose: Pose3Dimensional) -> float:
            """
            :return: How far the arm has to reach.
            """
            there = world.transform(spatial_object=pose, target_frame=world.root)
            return reach.distance(world_T_thing=there.to_np())

        return [min(self.place.poses, key=distance)]

    @classmethod
    def _verbalization_fragment_(
        cls, *, fields: RenderedFields
    ) -> VerbalizationFragment:
        return FunctionVerbalizationTemplates.possessive(
            fields["place"], function_class=cls
        )
