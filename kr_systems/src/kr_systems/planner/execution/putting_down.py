"""
Steps for Coraplex that take a thing where a gripper fits around it, and that turn it as
suits the hand holding it when it is put down.
"""

from __future__ import annotations

from dataclasses import dataclass

from itertools import zip_longest

import numpy as np
from coraplex.querying.grasp_closeness import GraspCloseness
from krrood.bounds import Bounds
from krrood.entity_query_language.predicate import (
    RenderedFields,
    SymbolicFunction,
)
from krrood.entity_query_language.verbalization.fragments.base import (
    VerbalizationFragment,
)
from krrood.entity_query_language.verbalization.vocabulary.parts_of_speech import (
    FunctionVerbalizationTemplates,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.exceptions import NoGraspGeometry
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.grasping.grasp_strategies import (
    GraspFromAnySide,
    PinchTheTopOfAWall,
)
from semantic_digital_twin.grasping.object_relative_grasp import draw_grasps
from semantic_digital_twin.robots.robot_part_mixins import HasTwoFingers
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from kr_systems.world.world_agent import (
    LEVEL_BELOW_THE_TOP,
    ROOM_UNDER_THE_HAND,
    FitsBetweenFingers,
)
from kr_systems.world.world_agent.grasps import OpenHand, open_hand_of

from kr_systems.planner.execution.places import Place

# %% taking


@dataclass(kw_only=True)
class FittingGrasps:
    """
    Where a gripper fits around a thing.

    Coraplex reaches for the middle of a thing whose shape it does not know. Something
    wider than the gripper, such as a plate, is taken at the wall of its rim instead,
    and so is something low, where the hand would hit what it stands on.
    """

    thing: IsGraspable
    """
    The thing.

    If it is wide, its mesh has to be hollow.
    """

    end_effector: HasTwoFingers
    """
    The hand that is to take it.
    """

    room_to_spare: float = FitsBetweenFingers.room_to_spare
    """
    How much room the hand has to have beside the thing and above what the thing stands
    on, in metres.
    """

    room_to_put_down: float = ROOM_UNDER_THE_HAND
    """
    How far the hand stays above what the thing stands on if the thing is high enough
    for that, in metres.
    """

    below_the_top: float = LEVEL_BELOW_THE_TOP
    """
    How far below the top of the thing the fingers meet at least, in metres.
    """

    most_tilt: float = np.pi / 8
    """
    How far off vertical the hand may come to something solid from above, in radians.
    """

    @property
    def hand(self) -> OpenHand:
        """
        The shape of the hand once it is open, as the model of the robot has it.
        """
        return open_hand_of(self.end_effector)

    def candidates(self) -> list[GraspCandidate]:
        """
        :return: The grasps, in no particular order.
        """
        return [each for kind in self.by_kind() for each in kind]

    def by_kind(self) -> list[list[GraspCandidate]]:
        """
        Whether an arm gets low enough beside a thing depends on where the robot stands
        and on what is around, which only a trial shows. So the other kind of grasp is
        offered as well.

        :return: The grasps around the middle of the thing, if they can work at all, and
            those that follow its shape from above.
        """
        usual = [
            self._with_room_below(grasp=each) for each in self.thing.grasp_candidates()
        ]
        if self._is_too_wide() or self._is_too_low(grasps=usual):
            return [self._from_above() or usual]
        if not any(self._is_from_the_side(grasp=each) for each in usual):
            return [usual]
        return [usual, self._from_above()]

    def _with_room_below(self, *, grasp: GraspCandidate) -> GraspCandidate:
        """
        :param grasp: A grasp that the thing offers.
        :return: The same grasp, but higher up if it is one from the side and the hand
            would not have enough room below it.
        """
        if not self._is_from_the_side(grasp=grasp):
            return grasp
        thing_T_grasp = grasp.grasp_pose.to_np()
        low, high = self.thing.grasp_surface().bounds[:, 2]
        lacking = (
            low + self.room_to_put_down - self._lowest_point(thing_T_grasp=thing_T_grasp)
        )
        left_above = high - self.below_the_top - thing_T_grasp[2, 3]
        higher = min(lacking, left_above)
        if higher <= 0:
            return grasp
        thing_T_grasp[2, 3] += higher
        pose = HomogeneousTransformationMatrix3Dimensional(
            thing_T_grasp, reference_frame=self.thing.root
        ).pose
        return GraspCandidate(graspable=self.thing, grasp_pose=pose)

    @staticmethod
    def _is_from_the_side(*, grasp: GraspCandidate) -> bool:
        """
        :return: Whether the hand comes from the side rather than from above.
        """
        return bool(abs(grasp.grasp_pose.to_np()[2, 0]) < 0.5)

    def _from_above(self) -> list[GraspCandidate]:
        """
        :return: Grasps at the wall of something hollow, or over the top of something
            solid. There are none if CRAM does not know the shape.
        """
        for strategy in (
            PinchTheTopOfAWall(),
            GraspFromAnySide(pitch=Bounds(lower=0.0, upper=self.most_tilt)),
        ):
            try:
                statement = strategy.statement(
                    graspable=self.thing, result_pattern=None
                )
                drawn = draw_grasps(statement, self.thing.grasp_candidate_count)
            except NoGraspGeometry:
                continue
            return [
                grasp.grasp_candidate(graspable=self.thing)
                for grasp in drawn
                if grasp.reaches_surface_of(graspable=self.thing)
            ]
        return []

    def _is_too_wide(self) -> bool:
        """
        :return: Whether the fingers do not go around the middle of the thing.
        """
        size_x, size_y, _ = self.thing.grasp_surface().extents
        return min(size_x, size_y) + self.room_to_spare > self.hand.opening

    def _is_too_low(self, *, grasps: list[GraspCandidate]) -> bool:
        """
        :return: Whether the hand would come from the side and hit what the thing stands
            on.
        """
        bottom = self.thing.grasp_surface().bounds[0][2]
        return any(
            self._is_from_the_side(grasp=each)
            and self._lowest_point(thing_T_grasp=each.grasp_pose.to_np())
            < bottom + self.room_to_spare
            for each in grasps
        )

    def _lowest_point(self, *, thing_T_grasp: np.ndarray) -> float:
        """
        Only the ends of the fingers have to be at the thing, so the hand stays as far
        back as that allows.

        :param thing_T_grasp: Where the hand is.
        :return: How low the hand reaches there, in the frame of the thing.
        """
        hand = self.hand
        parts = hand.placed(
            frame_T_grasp=thing_T_grasp, pulled_back=hand.reach_beyond_grasp
        )
        return float(min(each.bounds[0][2] for each in parts))


@dataclass(eq=False, kw_only=True)
class ClosestGrasps(SymbolicFunction):
    """
    Those of the grasps that suit a hand that are closest to where the robot stands, the
    two kinds of them in turn.
    """

    thing: IsGraspable
    """
    What is taken.
    """

    arm: Arm
    """
    The arm that takes it.
    """

    standing_position: Pose2Dimensional
    """
    Where the robot stands on the floor.
    """

    number_of_grasps: int = 4
    """
    How many of them are kept.
    """

    def __call__(self) -> list[GraspCandidate]:
        thing = self.thing.root
        world = thing._world
        fitting = FittingGrasps(thing=self.thing, end_effector=self.arm.end_effector)
        world_P_standing = world.transform(
            spatial_object=self.standing_position.pose, target_frame=world.root
        ).to_np()[:, 3]
        closest = [
            sorted(
                kind,
                key=lambda grasp: GraspCloseness.from_grasp(
                    grasp=grasp,
                    world_T_object=thing.global_transform.to_np(),
                    world_P_standing=world_P_standing,
                ),
            )
            for kind in fitting.by_kind()
        ]
        in_turn = [each for ranked in zip_longest(*closest) for each in ranked]
        return [each for each in in_turn if each is not None][: self.number_of_grasps]

    @classmethod
    def _verbalization_fragment_(
        cls, *, fields: RenderedFields
    ) -> VerbalizationFragment:
        return FunctionVerbalizationTemplates.possessive(
            fields["standing_position"], function_class=cls
        )


# %% putting down


@dataclass(eq=False, kw_only=True)
class PosesByApproach(SymbolicFunction):
    """
    The poses that a thing can have at a place, those first that the hand holding it
    reaches most directly from where the robot stands.
    """

    place: Place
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

    number_of_poses: int = 1
    """
    How many of the poses are kept.
    """

    def __call__(self) -> list[Pose3Dimensional]:
        world = self.thing.root._world
        gripper = self.arm.end_effector
        grasp = GraspCandidate(
            graspable=self.thing,
            grasp_pose=gripper.body_T_grasp(
                body=self.thing.root, tool_P_grasp=gripper.tool_P_grasp_when_closed
            ),
        )
        world_P_standing = world.transform(
            spatial_object=self.standing_position.pose, target_frame=world.root
        ).to_np()[:, 3]
        by_approach = sorted(
            self.place.poses,
            key=lambda pose: (
                GraspCloseness.from_grasp(
                    grasp=grasp,
                    world_T_object=world.transform(
                        spatial_object=pose, target_frame=world.root
                    ).to_np(),
                    world_P_standing=world_P_standing,
                ).approach_angle
            ),
        )
        return by_approach[: self.number_of_poses]

    @classmethod
    def _verbalization_fragment_(
        cls, *, fields: RenderedFields
    ) -> VerbalizationFragment:
        return FunctionVerbalizationTemplates.possessive(
            fields["place"], function_class=cls
        )
