"""
Where the robot of the believed world could stand to pick a thing up or to put the
thing it holds down, each pose tried on a copy of the world before it is offered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from itertools import islice

from coraplex.locations.locations import ReachabilityLocation
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.robot_plans.actions.composite.carrying import CarryAction
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from cramph.context import StatechartContext
from krrood_spatial_math.spatial_types import Pose, Pose2D
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.world import World
from typing_extensions import Any

from llm_reasoner.belief_state.grasps import OfferedGrasps
from llm_reasoner.belief_state.kinematic_trials import KinematicTrials


# %% how standing poses are taken
class StandingPoseMethod(StrEnum):
    """
    How standing poses are taken, in the words a model is told.
    """

    SAMPLED_AT_THE_REACH_OF_THE_ARM = (
        "sampled on the floor where the robot's base is clear of the surroundings, "
        "around the distance the arm reaches from what is to be reached, and facing "
        "it; none was tried"
    )
    """
    Poses sampled from a map of the free floor at the arm's reach, none of them tried.
    """

    TRIED_PICKING_THE_THING_UP = (
        "sampled at the reach of the arm, then kept only where driving there and "
        "picking the thing up with the arm by the grasp named beside the pose ran to "
        "its end in a simulation of reach and collisions, without forces, on a copy "
        "of the world"
    )
    """
    Sampled poses from which picking the thing up worked in a kinematic trial.
    """

    TRIED_PUTTING_THE_HELD_THING_DOWN = (
        "sampled at the reach of the arm, then kept only where carrying the thing the "
        "arm holds there and putting it down at the place ran to its end in a "
        "simulation of reach and collisions, without forces, on a copy of the world"
    )
    """
    Sampled poses from which putting the held thing down worked in a kinematic trial.
    """


@dataclass(frozen=True, kw_only=True)
class PoseForPickingUp:
    """
    A pose the robot could stand at to pick a thing up, with the grasp that worked
    from there.
    """

    pose: Pose2D
    """
    Where the robot's base stands, in the frame of the world.
    """

    grasp: GraspCandidate
    """
    The grasp the pick-up from the pose was tried with.
    """


# %% the standing poses
@dataclass(kw_only=True)
class StandingPoses:
    """
    Offers poses on the floor from which the robot could pick a thing up or put the
    thing an arm holds down, sampled and then tried on a copy of the world.
    """

    world: World
    """
    The world the robot stands in.
    """

    grasps: OfferedGrasps
    """
    The grasps kept for the graspable things of the world.
    """

    trials: KinematicTrials
    """
    Tries actions on a copy of the world.
    """

    poses_offered: int = 3
    """
    How many poses are given at most.
    """

    poses_tried: int = 24
    """
    How many sampled poses are tried at most to find those given.
    """

    sampling_seed: int = 0
    """
    The seed the poses are sampled with, so that every asking gives the same ones.
    """

    offered_by_request: dict[tuple[Any, ...], list[Any]] = field(
        default_factory=dict, init=False
    )
    """
    The poses found so far, by what was asked and the state of the world it was asked
    in, so that the same question is not tried twice.
    """

    def sampled(self, *, target_pose: Pose, arm: Arm, pose_count: int) -> list[Pose2D]:
        """
        :param target_pose: What the arm is to reach; given relative to a body, it is
            where that body is now.
        :param arm: The arm to reach it with.
        :param pose_count: How many poses are given at most.
        :return: Where the robot of the arm could stand, in the frame of the world,
            in the order they were sampled; none of them tried.
        """
        context = StatechartContext.with_extensions(
            world=self.world,
            extensions=[
                RobotAccess(robot=self._robot(arm=arm)),
                StatementGrounding(sampling_seed=self.sampling_seed),
            ],
        )
        return list(
            islice(
                ReachabilityLocation(target_pose=target_pose, arm=arm, context=context),
                pose_count,
            )
        )

    # %% picking a thing up
    def picking_up(self, *, graspable: IsGraspable, arm: Arm) -> list[PoseForPickingUp]:
        """
        :param graspable: A graspable thing of the world.
        :param arm: The arm to pick it up with.
        :return: The first poses sampled from which picking the thing up worked when
            tried, each with the grasp closest to it, which it was tried with.
        """
        request = ("picking up", id(graspable), id(arm), *self._world_versions())
        if request not in self.offered_by_request:
            self.offered_by_request[request] = list(
                islice(
                    (
                        PoseForPickingUp(
                            pose=pose,
                            grasp=self._closest_grasp(
                                graspable=graspable, standing_pose=pose
                            ),
                        )
                        for pose in self.sampled(
                            target_pose=Pose(reference_frame=graspable.root),
                            arm=arm,
                            pose_count=self.poses_tried,
                        )
                        if self.pick_up_works(
                            graspable=graspable, arm=arm, standing_pose=pose
                        )
                    ),
                    self.poses_offered,
                )
            )
        return self.offered_by_request[request]

    def pick_up_works(
        self, *, graspable: IsGraspable, arm: Arm, standing_pose: Pose2D
    ) -> bool:
        """
        :return: Whether driving to the pose and picking the thing up with the arm, by
            the grasp closest to the pose, runs to its end on a copy of the world.
        """
        robot = self._robot(arm=arm)
        return self.trials.succeeds(
            robot=robot,
            actions=[
                ParkArmsAction(arms=robot.all_arms),
                NavigateAction(planar_goal_pose=standing_pose),
                PickUpAction(
                    grasp_candidate=self._closest_grasp(
                        graspable=graspable, standing_pose=standing_pose
                    ),
                    arm=arm,
                ),
            ],
        )

    # %% putting the held thing down
    def putting_down(
        self, *, graspable: IsGraspable, arm: Arm, goal_pose: Pose
    ) -> list[Pose2D]:
        """
        :param graspable: The thing the arm holds.
        :param arm: The arm holding it.
        :param goal_pose: Where the thing is to be put down.
        :return: The first poses sampled from which carrying the thing there and
            putting it down at the goal worked when tried.
        """
        request = (
            "putting down",
            id(graspable),
            id(arm),
            goal_pose.to_np().tobytes(),
            *self._world_versions(),
        )
        if request not in self.offered_by_request:
            self.offered_by_request[request] = list(
                islice(
                    (
                        pose
                        for pose in self.sampled(
                            target_pose=goal_pose, arm=arm, pose_count=self.poses_tried
                        )
                        if self.put_down_works(
                            graspable=graspable,
                            arm=arm,
                            goal_pose=goal_pose,
                            standing_pose=pose,
                        )
                    ),
                    self.poses_offered,
                )
            )
        return self.offered_by_request[request]

    def put_down_works(
        self,
        *,
        graspable: IsGraspable,
        arm: Arm,
        goal_pose: Pose,
        standing_pose: Pose2D,
    ) -> bool:
        """
        :return: Whether carrying the thing the arm holds to the pose and putting it
            down at the goal runs to its end on a copy of the world.
        """
        robot = self._robot(arm=arm)
        return self.trials.succeeds(
            robot=robot,
            actions=[
                ParkArmsAction(arms=robot.all_arms),
                CarryAction(
                    navigate=NavigateAction(planar_goal_pose=standing_pose),
                    holding_arms=[arm],
                ),
                PlaceAction(arm=arm, graspable=graspable, goal_pose=goal_pose),
            ],
        )

    # %% what the poses are asked about
    def _closest_grasp(
        self, *, graspable: IsGraspable, standing_pose: Pose2D
    ) -> GraspCandidate:
        """
        :return: The grasp kept for the thing that lies closest to the pose.
        """
        (closest,) = self.grasps.closest_grasps(
            graspable=graspable, standing_pose=standing_pose, grasp_count=1
        )
        return closest

    def _robot(self, *, arm: Arm) -> AbstractRobot:
        """
        :return: The robot of the world the arm is of.
        """
        (robot,) = [
            robot
            for robot in self.world.get_semantic_annotations_by_type(AbstractRobot)
            if any(arm is own for own in robot.all_arms)
        ]
        return robot

    def _world_versions(self) -> tuple[int, int]:
        """
        :return: The versions of the world's model and of its state, which change
            whenever the world does.
        """
        return (self.world.get_world_model_manager().version, self.world.state.version)
