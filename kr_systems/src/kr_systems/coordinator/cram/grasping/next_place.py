"""
Where a thing goes once it is taken, looked at before it is decided how it is held.

What is put down in one direction only, such as a fork beside a plate, turns the hand
that holds it along with it. So not every grasp that takes it also puts it down, and for
an arm close to the end of its joints, hardly any does both well.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from kr_systems.cram_interface.grasps import GraspCandidate
from kr_systems.cram_interface.plans import ReachFraction
from kr_systems.cram_interface.robots import Arm
from kr_systems.cram_interface.world import Body
from krrood_spatial_math.spatial_types import Pose3Dimensional

from kr_systems.coordinator.cram.action.left_to_coraplex import SampledStanding
from kr_systems.coordinator.cram.reaching.reach_before_trying import (
    ReachBeforeTrying,
    Stop,
)
from kr_systems.world.world_agent.reach import CanReach
from kr_systems.world.world_agent.reach_of_an_arm import ReachOfAnArm


@dataclass(kw_only=True, eq=False)
class NextPlace:
    """
    Tells with which grasps an arm takes a thing well and also puts it down well where
    it goes next.
    """

    thing: Body
    """
    What is put there.
    """

    pose: Pose3Dimensional
    """
    Where it goes, and how it is turned there.
    """

    standing: SampledStanding
    """
    Where the robot can stand for it.
    """

    base_leeway: float = 0.3
    """
    How far a base that moves with the arm may go from there, in m, since there is
    furniture around it.
    """

    positions_to_look_at: int = 8
    """
    From how many positions at each of the two places it is looked up.
    """

    least_share: float = 0.7
    """
    From how many positions a grasp has to work, as a share of those of the best grasp.

    One that works from hardly any often fails once the robot is there.
    """

    room_at_the_wrist: float = 0.02
    """
    How far the wrist is there from everything else, in m, if any good grasp allows it.

    A hand that leans over a glass beside the place hardly gets the thing down.
    """

    _known: dict[tuple, list[GraspCandidate]] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    What was found, for an arm and some grasps.
    """

    def suitable(
        self, *, arm: Arm, grasps: list[GraspCandidate], lost_reach: float
    ) -> list[GraspCandidate]:
        """
        :param grasps: The grasps that take the thing.
        :param lost_reach: By how much the arm reaches less far than it is long with
            them, in m.
        :return: Those that take it and put it down well, or all of them if none does both.
        """
        world = self.thing._world
        key = (
            world.get_world_model_manager().version,
            arm.id,
            tuple(each.grasp_pose.to_np().round(4).tobytes() for each in grasps),
        )
        if key not in self._known:
            found = self._found(arm=arm, grasps=grasps, lost_reach=lost_reach)
            self._known[key] = found or grasps
        return self._known[key]

    def _found(
        self, *, arm: Arm, grasps: list[GraspCandidate], lost_reach: float
    ) -> list[GraspCandidate]:
        """
        :return: The grasps that work from the most positions, at the place where they
            work from fewer, and of these the ones with room for the wrist, if any.
        """
        world = self.thing._world
        world_T_thing = self.thing.global_transform.to_np()
        place = world.transform(spatial_object=self.pose, target_frame=world.root)
        moved_there = place.to_np() @ np.linalg.inv(world_T_thing)
        ways = [CanReach(grasp=each, arm=arm).poses_of_tool for each in grasps]
        ways_there = [[moved_there @ each for each in way] for way in ways]
        about = {"arm": arm, "lost_reach": lost_reach}
        works_from = np.minimum(
            self._positions_that_work(
                target=Pose3Dimensional(reference_frame=self.thing), ways=ways, **about
            ),
            self._positions_that_work(target=self.pose, ways=ways_there, **about),
        )
        least = max(1, self.least_share * works_from.max())
        good = np.flatnonzero(works_from >= least)
        roomy = [
            each
            for each in good
            if self._room_there(arm=arm, world_T_hand=ways_there[each][0])
            >= self.room_at_the_wrist
        ]
        return [grasps[each] for each in roomy or good]

    def _room_there(self, *, arm: Arm, world_T_hand: np.ndarray) -> float:
        """
        :param world_T_hand: Where the frame of the tool is once the thing is put down.
        :return: How far the wrist is from the nearest thing then, in m.
        """
        robot = arm._robot
        stop = Stop(
            node=None,
            arm=arm,
            world_T_hand=world_T_hand,
            world_T_standing=robot.root.global_transform.to_np(),
        )
        return ReachBeforeTrying().room_at_the_wrist(
            stop=stop, robot=robot, held=self.thing
        )

    def _positions_that_work(
        self,
        *,
        target: Pose3Dimensional,
        ways: list[list[np.ndarray]],
        arm: Arm,
        lost_reach: float,
    ) -> np.ndarray:
        """
        :param ways: Where each grasp has the hand go, in the world.
        :return: For each of them, from how many positions around a target the arm gets
            along.
        """
        world = self.thing._world
        positions = self.standing.samples(
            target=target,
            arm=arm,
            reach_fraction=ReachFraction.GRASPING,
            lost_reach=lost_reach,
        )
        reach = ReachOfAnArm(
            robot=arm._robot, arm=arm, steps=30, base_leeway=self.base_leeway
        )
        works_from = np.zeros(len(ways), dtype=int)
        for each in positions[: self.positions_to_look_at]:
            stands = world.transform(spatial_object=each.pose, target_frame=world.root)
            works_from += reach.which_get_along(ways=ways, stands=stands.to_np())
        return works_from
