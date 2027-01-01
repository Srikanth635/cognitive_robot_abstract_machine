"""
Where a thing goes once it is taken, looked at before it is decided how it is held.

What is put down in one direction only, such as a fork beside a plate, turns the hand
that holds it along with it. So not every grasp that takes it also puts it down.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from kr_systems.cram_interface.actions import PickUpAction
from kr_systems.cram_interface.grasps import GraspCandidate
from kr_systems.cram_interface.plans import ReachFraction
from kr_systems.cram_interface.robots import Arm
from kr_systems.cram_interface.world import Body
from krrood_spatial_math.spatial_types import Pose3Dimensional

from kr_systems.coordinator.cram.action.left_to_coraplex import SampledStanding
from kr_systems.world.world_agent.reach_of_an_arm import ReachOfAnArm


@dataclass(kw_only=True, eq=False)
class NextPlace:
    """
    Tells with which grasps an arm can also put a thing down where it goes next.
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

    base_leeway: float = 0.05
    """
    How far a base that moves with the arm may go from there, in m, since there is
    furniture around it.
    """

    _known: dict[tuple, list[GraspCandidate]] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    What was found, for an arm and some grasps in one state of the world.
    """

    def suitable(
        self, *, arm: Arm, grasps: list[GraspCandidate], lost_reach: float
    ) -> list[GraspCandidate]:
        """
        :param grasps: The grasps that take the thing.
        :param lost_reach: By how much the arm reaches less far than it is long with
            them, in m.
        :return: Those that also put it down, or all of them if none does.
        """
        world = self.thing._world
        key = (
            world.get_world_model_manager().version,
            world.state.version,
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
        :return: The grasps with which the arm gets there from any of the positions.
        """
        world = self.thing._world
        positions = self.standing.samples(
            target=self.pose,
            arm=arm,
            reach_fraction=ReachFraction.GRASPING,
            lost_reach=lost_reach,
            is_closest_first=lost_reach > 0,
        )
        reach = ReachOfAnArm(
            robot=arm._robot, arm=arm, steps=30, base_leeway=self.base_leeway
        )
        ways = [self._way_of_hand(grasp=each) for each in grasps]
        gets_there = np.zeros(len(grasps), dtype=bool)
        for each in positions[: self.standing.enough_in_reach]:
            stands = world.transform(spatial_object=each.pose, target_frame=world.root)
            gets_there |= reach.which_get_along(ways=ways, stands=stands.to_np())
        return [each for each, is_so in zip(grasps, gets_there, strict=True) if is_so]

    def _way_of_hand(self, *, grasp: GraspCandidate) -> list[np.ndarray]:
        """
        :return: Where the hand is above the place and at it, in the world.
        """
        world = self.thing._world
        placed = grasp.moved_to(reference_T_object=self.pose)
        there = world.transform(spatial_object=placed, target_frame=world.root).to_np()
        above = there.copy()
        above[2, 3] += PickUpAction.retreat_distance
        return [above, there]
