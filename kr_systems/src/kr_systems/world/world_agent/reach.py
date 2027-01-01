"""
What can be asked about an arm and a grasp before anybody looks for a place to stand.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field

import numpy as np
from kr_systems import NOT_KNOWN, NotKnown, YesOrNo
from kr_systems.cram_interface.actions import PickUpAction
from kr_systems.cram_interface.grasps import GraspCandidate
from kr_systems.cram_interface.robots import Arm, HasMobileBase, HasTwoFingers
from krrood.patterns.classproperty import classproperty

from kr_systems.world.world_agent.reach_of_an_arm import ReachOfAnArm


@dataclass(frozen=True, eq=False, kw_only=True)
class ReachFromAnywhere:
    """
    Which poses an arm gets its hand to, wherever the robot can stand.

    For a robot that drives on a level floor that depends only on how high the hand is
    and how it is tilted. One without a mobile base only reaches what is around it.
    """

    reach: ReachOfAnArm
    """
    What the joints of the arm allow, with a base that is free to move if there is one.
    """

    _known: dict[bytes, bool] = field(default_factory=dict, init=False, repr=False)
    """
    The answer for each pose so far, by what matters of it.
    """

    @classmethod
    def from_arm(cls, *, arm: Arm) -> ReachFromAnywhere:
        """
        :return: The reach of an arm from wherever its robot can stand.
        """
        reach = ReachOfAnArm(robot=arm._robot, arm=arm, is_base_free=True)
        return cls(reach=reach)

    def allows(self, *, world_T_tool: np.ndarray) -> bool:
        """
        :param world_T_tool: Where the frame of the tool is to be.
        :return: Whether the joints allow it from anywhere that the robot can stand.
        """
        stands = self.reach.robot.root.global_transform.to_np().copy()
        if isinstance(self.reach.robot, HasMobileBase):
            stands[:2, 3] = world_T_tool[:2, 3]
            height_and_tilt = np.append(
                world_T_tool[2, :3], world_T_tool[2, 3] - stands[2, 3]
            )
            what_matters = height_and_tilt
        else:
            what_matters = np.linalg.inv(stands) @ world_T_tool
        # adding zero makes a negative zero a positive one, which has other bytes
        key = (what_matters.round(3) + 0.0).tobytes()
        if key not in self._known:
            (self._known[key],) = self.reach.which_get_along(
                ways=[[world_T_tool]], stands=stands
            )
        return self._known[key]


@functools.lru_cache(maxsize=4)
def reach_from_anywhere_of(arm: Arm) -> ReachFromAnywhere:
    """
    :return: The reach of an arm, which is kept, since its joints never change.
    """
    return ReachFromAnywhere.from_arm(arm=arm)


@dataclass(eq=False, kw_only=True)
class CanReach(YesOrNo):
    """
    Whether the joints of an arm allow a whole pick-up with a grasp from any place to
    stand: to come close, to take hold, and to lift.

    It says nothing about what would be in the way. It is not known for a hand without
    two fingers, since CRAM does not tell where such a hand holds something.
    """

    grasp: GraspCandidate
    """
    The grasp.
    """

    arm: Arm
    """
    The arm.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "grasp"

    @property
    def said(self) -> bool | NotKnown:
        """
        Yes, no or not known.
        """
        if not isinstance(self.arm.end_effector, HasTwoFingers):
            return NOT_KNOWN
        reach = reach_from_anywhere_of(self.arm)
        return all(reach.allows(world_T_tool=each) for each in self.poses_of_tool)

    @property
    def poses_of_tool(self) -> list[np.ndarray]:
        """
        Where CRAM's pick-up brings the frame of the tool, in the world.
        """
        pick_up = PickUpAction(grasp_candidate=self.grasp, arm=self.arm)
        poses = pick_up.grasp_pose_sequence(
            reference_T_grasp=self.grasp.grasp_pose,
            end_effector=self.arm.end_effector,
            grasp_candidate=self.grasp,
        )
        before, at_grasp = (
            each.reference_frame.global_transform.to_np() @ each.to_np()
            for each in (poses.pre_grasp, poses.grasp)
        )
        lifted = at_grasp.copy()
        lifted[2, 3] += pick_up.retreat_distance
        return [at_grasp, lifted, before]
