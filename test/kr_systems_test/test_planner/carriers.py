"""
Carriers that do not have to find out how to move.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
from semantic_digital_twin.semantic_annotations.mixins import (
    HasMovableJoint,
    IsGraspable,
)

from kr_systems.planner.goals.aims import GoalInWorld
from kr_systems.planner.execution.carrying_out import Carrier, CoraplexCarrier, Errand
from kr_systems.planner.plans.frame_actions import FrameAction
from kr_systems.planner.execution.places import Places
from kr_systems.planner.plans.planning import Bring


@dataclass(kw_only=True)
class InstantCarrier(Carrier):
    """
    Puts things where they should go at once, except for those that it cannot take.
    """

    too_heavy: list[IsGraspable] = field(default_factory=list)
    """
    What stays where it is.
    """

    stuck: list[HasMovableJoint] = field(default_factory=list)
    """
    What it can neither open nor shut.
    """

    asked: list[str] = field(default_factory=list)
    """
    Everything that it was asked to do, in words.
    """

    unknown: list[str] = field(default_factory=list)
    """
    The actions of the frames that it has no skill for.
    """

    def carry_out(self, *, action: Bring | FrameAction, goal: GoalInWorld) -> bool:
        self.asked.append(str(action))
        if not isinstance(action, Bring):
            if action.moved_part in self.stuck:
                return False
            if action.moved_part is not None:
                set_open(part=action.moved_part, is_open=action.opened is not None)
            if action.taken is not None:
                self._hold(thing=action.taken, action=action)
            return True
        places = Places(goal=goal).of(
            thing=action.thing, destination=action.destination
        )
        if action.thing in self.too_heavy or not places:
            return False
        thing, pose = action.thing.root, places[0].first_pose
        frame, world = pose.reference_frame, thing._world
        if thing.parent_kinematic_structure_entity is not world.root:
            with world.modify_world():
                world.move_branch(branch_root=thing, new_parent=world.root)
        thing.parent_connection.origin = HomogeneousTransformationMatrix3Dimensional(
            pose.to_np(), reference_frame=frame
        )
        return True

    @staticmethod
    def _hold(*, thing: IsGraspable, action: FrameAction) -> None:
        """
        Put a thing into the hand of an action.
        """
        (robot,) = thing.root._world.get_semantic_annotations_by_type(
            semantic_annotation_type=AbstractRobot
        )
        (arm,) = [each for each in robot.all_arms if each.end_effector is action.hand]
        put_in_hand(thing=thing, arm=arm)

    def cannot_do(self, *, action: FrameAction) -> bool:
        return action.frame.name in self.unknown


def put_in_hand(*, thing: IsGraspable, arm: Arm) -> None:
    """
    Hang a thing under a hand, where it stays until it is put down.
    """
    world = thing.root._world
    tool_frame = arm.end_effector.tool_frame
    thing.root.parent_connection.origin = HomogeneousTransformationMatrix3Dimensional(
        np.eye(4), reference_frame=tool_frame
    )
    with world.modify_world():
        world.move_branch(branch_root=thing.root, new_parent=tool_frame)


def set_open(*, part: HasMovableJoint, is_open: bool) -> None:
    """
    Open a door or a drawer as far as it goes, or shut it.
    """
    limits = part.movable_joint.dof.limits
    ends = sorted((limits.lower.position, limits.upper.position), key=abs)
    part.movable_joint.position = ends[int(is_open)]


@dataclass(kw_only=True)
class ClumsyCarrier(CoraplexCarrier):
    """
    Can take a thing, but can never put it down.
    """

    spots: list[str] = field(default_factory=list)
    """
    Where it tried to put something down.
    """

    def _run(self, *, errand: Errand) -> bool:
        self.spots.append(errand.place_name)
        if not self._is_held(thing=errand.thing):
            put_in_hand(thing=errand.thing, arm=self.robot.all_arms[0])
        return False
