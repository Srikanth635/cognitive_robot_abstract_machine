"""
What a pick-up tried by a grasp did to the thing it grasped: how far the thing rose, how
it tilted, and how it sits in the gripper against what the grasp aimed at.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy.spatial.transform import Rotation
from typing_extensions import Any, Self


# %% how an outcome is taken and told
class GraspOutcomeMethod(StrEnum):
    """
    How the outcome of a grasp is taken, in the words a model is told.
    """

    PICK_UP_TRIED_IN_SIMULATION = (
        "a pick-up by the grasp tried in a physics simulation of the believed world; "
        "read from where the object and the gripper stood before and after it, the "
        "gripper where its joints were commanded to be"
    )
    """
    Read from a pick-up tried in a physics simulation.
    """


class GraspAxis(StrEnum):
    """
    The axes of a grasp, as a model is told them.
    """

    APPROACH = "approach"
    """
    The direction the gripper travels towards the thing.
    """

    CLOSING = "closing"
    """
    The direction the fingers close along.
    """

    LATERAL = "lateral"
    """
    The direction square to the other two.
    """


class GraspOutcomeKey(StrEnum):
    """
    The keys of an outcome as a model is told it.
    """

    MOTION_COMPLETED = "motion_completed"
    """
    Whether the robot went through every step of the pick-up.
    """

    RAISED_BY = "raised_by"
    """
    How far the thing rose.
    """

    TILTED_BY = "tilted_by"
    """
    How far the thing's upright axis turned away from where it pointed.
    """

    SHIFT_IN_GRIPPER = "shift_in_gripper"
    """
    How far the thing lies from where the grasp aimed to hold it, by grasp axis.
    """

    TURN_IN_GRIPPER = "turn_in_gripper"
    """
    How far the thing is turned from how the grasp aimed to hold it, by grasp axis.
    """

    PARAMETERS_AIMING_WHERE_IT_SETTLED = "parameters_aiming_where_it_settled"
    """
    The parameters of the grasp that would aim at how the thing came to sit in the
    gripper, turned as it ended.
    """


# %% the outcome
@dataclass(frozen=True, kw_only=True)
class GraspOutcome:
    """
    What a pick-up tried by a grasp did to the thing it grasped.
    """

    motion_completed: bool
    """
    Whether the robot went through every step of the pick-up.
    """

    raised_by: float
    """
    How far the thing rose from where it rested to where it was at the end, in metres.
    """

    tilted_by: float
    """
    The angle in radians between where the thing's upright axis pointed before and at
    the end.
    """

    shift_in_gripper: dict[GraspAxis, float]
    """
    How far the thing lies from where the grasp aimed to hold it in the gripper at the
    end, along each axis of the gripper's grasp frame, in metres.
    """

    turn_in_gripper: dict[GraspAxis, float]
    """
    How far the thing is turned from how the grasp aimed to hold it in the gripper at
    the end, as a rotation vector about the axes of the gripper's grasp frame, in
    radians.
    """

    @classmethod
    def from_grasp_held(
        cls,
        *,
        motion_completed: bool,
        aimed_grasp: np.ndarray,
        held_grasp: np.ndarray,
        world_T_thing_before: np.ndarray,
        world_T_thing_after: np.ndarray,
    ) -> Self:
        """
        :param motion_completed: Whether the robot went through every step.
        :param aimed_grasp: The grasp frame the pick-up aimed at, in the thing's frame.
        :param held_grasp: The grasp frame of the gripper at the end, in the thing's
            frame.
        :param world_T_thing_before: Where the thing was before the pick-up.
        :param world_T_thing_after: Where the thing was at its end.
        :return: The outcome those poses show.
        """
        motion_in_gripper = np.linalg.inv(held_grasp) @ aimed_grasp
        turn = Rotation.from_matrix(motion_in_gripper[:3, :3]).as_rotvec()
        upright_before = world_T_thing_before[:3, 2]
        upright_after = world_T_thing_after[:3, 2]
        return cls(
            motion_completed=motion_completed,
            raised_by=float(world_T_thing_after[2, 3] - world_T_thing_before[2, 3]),
            tilted_by=math.acos(
                max(-1.0, min(1.0, float(upright_before @ upright_after)))
            ),
            shift_in_gripper={
                axis: float(value)
                for axis, value in zip(GraspAxis, motion_in_gripper[:3, 3])
            },
            turn_in_gripper={
                axis: float(value) for axis, value in zip(GraspAxis, turn)
            },
        )

    def to_statement(self) -> dict[str, Any]:
        """
        :return: The outcome as a tool states it to a model, as JSON data.
        """
        return {
            GraspOutcomeKey.MOTION_COMPLETED: self.motion_completed,
            GraspOutcomeKey.RAISED_BY: self.raised_by,
            GraspOutcomeKey.TILTED_BY: self.tilted_by,
            GraspOutcomeKey.SHIFT_IN_GRIPPER: self.shift_in_gripper,
            GraspOutcomeKey.TURN_IN_GRIPPER: self.turn_in_gripper,
        }
