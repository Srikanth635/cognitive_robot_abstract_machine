"""
What the believed world knows of how the values of one nested description have to fit
together.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from typing_extensions import Any

from llm_reasoner.subagents import DescriptionCheck


# %% names
class GraspField(StrEnum):
    """
    The fields of a grasp candidate the check reads.
    """

    GRASPABLE = "graspable"
    """
    The thing the grasp takes hold of.
    """

    GRASP_POSE = "grasp_pose"
    """
    Where the gripper takes hold.
    """


class GraspProblem(StrEnum):
    """
    Why the values of a grasp do not fit together, as the model is told.
    """

    POSE_NOT_IN_THE_GRASPABLES_FRAME = (
        "The grasp pose is not in the frame of the body of the thing grasped; give a "
        "grasp pose the thing offers, as the belief state lists it, together with the "
        "thing it names as graspable."
    )
    """
    A grasp pose is given in another frame than that of the root body of its graspable.
    """


# %% the check
@dataclass(kw_only=True)
class GraspFrameCheck(DescriptionCheck):
    """
    Refuses a grasp whose pose is not in the frame of its graspable's root body.
    """

    def description_problem(
        self, *, described_type: type, field_values: Mapping[str, Any]
    ) -> str | None:
        if not issubclass(described_type, GraspCandidate):
            return None
        if not {GraspField.GRASPABLE, GraspField.GRASP_POSE} <= set(field_values):
            return None
        graspable = field_values[GraspField.GRASPABLE]
        if field_values[GraspField.GRASP_POSE].reference_frame is graspable.root:
            return None
        return GraspProblem.POSE_NOT_IN_THE_GRASPABLES_FRAME
