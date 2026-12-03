"""
The grasps the graspable things of the believed world offer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable


# %% the grasps kept
@dataclass(kw_only=True)
class OfferedGrasps:
    """
    The grasps each graspable thing offers, taken on first asking and kept, so that a
    grasp stays one object, and keeps its handle, across questions.

    .. note:: A grasp pose holds in the frame of the thing it takes hold of, so a kept
        grasp stays correct when the thing moves.
    """

    grasps_by_graspable: dict[IsGraspable, list[GraspCandidate]] = field(
        default_factory=dict, init=False
    )
    """
    The grasps taken so far, by the thing asked about.
    """

    def grasps_of(self, *, graspable: IsGraspable) -> list[GraspCandidate]:
        """
        :param graspable: A graspable thing of the believed world.
        :return: The grasps it offers, the same objects on every asking.
        """
        if graspable not in self.grasps_by_graspable:
            self.grasps_by_graspable[graspable] = graspable.grasp_candidates()
        return self.grasps_by_graspable[graspable]
