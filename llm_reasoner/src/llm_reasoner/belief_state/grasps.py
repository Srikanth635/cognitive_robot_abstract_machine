"""
The grasps the graspable things of the believed world offer, and how the grasps of a
thing are taken.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from coraplex.querying.grasp_closeness import GraspCloseness
from krrood.bounds import Bounds
from krrood_spatial_math.spatial_types import Pose2D
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.grasping.grasp_strategies import PinchTheTopOfAWall
from semantic_digital_twin.grasping.surface_grasp import SurfaceGrasp
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import Plate

from llm_reasoner.evidence.evidence_grade import EvidenceGrade


# %% how grasps are taken
class GraspMethod(StrEnum):
    """
    How the grasps of a thing are taken, in the words a model is told.
    """

    OFFERED_BY_THE_KIND = (
        "the grasps the object's kind offers by default, without a model of where "
        "it may be grasped; for most kinds the object's origin approached from "
        "evenly spaced yaws about its vertical axis, its shape not considered"
    )
    """
    The grasps the thing's kind offers, which for most kinds ignore its shape.
    """

    PINCHES_AROUND_THE_WALL_TOP = (
        "pinches of the top of the object's wall from straight above, closing across "
        "the wall, evenly spaced around the object's vertical axis; the top of the "
        "wall and its thickness are measured on the object's shape"
    )
    """
    Pinches of the top of the thing's wall, measured on its shape.
    """


@dataclass(kw_only=True)
class GraspSource(ABC):
    """
    One way of taking the grasps a thing offers.
    """

    @property
    @abstractmethod
    def method(self) -> GraspMethod:
        """
        How the grasps are taken.
        """

    @property
    @abstractmethod
    def grade(self) -> EvidenceGrade:
        """
        How the grasps are backed.
        """

    @abstractmethod
    def grasps_of(self, *, graspable: IsGraspable) -> list[GraspCandidate]:
        """
        :param graspable: A graspable thing.
        :return: The grasps it offers, taken this way.
        """


@dataclass(kw_only=True)
class GraspsOfferedByTheKind(GraspSource):
    """
    The grasps the kind of a thing offers by itself.
    """

    @property
    def method(self) -> GraspMethod:
        return GraspMethod.OFFERED_BY_THE_KIND

    @property
    def grade(self) -> EvidenceGrade:
        return EvidenceGrade.CONVENTIONAL

    def grasps_of(self, *, graspable: IsGraspable) -> list[GraspCandidate]:
        return graspable.grasp_candidates()


@dataclass(kw_only=True)
class PinchesAroundTheWallTop(GraspSource):
    """
    Pinches of the top of a thing's wall from straight above, evenly spaced around the
    thing, each in the middle of what :attr:`strategy` allows.
    """

    strategy: PinchTheTopOfAWall = field(default_factory=PinchTheTopOfAWall)
    """
    Where the top of a wall may be pinched.
    """

    @property
    def method(self) -> GraspMethod:
        return GraspMethod.PINCHES_AROUND_THE_WALL_TOP

    @property
    def grade(self) -> EvidenceGrade:
        return EvidenceGrade.DERIVED

    def grasps_of(self, *, graspable: IsGraspable) -> list[GraspCandidate]:
        surface = graspable.grasp_surface()
        wall_thickness = self.strategy.depth_unit(graspable=graspable, surface=surface)
        pinches = [
            SurfaceGrasp(
                yaw=float(yaw),
                height=self._middle(bounds=self.strategy.grasped_heights(surface)),
                depth=self._middle(bounds=self.strategy.depth) * wall_thickness,
                pitch=self.strategy.pitch.lower,
                roll=self._middle(bounds=self.strategy.roll),
            )
            for yaw in np.linspace(
                self.strategy.yaw.lower,
                self.strategy.yaw.upper,
                graspable.grasp_candidate_count,
                endpoint=False,
            )
        ]
        return [
            pinch.grasp_candidate(graspable=graspable)
            for pinch in pinches
            if pinch.reaches_surface_of(graspable=graspable)
        ]

    @staticmethod
    def _middle(*, bounds: Bounds[float]) -> float:
        """
        :return: The value halfway between the two bounds.
        """
        return (bounds.lower + bounds.upper) / 2


# %% the grasps kept
@dataclass(kw_only=True)
class OfferedGrasps:
    """
    The grasps each graspable thing offers, taken on first asking and kept, so that a
    grasp stays one object, and keeps its handle, across questions.

    .. note:: A grasp pose holds in the frame of the thing it takes hold of, so a kept
        grasp stays correct when the thing moves.
    """

    sources_by_kind: dict[type[IsGraspable], GraspSource] = field(
        default_factory=lambda: {Plate: PinchesAroundTheWallTop()}
    )
    """
    How the grasps of the things of a kind are taken, for the kinds whose own grasps
    cannot take them; the first kind a thing is of decides.
    """

    source_of_other_kinds: GraspSource = field(default_factory=GraspsOfferedByTheKind)
    """
    How the grasps of a thing of any other kind are taken.
    """

    grasps_by_graspable: dict[IsGraspable, list[GraspCandidate]] = field(
        default_factory=dict, init=False
    )
    """
    The grasps taken so far, by the thing asked about.
    """

    def grasp_source(self, *, graspable: IsGraspable) -> GraspSource:
        """
        :param graspable: A graspable thing of the believed world.
        :return: How its grasps are taken.
        """
        return next(
            (
                source
                for kind, source in self.sources_by_kind.items()
                if isinstance(graspable, kind)
            ),
            self.source_of_other_kinds,
        )

    def grasps_of(self, *, graspable: IsGraspable) -> list[GraspCandidate]:
        """
        :param graspable: A graspable thing of the believed world.
        :return: The grasps it offers, the same objects on every asking.
        """
        if graspable not in self.grasps_by_graspable:
            self.grasps_by_graspable[graspable] = self.grasp_source(
                graspable=graspable
            ).grasps_of(graspable=graspable)
        return self.grasps_by_graspable[graspable]

    def closest_grasps(
        self, *, graspable: IsGraspable, standing_pose: Pose2D, grasp_count: int
    ) -> list[GraspCandidate]:
        """
        :param graspable: A graspable thing of the believed world.
        :param standing_pose: Where the robot would stand, in the frame of the world.
        :param grasp_count: How many grasps are given at most.
        :return: The grasps kept for the thing that lie closest to the standing pose,
            the closest first.
        """
        world_T_object = graspable.root.global_transform.to_np()
        world_P_standing = standing_pose.pose.to_np()[:, 3]
        return sorted(
            self.grasps_of(graspable=graspable),
            key=lambda grasp: GraspCloseness.from_grasp(
                grasp=grasp,
                world_T_object=world_T_object,
                world_P_standing=world_P_standing,
            ),
        )[:grasp_count]
