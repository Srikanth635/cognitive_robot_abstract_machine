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
from semantic_digital_twin.grasping.grasp_strategies import (
    GraspStrategy,
    PinchTheTopOfAWall,
)
from semantic_digital_twin.grasping.object_relative_grasp import (
    ObjectRelativeGrasp,
    draw_grasps,
)
from semantic_digital_twin.grasping.surface_grasp import SurfaceGrasp
from semantic_digital_twin.semantic_annotations.mixins import (
    HasDrawnGraspsByDefault,
    IsGraspable,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import Plate
from typing_extensions import Any

from llm_reasoner.belief_state.exceptions import GraspNotKept
from llm_reasoner.belief_state.grasp_kinds import GraspKind, GraspKinds, GraspParameter
from llm_reasoner.belief_state.grasp_outcomes import GraspOutcome, GraspOutcomeKey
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

    PLACED_FROM_STATED_PARAMETERS = (
        "placed on the object's shape from parameters a language model stated; a "
        "hypothesis until a trial shows whether it holds"
    )
    """
    A grasp placed from the parameters a model stated.
    """

    DRAWN_WHERE_THE_KIND_ALLOWS = (
        "grasps drawn at random from the ranges the grasp strategy of the object's "
        "kind allows, each placed on the object's shape"
    )
    """
    Grasps drawn from the ranges of the strategy of the thing's kind.
    """


class GraspStrategyMethod(StrEnum):
    """
    How what a grasp strategy allows on a thing is taken, in the words a model is told.
    """

    RANGES_ON_THE_SHAPE = (
        "the ranges of the grasp strategy the object's grasps are taken by, a fixed "
        "rule for the kind of object; heights and depths are scaled to the object's "
        "shape"
    )
    """
    The ranges of the strategy, those of height and depth scaled to the thing's shape.
    """


# %% grasps placed by parameters
@dataclass(eq=False, kw_only=True)
class PlacedGraspCandidate(GraspCandidate):
    """
    A grasp whose pose was computed from parameters relative to the thing it takes hold
    of.
    """

    object_relative_grasp: ObjectRelativeGrasp
    """
    The parameters the pose was computed from, on the shape of the thing.
    """


@dataclass(eq=False, kw_only=True)
class WallPinch(PlacedGraspCandidate):
    """
    A grasp pinching a wall of an object: the fingers close across the wall, not
    around the object.
    """

    wall_thickness: float
    """
    How thick the wall is where it is pinched, in metres.
    """

    @property
    def width_along_closing_axis(self) -> float:
        """
        Unlike :attr:`GraspCandidate.width_along_closing_axis`, the thickness of the
        wall pinched, which is all that stands between the fingers.
        """
        return self.wall_thickness


@dataclass(kw_only=True)
class GraspOrigin(ABC):
    """
    How grasps came to be: how they were taken and how well that backs them.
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


@dataclass(kw_only=True)
class StatedByAModel(GraspOrigin):
    """
    The grasps a language model proposed by stating their parameters.
    """

    @property
    def method(self) -> GraspMethod:
        return GraspMethod.PLACED_FROM_STATED_PARAMETERS

    @property
    def grade(self) -> EvidenceGrade:
        return EvidenceGrade.GENERATED


@dataclass(kw_only=True)
class GraspSource(GraspOrigin):
    """
    One way of taking the grasps a thing offers.
    """

    @abstractmethod
    def grasps_of(self, *, graspable: IsGraspable) -> list[GraspCandidate]:
        """
        :param graspable: A graspable thing.
        :return: The grasps it offers, taken this way.
        """

    def grasp_strategy(self, *, graspable: IsGraspable) -> GraspStrategy:
        """
        :param graspable: A graspable thing.
        :return: Where the thing may be grasped, as this way of taking grasps has it:
            the strategy of the kind of the part it is grasped at.
        """
        return graspable.grasped_part().grasp_strategy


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
class GraspsDrawnWhereTheKindAllows(GraspSource):
    """
    Grasps drawn from where the strategy of a thing's kind allows the part it is grasped
    at to be grasped, each keeping the parameters it was drawn with.
    """

    @property
    def method(self) -> GraspMethod:
        return GraspMethod.DRAWN_WHERE_THE_KIND_ALLOWS

    @property
    def grade(self) -> EvidenceGrade:
        return EvidenceGrade.DERIVED

    def grasps_of(self, *, graspable: IsGraspable) -> list[GraspCandidate]:
        part = graspable.grasped_part()
        drawn = draw_grasps(
            part.grasp_strategy.statement(part), part.grasp_candidate_count
        )
        return [
            PlacedGraspCandidate(
                part,
                grasp.grasp_candidate(graspable=part).grasp_pose,
                object_relative_grasp=grasp,
            )
            for grasp in drawn
            if grasp.reaches_surface_of(graspable=part)
        ]


@dataclass(kw_only=True)
class PinchesAroundTheWallTop(GraspSource):
    """
    Pinches of the top of a thing's wall from straight above, evenly spaced around the
    thing, each in the middle of what :attr:`strategy` allows and as wide as the wall is
    thick.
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
            WallPinch(
                graspable,
                pinch.grasp_candidate(graspable=graspable).grasp_pose,
                object_relative_grasp=pinch,
                wall_thickness=wall_thickness,
            )
            for pinch in pinches
            if pinch.reaches_surface_of(graspable=graspable)
        ]

    def grasp_strategy(self, *, graspable: IsGraspable) -> GraspStrategy:
        """
        Differs from :meth:`GraspSource.grasp_strategy` in answering :attr:`strategy`,
        whatever the kind of the thing.
        """
        return self.strategy

    @staticmethod
    def _middle(*, bounds: Bounds[float]) -> float:
        """
        :return: The value halfway between the two bounds.
        """
        return (bounds.lower + bounds.upper) / 2


# %% a strategy applied to a thing
@dataclass(kw_only=True)
class AppliedGraspStrategy:
    """
    A grasp strategy applied to one thing: where that thing may be grasped.
    """

    grasped_part: IsGraspable
    """
    The thing the grasps take hold of: the thing itself, or the part it is grasped at.
    """

    strategy: GraspStrategy
    """
    The strategy.
    """

    grasp_kind: GraspKind
    """
    The kind of the grasps the strategy allows.
    """

    parameter_ranges: dict[GraspParameter, Bounds[float]]
    """
    The range the strategy allows each parameter of a grasp on :attr:`grasped_part`, in
    the unit a grasp has its value in.
    """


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
        default_factory=lambda: {
            Plate: PinchesAroundTheWallTop(),
            HasDrawnGraspsByDefault: GraspsDrawnWhereTheKindAllows(),
        }
    )
    """
    How the grasps of the things grasped at a part of a kind are taken, for the kinds
    whose grasps are not taken as the kind offers them; the first kind the part is of
    decides.
    """

    source_of_other_kinds: GraspSource = field(default_factory=GraspsOfferedByTheKind)
    """
    How the grasps of a thing of any other kind are taken.
    """

    grasp_kinds: GraspKinds = field(default_factory=GraspKinds)
    """
    The kinds of grasp whose parameters are told.
    """

    grasps_by_graspable: dict[IsGraspable, list[GraspCandidate]] = field(
        default_factory=dict, init=False
    )
    """
    The grasps taken so far, by the thing asked about.
    """

    origin_by_grasp: dict[GraspCandidate, GraspOrigin] = field(
        default_factory=dict, init=False
    )
    """
    How each grasp kept came to be.
    """

    outcomes_by_grasp: dict[GraspCandidate, list[GraspOutcome]] = field(
        default_factory=dict, init=False
    )
    """
    What the pick-ups tried by a grasp did to the thing, in the order they were tried.
    """

    def grasp_source(self, *, graspable: IsGraspable) -> GraspSource:
        """
        :param graspable: A graspable thing of the believed world.
        :return: How its grasps are taken.
        """
        grasped_part = graspable.grasped_part()
        return next(
            (
                source
                for kind, source in self.sources_by_kind.items()
                if isinstance(grasped_part, kind)
            ),
            self.source_of_other_kinds,
        )

    def applied_strategy(self, *, graspable: IsGraspable) -> AppliedGraspStrategy:
        """
        :param graspable: A graspable thing of the believed world.
        :return: The strategy its grasps are taken by, applied to the part it is
            grasped at.
        :raises NoGraspGeometry: If that part has no shape the ranges are measured on.
        """
        grasped_part = graspable.grasped_part()
        strategy = self.grasp_source(graspable=graspable).grasp_strategy(
            graspable=graspable
        )
        grasp_kind = self.grasp_kinds.strategy_kind(strategy=strategy)
        return AppliedGraspStrategy(
            grasped_part=grasped_part,
            strategy=strategy,
            grasp_kind=grasp_kind,
            parameter_ranges=grasp_kind.allowed_ranges(
                strategy=strategy, graspable=grasped_part
            ),
        )

    def parameter_values(self, *, grasp: GraspCandidate) -> dict[GraspParameter, float]:
        """
        :param grasp: A grasp of a thing of the believed world.
        :return: The value of each parameter the grasp was placed by; none for a grasp
            that no parameters placed.
        """
        if not isinstance(grasp, PlacedGraspCandidate):
            return {}
        placed = grasp.object_relative_grasp
        return self.grasp_kinds.grasp_kind(grasp=placed).parameter_values(grasp=placed)

    def grasps_of(self, *, graspable: IsGraspable) -> list[GraspCandidate]:
        """
        :param graspable: A graspable thing of the believed world.
        :return: The grasps it offers, the same objects on every asking.
        """
        if graspable not in self.grasps_by_graspable:
            source = self.grasp_source(graspable=graspable)
            taken = source.grasps_of(graspable=graspable)
            self.grasps_by_graspable[graspable] = taken
            self.origin_by_grasp.update({grasp: source for grasp in taken})
        return self.grasps_by_graspable[graspable]

    def keep_grasp(
        self, *, graspable: IsGraspable, grasp: GraspCandidate, origin: GraspOrigin
    ) -> None:
        """
        Keeps a grasp with the grasps the thing offers, after them.

        :param graspable: A graspable thing of the believed world.
        :param grasp: A grasp of the thing that is not among those kept for it.
        :param origin: How the grasp came to be.
        """
        self.grasps_of(graspable=graspable).append(grasp)
        self.origin_by_grasp[grasp] = origin

    def keep_outcome(self, *, grasp: GraspCandidate, outcome: GraspOutcome) -> None:
        """
        Keeps what a pick-up tried by a grasp did, after what was kept for it before.

        :param grasp: A grasp of a thing of the believed world.
        :param outcome: What a pick-up tried by the grasp did to the thing.
        """
        self.outcomes_by_grasp.setdefault(grasp, []).append(outcome)

    def outcomes_tried(self, *, grasp: GraspCandidate) -> list[GraspOutcome]:
        """
        :param grasp: A grasp of a thing of the believed world.
        :return: What the pick-ups tried by the grasp did, in the order they were
            tried; none for a grasp never tried.
        """
        return list(self.outcomes_by_grasp.get(grasp, []))

    def parameters_aiming_where_settled(
        self, *, grasp: GraspCandidate, outcome: GraspOutcome
    ) -> dict[GraspParameter, float]:
        """
        :param grasp: A grasp of a thing of the believed world.
        :param outcome: What a pick-up tried by the grasp did to the thing.
        :return: The parameter values of the grasp of the same kind that would aim at
            how the thing came to sit in the gripper, turned as it ended; none for a
            grasp that no parameters placed.

        .. note:: A hypothesis: it holds where the thing was lifted and settled against
            the fingers, and follows the turn only, not the shift.
        """
        if not isinstance(grasp, PlacedGraspCandidate):
            return {}
        placed = grasp.object_relative_grasp
        return self.grasp_kinds.grasp_kind(grasp=placed).parameter_values_turned(
            grasp=placed,
            graspable=grasp.graspable,
            turn={axis: -turned for axis, turned in outcome.turn_in_gripper.items()},
        )

    def told_outcome(
        self, *, grasp: GraspCandidate, outcome: GraspOutcome
    ) -> dict[str, Any]:
        """
        :param grasp: A grasp of a thing of the believed world.
        :param outcome: What a pick-up tried by the grasp did to the thing.
        :return: The outcome as a tool states it to a model, for a grasp that
            parameters placed with the :meth:`parameters_aiming_where_settled`.
        """
        told = outcome.to_statement()
        settled = self.parameters_aiming_where_settled(grasp=grasp, outcome=outcome)
        if settled:
            told[GraspOutcomeKey.PARAMETERS_AIMING_WHERE_IT_SETTLED] = settled
        return told

    def grasp_origin(self, *, grasp: GraspCandidate) -> GraspOrigin:
        """
        :param grasp: A grasp kept for a thing of the believed world.
        :return: How the grasp came to be.
        :raises GraspNotKept: If the grasp is kept for no thing.
        """
        if grasp not in self.origin_by_grasp:
            raise GraspNotKept(grasp_type_name=type(grasp).__name__)
        return self.origin_by_grasp[grasp]

    def graspable_offering(self, *, grasp: GraspCandidate) -> IsGraspable:
        """
        :param grasp: A grasp kept for a thing of the believed world.
        :return: The thing the grasp is kept for, which the grasp takes hold of itself
            or at one of its parts.
        :raises GraspNotKept: If the grasp is kept for no thing.
        """
        for graspable, kept in self.grasps_by_graspable.items():
            if any(grasp is each for each in kept):
                return graspable
        raise GraspNotKept(grasp_type_name=type(grasp).__name__)

    def grasps_kept_beside(self, *, grasps: list[Any]) -> list[GraspCandidate]:
        """
        :param grasps: Individuals, those of them that are grasps kept for things of
            the believed world taken as the grasps those things offered at some time.
        :return: The grasps kept for the same things that are not among them, such as
            a grasp proposed since, in the order they are kept.
        """
        things = [
            thing
            for thing, kept in self.grasps_by_graspable.items()
            if any(grasp is each for grasp in grasps for each in kept)
        ]
        return [
            kept_grasp
            for thing in things
            for kept_grasp in self.grasps_by_graspable[thing]
            if not any(kept_grasp is grasp for grasp in grasps)
        ]

    def parameters_outside_ranges(
        self, *, grasp: GraspCandidate
    ) -> list[GraspParameter]:
        """
        :param grasp: A grasp kept for a thing of the believed world.
        :return: The parameters the grasp was placed by whose value lies outside the
            range the thing's strategy allows; none for a grasp that no parameters
            placed.
        """
        parameter_values = self.parameter_values(grasp=grasp)
        if not parameter_values:
            return []
        ranges = self.applied_strategy(
            graspable=self.graspable_offering(grasp=grasp)
        ).parameter_ranges
        return [
            parameter
            for parameter, value in parameter_values.items()
            if not ranges[parameter].lower <= value <= ranges[parameter].upper
        ]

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
