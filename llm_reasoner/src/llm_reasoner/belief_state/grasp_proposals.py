"""
The grasps a language model proposes for a thing by stating their parameters: placed on
the shape of the thing and kept with the grasps the thing offers, as hypotheses.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from semantic_digital_twin.semantic_annotations.mixins import IsGraspable

from llm_reasoner.belief_state.exceptions import (
    GraspParametersOfAnotherKind,
    ProposedGraspMissesTheThing,
)
from llm_reasoner.belief_state.grasp_kinds import GraspParameter
from llm_reasoner.belief_state.grasp_measures import GraspGeometry
from llm_reasoner.belief_state.grasps import (
    OfferedGrasps,
    PlacedGraspCandidate,
    StatedByAModel,
)
from llm_reasoner.exceptions import LLMReasonerError


# %% a proposed grasp
@dataclass(eq=False, kw_only=True)
class ProposedGrasp(PlacedGraspCandidate):
    """
    A grasp a language model proposed by stating its parameters.
    """

    material_between_fingers: float
    """
    How much material of the thing lies between the fingers along the closing axis, in
    metres, measured on the shapes the thing collides as.
    """

    @property
    def width_along_closing_axis(self) -> float:
        """
        Unlike :attr:`GraspCandidate.width_along_closing_axis`, the material measured
        between the fingers, not the width of the whole thing.
        """
        return self.material_between_fingers


# %% proposing
@dataclass(kw_only=True)
class GraspProposals:
    """
    Places the grasps proposed for the things of the believed world and keeps them with
    the grasps the things offer.
    """

    offered: OfferedGrasps
    """
    The grasps the things offer, which a proposed grasp is kept with.
    """

    geometry: GraspGeometry
    """
    Measures the material a proposed grasp closes on.
    """

    def proposal_problem(
        self,
        *,
        graspable: IsGraspable,
        parameter_values: Mapping[GraspParameter, float],
    ) -> LLMReasonerError | None:
        """
        :param graspable: A graspable thing of the believed world.
        :param parameter_values: The values a grasp is proposed with, by parameter.
        :return: Why no grasp with those values can be placed on the thing, or ``None``
            when one can.
        """
        applied = self.offered.applied_strategy(graspable=graspable)
        grasp_kind = applied.grasp_kind
        missing = [
            parameter
            for parameter in grasp_kind.parameters
            if parameter not in parameter_values
        ]
        foreign = [
            parameter
            for parameter in parameter_values
            if parameter not in grasp_kind.parameters
        ]
        if missing or foreign:
            return GraspParametersOfAnotherKind(
                grasp_kind_name=grasp_kind.grasp_type.__name__,
                missing_parameters=missing,
                foreign_parameters=foreign,
            )
        placed = grasp_kind.placed_grasp(parameter_values=parameter_values)
        if not placed.reaches_surface_of(graspable=applied.grasped_part):
            return ProposedGraspMissesTheThing(
                graspable_name=str(graspable.name),
                parameter_values=dict(parameter_values),
            )
        return None

    def propose_grasp(
        self,
        *,
        graspable: IsGraspable,
        parameter_values: Mapping[GraspParameter, float],
    ) -> ProposedGrasp:
        """
        Places a grasp on the thing and keeps it with the grasps the thing offers.

        :param graspable: A graspable thing of the believed world.
        :param parameter_values: A value for each parameter of the kind of grasp the
            thing is taken by.
        :return: The grasp, as wide as the material measured between its fingers.
        :raises LLMReasonerError: The :meth:`proposal_problem`, if there is one.
        """
        problem = self.proposal_problem(
            graspable=graspable, parameter_values=parameter_values
        )
        if problem is not None:
            raise problem
        applied = self.offered.applied_strategy(graspable=graspable)
        grasped_part = applied.grasped_part
        placed = applied.grasp_kind.placed_grasp(parameter_values=parameter_values)
        grasp_pose = placed.grasp_candidate(graspable=grasped_part).grasp_pose
        measures = self.geometry.measure_grasp(
            grasp=PlacedGraspCandidate(
                grasped_part, grasp_pose, object_relative_grasp=placed
            )
        )
        proposed = ProposedGrasp(
            grasped_part,
            grasp_pose,
            object_relative_grasp=placed,
            material_between_fingers=measures.material_between_fingers,
        )
        self.offered.keep_grasp(
            graspable=graspable, grasp=proposed, origin=StatedByAModel()
        )
        return proposed
