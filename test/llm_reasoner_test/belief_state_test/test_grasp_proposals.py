"""
The grasps a model proposes by stating their parameters: placed on the shape of the
thing, kept with the grasps the thing offers, and told as hypotheses.
"""

from __future__ import annotations

import numpy as np
import pytest
from semantic_digital_twin.grasping.axial_grasp import AxialGrasp
from semantic_digital_twin.grasping.surface_grasp import SurfaceGrasp
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Fork,
    Plate,
)

from llm_reasoner.belief_state.exceptions import (
    GraspParametersOfAnotherKind,
    ProposedGraspMissesTheThing,
)
from llm_reasoner.belief_state.grasp_kinds import (
    AxialGraspKind,
    GraspKind,
    GraspParameter,
    SurfaceGraspKind,
)
from llm_reasoner.belief_state.grasps import GraspMethod, PinchesAroundTheWallTop
from llm_reasoner.belief_state.subagent import BeliefStateSubAgent
from llm_reasoner.belief_state.tools import (
    BeliefStateInputKey,
    BeliefStateResultKey,
    ListGraspCandidates,
    ProposeGrasp,
)
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValue, GradedValueKey, ValueSetup
from llm_reasoner.tools import ToolOutcome
from llm_reasoner.world_source.pr2_apartment import (
    Pr2InApartmentWithTableware,
    WorldBodyName,
)

from ..scripted_client import ScriptedToolClient


# %% the kinds of grasp, by their parameters
@pytest.mark.parametrize(
    ("kind", "grasp"),
    [
        (
            SurfaceGraspKind(),
            SurfaceGrasp(yaw=0.4, height=0.5, depth=0.003, pitch=1.3, roll=-0.1),
        ),
        (AxialGraspKind(), AxialGrasp(position=0.3, angle=0.2)),
    ],
)
def test_a_grasp_placed_from_the_values_of_a_grasp_has_those_values(
    kind: GraspKind, grasp: SurfaceGrasp | AxialGrasp
) -> None:
    values = kind.parameter_values(grasp=grasp)
    assert list(values) == kind.parameters
    assert kind.parameter_values(grasp=kind.placed_grasp(parameter_values=values)) == (
        values
    )


# %% the believed world
@pytest.fixture
def belief_state() -> BeliefState:
    """
    :return: A belief state over the PR2 in the apartment with its tableware, in which
        no grasp was proposed yet.
    """
    return BeliefState(world=Pr2InApartmentWithTableware().create_world())


@pytest.fixture
def plate(belief_state: BeliefState) -> Plate:
    """
    :return: The plate on the counter of the kitchen island.
    """
    (plate,) = [
        plate
        for plate in belief_state.world.get_semantic_annotations_by_type(Plate)
        if plate.root.name.name == WorldBodyName.PLATE_ON_THE_ISLAND
    ]
    return plate


@pytest.fixture
def tilted_values(belief_state: BeliefState, plate: Plate) -> dict:
    """
    :return: The parameter values of a pinch the plate offers, its pitch replaced by one
        beyond what the strategy of the plate's pinches allows.
    """
    grasps = belief_state.grasps
    (pinch, *_) = grasps.grasps_of(graspable=plate)
    beyond_the_range = (
        grasps.applied_strategy(graspable=plate)
        .parameter_ranges[GraspParameter.PITCH]
        .upper
        + 0.8
    )
    return {
        **grasps.parameter_values(grasp=pinch),
        GraspParameter.PITCH: beyond_the_range,
    }


# %% a grasp proposed for a thing
def test_a_proposed_grasp_lies_where_its_values_place_it_on_the_thing(
    belief_state: BeliefState, plate: Plate, tilted_values: dict
) -> None:
    proposed = belief_state.proposals.propose_grasp(
        graspable=plate, parameter_values=tilted_values
    )
    placed = SurfaceGraspKind().placed_grasp(parameter_values=tilted_values)
    np.testing.assert_allclose(
        proposed.grasp_pose.to_np(),
        placed.grasp_candidate(graspable=plate).grasp_pose.to_np(),
    )
    assert belief_state.grasps.parameter_values(grasp=proposed) == tilted_values


def test_a_proposed_grasp_is_kept_with_the_grasps_the_thing_offers(
    belief_state: BeliefState, plate: Plate, tilted_values: dict
) -> None:
    offered_before = list(belief_state.grasps.grasps_of(graspable=plate))
    proposed = belief_state.proposals.propose_grasp(
        graspable=plate, parameter_values=tilted_values
    )
    assert belief_state.grasps.grasps_of(graspable=plate) == [*offered_before, proposed]
    assert proposed in belief_state.referents()


def test_a_proposed_grasp_is_a_hypothesis_a_model_stated(
    belief_state: BeliefState, plate: Plate, tilted_values: dict
) -> None:
    grasps = belief_state.grasps
    (offered, *_) = grasps.grasps_of(graspable=plate)
    proposed = belief_state.proposals.propose_grasp(
        graspable=plate, parameter_values=tilted_values
    )
    origin = grasps.grasp_origin(grasp=proposed)
    assert origin.grade is EvidenceGrade.GENERATED
    assert origin.method is GraspMethod.PLACED_FROM_STATED_PARAMETERS
    assert grasps.grasp_origin(grasp=offered) is grasps.grasp_source(graspable=plate)


def test_the_parameters_a_proposed_grasp_leaves_the_ranges_by_are_named(
    belief_state: BeliefState, plate: Plate, tilted_values: dict
) -> None:
    grasps = belief_state.grasps
    (offered, *_) = grasps.grasps_of(graspable=plate)
    proposed = belief_state.proposals.propose_grasp(
        graspable=plate, parameter_values=tilted_values
    )
    assert grasps.parameters_outside_ranges(grasp=proposed) == [GraspParameter.PITCH]
    assert grasps.parameters_outside_ranges(grasp=offered) == []


def test_a_proposed_grasp_is_as_wide_as_the_material_between_its_fingers(
    belief_state: BeliefState, plate: Plate, tilted_values: dict
) -> None:
    proposed = belief_state.proposals.propose_grasp(
        graspable=plate, parameter_values=tilted_values
    )
    measures = belief_state.grasp_geometry.measure_grasp(grasp=proposed)
    assert measures.material_between_fingers > 0.0
    assert proposed.width_along_closing_axis == measures.material_between_fingers


def test_a_grasp_proposed_across_a_fork_lies_where_its_values_place_it(
    belief_state: BeliefState,
) -> None:
    (fork, *_) = belief_state.world.get_semantic_annotations_by_type(Fork)
    values = {GraspParameter.POSITION: 0.5, GraspParameter.ANGLE: 0.0}
    proposed = belief_state.proposals.propose_grasp(
        graspable=fork, parameter_values=values
    )
    part = fork.grasped_part()
    assert proposed.graspable is part
    np.testing.assert_allclose(
        proposed.grasp_pose.to_np(),
        AxialGraspKind()
        .placed_grasp(parameter_values=values)
        .grasp_candidate(graspable=part)
        .grasp_pose.to_np(),
    )


# %% a proposed grasp among the candidates of a pick-up read before it
def test_a_proposed_grasp_is_kept_beside_the_grasps_the_thing_offered_before(
    belief_state: BeliefState, plate: Plate, tilted_values: dict
) -> None:
    offered_before = list(belief_state.grasps.grasps_of(graspable=plate))
    proposed = belief_state.proposals.propose_grasp(
        graspable=plate, parameter_values=tilted_values
    )
    assert belief_state.grasps.grasps_kept_beside(grasps=offered_before) == [proposed]
    assert (
        belief_state.grasps.grasps_kept_beside(grasps=[*offered_before, proposed]) == []
    )


def test_the_belief_states_subagent_adds_a_proposed_grasp_to_the_candidates(
    belief_state: BeliefState, plate: Plate, tilted_values: dict
) -> None:
    subagent = BeliefStateSubAgent(
        belief_state=belief_state, client=ScriptedToolClient()
    )
    offered_before = list(belief_state.grasps.grasps_of(graspable=plate))
    proposed = belief_state.proposals.propose_grasp(
        graspable=plate, parameter_values=tilted_values
    )
    assert subagent.candidates_added(candidates=offered_before) == [proposed]
    assert subagent.candidates_added(candidates=[plate]) == []


# %% proposals that cannot be placed
def test_values_of_another_kind_of_grasp_are_no_proposal_for_the_thing(
    belief_state: BeliefState, plate: Plate, tilted_values: dict
) -> None:
    without_roll = {
        parameter: value
        for parameter, value in tilted_values.items()
        if parameter is not GraspParameter.ROLL
    }
    problem = belief_state.proposals.proposal_problem(
        graspable=plate,
        parameter_values={**without_roll, GraspParameter.ANGLE: 0.0},
    )
    assert problem == GraspParametersOfAnotherKind(
        grasp_kind_name=SurfaceGrasp.__name__,
        missing_parameters=[GraspParameter.ROLL],
        foreign_parameters=[GraspParameter.ANGLE],
    )


def test_values_placing_a_grasp_off_the_thing_are_no_proposal_for_it(
    belief_state: BeliefState, plate: Plate, tilted_values: dict
) -> None:
    above_the_plate = {**tilted_values, GraspParameter.HEIGHT: 3.0}
    problem = belief_state.proposals.proposal_problem(
        graspable=plate, parameter_values=above_the_plate
    )
    assert problem == ProposedGraspMissesTheThing(
        graspable_name=str(plate.name), parameter_values=above_the_plate
    )


def test_values_that_place_a_grasp_on_the_thing_are_a_proposal_for_it(
    belief_state: BeliefState, plate: Plate, tilted_values: dict
) -> None:
    problem = belief_state.proposals.proposal_problem(
        graspable=plate, parameter_values=tilted_values
    )
    assert problem is None


# %% what a model is told of a proposal
def asked_to_propose(
    belief_state: BeliefState, handle_of: Plate | object, parameters: dict
) -> ToolOutcome:
    """
    :return: What the tool proposing grasps answers for the thing or grasp and the
        parameters a model states.
    """
    return ProposeGrasp(belief_state=belief_state).run(
        arguments={
            BeliefStateInputKey.HANDLE: belief_state.handles.handle_of(
                individual=handle_of
            ),
            BeliefStateInputKey.PARAMETERS: {
                parameter.value: value for parameter, value in parameters.items()
            },
        }
    )


def test_a_grasp_proposed_for_a_thing_is_told_as_a_hypothesis_with_its_values(
    belief_state: BeliefState, plate: Plate, tilted_values: dict
) -> None:
    told = asked_to_propose(belief_state, plate, tilted_values).content
    (*_, proposed) = belief_state.grasps.grasps_of(graspable=plate)
    handles = belief_state.handles
    assert told == {
        BeliefStateResultKey.HANDLE: handles.handle_of(individual=proposed),
        BeliefStateResultKey.GRASPABLE: handles.handle_of(individual=plate),
        BeliefStateResultKey.GRASP_POSE: GradedValue(
            value=belief_state.statement_form.state_value(value=proposed.grasp_pose),
            grade=EvidenceGrade.GENERATED,
            setup=ValueSetup(method=GraspMethod.PLACED_FROM_STATED_PARAMETERS),
        ).to_statement(),
        BeliefStateResultKey.PARAMETERS: tilted_values,
        BeliefStateResultKey.PARAMETERS_OUTSIDE_RANGES: [GraspParameter.PITCH],
    }


def test_a_grasp_proposed_like_another_keeps_the_values_not_stated_anew(
    belief_state: BeliefState, plate: Plate, tilted_values: dict
) -> None:
    (pinch, *_) = belief_state.grasps.grasps_of(graspable=plate)
    told = asked_to_propose(
        belief_state,
        pinch,
        {GraspParameter.PITCH: tilted_values[GraspParameter.PITCH]},
    ).content
    assert told[BeliefStateResultKey.PARAMETERS] == tilted_values


def test_a_proposed_grasp_is_listed_with_the_grasps_of_the_thing(
    belief_state: BeliefState, plate: Plate, tilted_values: dict
) -> None:
    proposal = asked_to_propose(belief_state, plate, tilted_values).content
    (*_, listed) = (
        ListGraspCandidates(belief_state=belief_state)
        .run(
            arguments={
                BeliefStateInputKey.HANDLE: belief_state.handles.handle_of(
                    individual=plate
                )
            }
        )
        .content[BeliefStateResultKey.GRASPS]
    )
    assert listed == proposal


def test_the_grasps_a_thing_offers_stay_told_as_its_source_took_them(
    belief_state: BeliefState, plate: Plate, tilted_values: dict
) -> None:
    asked_to_propose(belief_state, plate, tilted_values)
    (offered, *_) = (
        ListGraspCandidates(belief_state=belief_state)
        .run(
            arguments={
                BeliefStateInputKey.HANDLE: belief_state.handles.handle_of(
                    individual=plate
                )
            }
        )
        .content[BeliefStateResultKey.GRASPS]
    )
    source = PinchesAroundTheWallTop()
    assert offered[BeliefStateResultKey.GRASP_POSE][GradedValueKey.GRADE] is (
        source.grade
    )
    assert offered[BeliefStateResultKey.GRASP_POSE][GradedValueKey.METHOD] is (
        source.method
    )
    assert BeliefStateResultKey.PARAMETERS_OUTSIDE_RANGES not in offered


def test_values_that_cannot_be_placed_are_refused_with_the_reason(
    belief_state: BeliefState, plate: Plate, tilted_values: dict
) -> None:
    above_the_plate = {**tilted_values, GraspParameter.HEIGHT: 3.0}
    offered_before = list(belief_state.grasps.grasps_of(graspable=plate))
    outcome = asked_to_propose(belief_state, plate, above_the_plate)
    assert outcome == ToolOutcome.from_exception(
        error=ProposedGraspMissesTheThing(
            graspable_name=str(plate.name), parameter_values=above_the_plate
        )
    )
    assert belief_state.grasps.grasps_of(graspable=plate) == offered_before
