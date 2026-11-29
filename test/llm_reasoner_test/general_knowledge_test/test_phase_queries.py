"""
Tests of the competency questions of the phase view: how an action is controlled through
its phases, asked of a phase view of a pouring written by hand.
"""

from __future__ import annotations

import pytest

from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.exceptions import ViewNotStated
from llm_reasoner.general_knowledge.description.phase_queries import PhaseQueries
from llm_reasoner.general_knowledge.description.stereotype import ActionStereotypes
from llm_reasoner.general_knowledge.description.store import (
    DescriptionRecord,
    DescriptionStore,
    KeptDescription,
)
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_execution import (
    DetectedEventKind,
)
from llm_reasoner.ontology.vocabulary.generated.observation.sensorimotor_events import (
    ControlPointSpecification,
    EventBoundarySpecification,
    SensoryModality,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    FailureTransition,
    PhaseStructure,
    RecoveryTransition,
)

from .action_names import ActionName
from .pouring_phase_view import PouringPhaseView


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def view(profiles: ActionProfiles) -> PouringPhaseView:
    return PouringPhaseView(
        stereotype=ActionStereotypes(profiles=profiles).stated_stereotype(
            action_class_name=ActionName.POURING
        )
    )


@pytest.fixture(scope="module")
def queries(view: PouringPhaseView) -> PhaseQueries:
    return PhaseQueries(stereotype=view.stereotype)


# %% the view asked about
class TestReferenceView:
    """
    The phase view the questions are asked of.
    """

    def test_the_view_passes_the_ontologies_rules_and_closes_its_open_parts(
        self, profiles, view
    ):
        suite = StereotypeSuite.from_vocabulary(vocabulary=profiles.queries.vocabulary)

        assessment = suite.assess(stereotype=view.stereotype)

        assert assessment.faults == []
        assert not {
            PhaseStructure,
            EventBoundarySpecification,
            ControlPointSpecification,
        } & {part.required_class for part in assessment.open_parts}


# %% which phases, in which order
class TestPhases:
    def test_the_phases_come_in_the_order_their_sub_goals_lead_through(
        self, queries, view
    ):
        assert queries.phases_in_order() == view.phases_in_order

    def test_the_action_ends_where_no_transition_leads_on(self, queries, view):
        assert queries.final_phases() == [view.withdrawing, view.given_up]

    def test_a_stereotype_without_a_phase_view_has_no_order_to_give(self, profiles):
        stated = ActionStereotypes(profiles=profiles).stated_stereotype(
            action_class_name=ActionName.POURING
        )

        with pytest.raises(ViewNotStated):
            PhaseQueries(stereotype=stated).phases_in_order()


# %% which event ends a phase
class TestSubgoals:
    def test_the_sub_goal_of_a_phase_is_the_event_it_ends_at(self, queries, view):
        subgoal = queries.subgoal_boundary(phase=view.tilting)

        assert subgoal is view.flow_starts
        assert (subgoal.event_kind, subgoal.happens_to, subgoal.involves) == (
            DetectedEventKind.FLOW_STARTED,
            view.source,
            [view.destination],
        )

    def test_the_last_phase_has_no_sub_goal_leading_on(self, queries, view):
        assert queries.subgoal_boundary(phase=view.withdrawing) is None

    def test_a_phase_begins_at_the_event_the_phase_before_it_ends_at(
        self, queries, view
    ):
        assert queries.boundaries_entering(phase=view.pouring) == [view.flow_starts]
        assert queries.boundaries_entering(phase=view.approaching) == []

    def test_the_boundaries_of_a_kind_of_event_are_found_by_the_kind(
        self, queries, view
    ):
        assert queries.boundaries_of_kind(
            event_kind=DetectedEventKind.TILT_STARTED
        ) == [view.tilt_starts]
        assert (
            queries.boundaries_of_kind(event_kind=DetectedEventKind.CONTACT_STARTED)
            == []
        )

    def test_the_events_concerning_a_thing_are_those_happening_to_or_involving_it(
        self, queries, view
    ):
        assert queries.boundaries_concerning(concerned=view.destination) == [
            view.flow_starts
        ]
        assert {
            id(boundary)
            for boundary in queries.boundaries_concerning(concerned=view.source)
        } == {id(boundary) for boundary in view.boundaries}
        assert queries.boundaries_concerning(concerned=view.manipulator) == []


# %% what is sensed at an event
class TestSensing:
    def test_what_is_expected_to_be_sensed_at_an_event_comes_with_its_modality(
        self, queries, view
    ):
        expected = queries.expectations(boundary=view.flow_starts)

        assert expected == [view.seeing_the_stream, view.feeling_the_load_drop]
        assert [expectation.modality for expectation in expected] == [
            [SensoryModality.VISUAL],
            [SensoryModality.FORCE_TORQUE],
        ]

    def test_the_events_sensed_in_a_modality_are_found_by_the_modality(
        self, queries, view
    ):
        assert queries.boundaries_sensed_by(modality=SensoryModality.VISUAL) == [
            view.flow_starts,
            view.flow_ends,
        ]
        assert queries.boundaries_sensed_by(modality=SensoryModality.FORCE_TORQUE) == [
            view.flow_starts
        ]
        assert queries.boundaries_sensed_by(modality=SensoryModality.AUDITORY) == []

    def test_an_event_no_control_point_sits_at_is_unmonitored(self, queries, view):
        assert queries.unmonitored_boundaries() == [view.tilt_starts, view.tilt_ends]
        assert queries.control_points(boundary=view.flow_ends) == [
            view.watching_flow_end
        ]


# %% what an expectation is predicted from
class TestPrediction:
    def test_what_is_sensed_at_an_event_is_predicted_from_named_quantities(
        self, queries, view
    ):
        predicted_from = queries.prediction_quantities(boundary=view.flow_starts)

        assert [quantity.has_parameter_definition for quantity in predicted_from] == [
            ParameterDefinition.FLOW_ONSET_TILT_ANGLE,
            ParameterDefinition.MATERIAL_VISCOSITY,
            ParameterDefinition.SOURCE_INITIAL_FILL,
            ParameterDefinition.MATERIAL_DENSITY,
        ]
        assert queries.prediction_quantities(boundary=view.flow_ends) == []

    def test_the_events_a_quantity_helps_to_predict_are_found_by_the_quantity(
        self, queries, view
    ):
        assert queries.boundaries_predicted_from(
            quantity=ParameterDefinition.MATERIAL_VISCOSITY
        ) == [view.flow_starts]
        assert (
            queries.boundaries_predicted_from(
                quantity=ParameterDefinition.TARGET_AMOUNT
            )
            == []
        )


# %% what a mismatch leads to
class TestMismatch:
    def test_a_mismatch_at_an_event_leads_to_a_recovery_or_a_failure(
        self, queries, view
    ):
        assert queries.mismatch_transitions(boundary=view.flow_starts) == [
            view.tilting_further
        ]
        assert queries.mismatch_transitions(boundary=view.flow_ends) == [view.giving_up]
        assert queries.mismatch_transitions(boundary=view.tilt_starts) == []

    def test_the_ways_out_of_a_phase_are_found_by_their_kind(self, queries, view):
        assert queries.transitions_leaving(
            phase=view.tilting, transition_type=RecoveryTransition
        ) == [view.tilting_further]
        assert queries.transitions_leaving(
            phase=view.pouring, transition_type=FailureTransition
        ) == [view.giving_up]
        assert queries.transitions_leaving(phase=view.pouring) == [
            view.flow_ends,
            view.giving_up,
        ]


# %% a view kept and read back
class TestKeptView:
    def test_a_view_read_back_from_the_store_answers_as_it_did(
        self, tmp_path, profiles, view, queries
    ):
        store = DescriptionStore(
            directory=tmp_path, vocabulary=profiles.queries.vocabulary
        )
        record = DescriptionRecord(
            action_class_name=view.stereotype.action_class_name,
            ontology_iri=view.stereotype.ontology_iri,
            ontology_version=view.stereotype.profile_version,
        )
        store.put(
            description=KeptDescription(record=record, stereotype=view.stereotype)
        )

        read = PhaseQueries(stereotype=store.get(record_id=record.record_id).stereotype)

        assert [phase.has_phase_kind for phase in read.phases_in_order()] == [
            phase.has_phase_kind for phase in queries.phases_in_order()
        ]
        subgoal = read.subgoal_boundary(phase=read.phases_in_order()[1])
        assert subgoal.event_kind is DetectedEventKind.FLOW_STARTED
        assert sorted(
            quantity.has_parameter_definition
            for quantity in read.prediction_quantities(boundary=subgoal)
        ) == sorted(
            quantity.has_parameter_definition
            for quantity in queries.prediction_quantities(boundary=view.flow_starts)
        )
