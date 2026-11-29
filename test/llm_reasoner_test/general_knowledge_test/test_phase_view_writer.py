"""
Tests of a model writing the phase view of an action: the slice it is asked for, giving
fields to the phases the description holds already, and the rules the view has to pass.
"""

from __future__ import annotations

import copy
import os

import pytest

from llm_reasoner.clients.anthropic_client import AnthropicClient
from llm_reasoner.exceptions import AnswerRepairsExhausted
from llm_reasoner.general_knowledge.description.answer_format import (
    FragmentKey,
    MemberKey,
    TypeKey,
)
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.fragment_decoder import (
    FragmentsRefused,
)
from llm_reasoner.general_knowledge.description.phase_queries import PhaseQueries
from llm_reasoner.general_knowledge.description.slice_writer import SliceWriter
from llm_reasoner.general_knowledge.description.stereotype import (
    ActionStereotype,
    ActionStereotypes,
)
from llm_reasoner.general_knowledge.description.views import (
    DescriptionFieldOfView,
    DescriptionViews,
    FieldOutsideView,
    ViewName,
)
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
    PhaseSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.observation.sensorimotor_events import (
    ControlPointSpecification,
    EventBoundarySpecification,
    SensoryExpectation,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    ArgumentDefinition,
    RelationDefinition,
    RelationPattern,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseStructure,
)

from ..scripted_client import ScriptedToolClient
from .action_names import ActionName
from .pouring_phase_view import PouringPhaseView
from .tested_slices import statement_turn


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def suite(profiles: ActionProfiles) -> StereotypeSuite:
    return StereotypeSuite.from_vocabulary(vocabulary=profiles.queries.vocabulary)


def stated_pouring(profiles: ActionProfiles) -> ActionStereotype:
    """
    :return: A new stereotype of a pouring holding what the ontologies state.
    """
    return ActionStereotypes(profiles=profiles).stated_stereotype(
        action_class_name=ActionName.POURING
    )


@pytest.fixture(scope="module")
def reference(profiles: ActionProfiles) -> PouringPhaseView:
    return PouringPhaseView(stereotype=stated_pouring(profiles))


@pytest.fixture
def statement(profiles: ActionProfiles, reference: PouringPhaseView) -> dict:
    """
    :return: The phase view written by hand, as a model would state it.
    """
    return copy.deepcopy(reference.statement(vocabulary=profiles.queries.vocabulary))


@pytest.fixture
def pouring(profiles: ActionProfiles) -> ActionStereotype:
    return stated_pouring(profiles)


def writer_stating(
    profiles: ActionProfiles, suite: StereotypeSuite, statements: list[dict], **options
) -> SliceWriter:
    """
    :return: A writer whose model states those statements, one per asking.
    """
    return SliceWriter(
        profiles=profiles,
        client=ScriptedToolClient(
            turns=[statement_turn(stated) for stated in statements]
        ),
        suite=suite,
        **options,
    )


def entry_named(statement: dict, identifier: str) -> dict:
    """
    :return: The entry of the statement for the fragment of that name.
    """
    (entry,) = [
        entry
        for entry in statement[FragmentKey.FRAGMENTS]
        if entry[FragmentKey.IDENTIFIER] == identifier
    ]
    return entry


# %% the slice
class TestPhaseViewSlice:
    """
    What a model is asked for the phase view.
    """

    def test_the_view_fills_the_structure_the_boundaries_and_the_control_points(self):
        phases = DescriptionViews.phases

        assert phases.name == ViewName.PHASES
        assert {
            part.description_field: part.required_classes for part in phases.parts
        } == {
            DescriptionFieldOfView.PHASE_STRUCTURE: (PhaseStructure,),
            DescriptionFieldOfView.EVENT_BOUNDARY: (EventBoundarySpecification,),
            DescriptionFieldOfView.CONTROL_POINT: (ControlPointSpecification,),
        }

    def test_the_given_phases_may_be_given_their_conditions_and_outcome(
        self, profiles, suite, pouring
    ):
        answer_format = writer_stating(profiles, suite, []).answer_format(
            stereotype=pouring, description_slice=DescriptionViews.phases
        )

        (extendable,) = answer_format.described_extensions()

        assert extendable[TypeKey.NAME] == PhaseSpecification.__name__
        assert [stated["name"] for stated in extendable[TypeKey.FIELDS]] == [
            DescriptionFieldOfView.ENTRY_CONDITION,
            DescriptionFieldOfView.EXIT_CONDITION,
            DescriptionFieldOfView.EXPECTED_OUTCOME,
            DescriptionFieldOfView.INVARIANT_CONDITION,
        ]
        assert PhaseSpecification in answer_format.referable_given_classes()

    def test_a_field_outside_the_view_is_shown_only_where_a_class_requires_it(
        self, profiles, suite, pouring
    ):
        answer_format = writer_stating(profiles, suite, []).answer_format(
            stereotype=pouring, description_slice=DescriptionViews.phases
        )

        showing = [
            stated.written_name
            for stated in answer_format.types.values()
            if stated.field_named(name=FieldOutsideView.CAPABILITY) is not None
        ]

        assert showing == [SensoryExpectation.__name__]

    def test_a_relation_is_told_with_its_meaning_and_its_arguments(
        self, profiles, suite, pouring
    ):
        answer_format = writer_stating(profiles, suite, []).answer_format(
            stereotype=pouring, description_slice=DescriptionViews.phases
        )
        relation = RelationDefinition.FLOWING_INTO

        members = answer_format.described_members()

        (described,) = [
            member
            for member in members[RelationDefinition.__name__]
            if member[MemberKey.NAME] == relation.name
        ]
        assert "entering" in described[MemberKey.MEANING]
        assert described["has_argument_definition"] == [
            argument.name for argument in relation.has_argument_definition
        ]
        assert {
            MemberKey.NAME: ArgumentDefinition.FLOWING_INTO_ARGUMENT2.name,
            MemberKey.MEANING: "destination",
        } in members[ArgumentDefinition.__name__]


# %% writing the view
class TestPhaseViewWritten:
    """
    A phase view stated by a model becoming part of the stereotype.
    """

    def test_a_view_that_holds_answers_the_questions_as_the_one_written_by_hand(
        self, profiles, suite, pouring, statement, reference
    ):
        written = writer_stating(profiles, suite, [statement]).write(
            stereotype=pouring, description_slice=DescriptionViews.phases
        )

        asked, expected = (
            PhaseQueries(stereotype=pouring),
            PhaseQueries(stereotype=reference.stereotype),
        )

        assert written.repairs == 0
        assert suite.assess(stereotype=pouring).faults == []
        assert [phase.has_phase_kind for phase in asked.phases_in_order()] == [
            phase.has_phase_kind for phase in expected.phases_in_order()
        ]
        assert [
            asked.subgoal_boundary(phase=phase).event_kind
            for phase in asked.phases_in_order()[:-1]
        ] == [boundary.event_kind for boundary in reference.boundaries]
        assert len(asked.unmonitored_boundaries()) == len(
            expected.unmonitored_boundaries()
        )

    def test_the_given_phase_is_given_the_fields_the_statement_states_of_it(
        self, profiles, suite, pouring, statement, reference
    ):
        writer_stating(profiles, suite, [statement]).write(
            stereotype=pouring, description_slice=DescriptionViews.phases
        )
        named = pouring.fragments_by_identifier()

        steady_pour = named[reference.stereotype.identifier(fragment=reference.pouring)]

        assert type(steady_pour.exit_condition) is ConditionSpecification
        assert steady_pour.exit_condition is named["enough_delivered"]
        assert steady_pour.expected_outcome == [named["material_moved"]]
        assert steady_pour.label == reference.pouring.label

    def test_a_fragment_written_in_place_is_named_after_where_it_stands(
        self, profiles, suite, pouring, statement
    ):
        guard = entry_named(statement, "tilt_ends_guard")
        statement[FragmentKey.FRAGMENTS].remove(guard)
        del guard[FragmentKey.IDENTIFIER]
        entry_named(statement, "tilt_ends")["guard_condition"] = guard

        writer_stating(profiles, suite, [statement]).write(
            stereotype=pouring, description_slice=DescriptionViews.phases
        )
        named = pouring.fragments_by_identifier()

        assert named["tilt_ends"].guard_condition is named["tilt_ends_guard_condition"]

    def test_a_fragment_written_in_place_without_its_type_is_refused(
        self, profiles, suite, pouring, statement
    ):
        entry_named(statement, "tilt_ends")["guard_condition"] = {"label": "upright"}

        with pytest.raises(AnswerRepairsExhausted) as refused:
            writer_stating(profiles, suite, [statement], max_repairs=0).write(
                stereotype=pouring, description_slice=DescriptionViews.phases
            )

        assert isinstance(refused.value.last_rejection, FragmentsRefused)
        assert "tilt_ends" in refused.value.last_rejection.problems[0]


# %% what is refused
class TestPhaseViewRefused:
    """
    Statements of a phase view the stereotype does not keep.
    """

    def refused(self, profiles, suite, pouring, statement) -> FragmentsRefused:
        """
        :return: Why the statement is refused, with no repair allowed.
        """
        with pytest.raises(AnswerRepairsExhausted) as refused:
            writer_stating(profiles, suite, [statement], max_repairs=0).write(
                stereotype=pouring, description_slice=DescriptionViews.phases
            )
        return refused.value.last_rejection

    def test_a_refused_statement_leaves_the_given_phases_as_they_were(
        self, profiles, suite, pouring, statement, reference
    ):
        entry_named(statement, "flow_starts").pop("event_kind")
        steady_pour = pouring.fragments_by_identifier()[
            reference.stereotype.identifier(fragment=reference.pouring)
        ]

        rejection = self.refused(profiles, suite, pouring, statement)

        assert any("flow_starts" in problem for problem in rejection.problems)
        assert (steady_pour.exit_condition, steady_pour.expected_outcome) == (None, [])
        assert pouring.description.has_phase_structure == []

    def test_a_field_a_given_phase_states_already_may_not_be_stated_anew(
        self, profiles, suite, pouring, statement, reference
    ):
        name = reference.stereotype.identifier(fragment=reference.pouring)
        pouring.fragments_by_identifier()[
            name
        ].exit_condition = ConditionSpecification()

        (problem,) = self.refused(profiles, suite, pouring, statement).problems

        assert name in problem
        assert DescriptionFieldOfView.EXIT_CONDITION in problem

    def test_a_given_phase_may_be_given_only_the_fields_the_view_extends(
        self, profiles, suite, pouring, statement, reference
    ):
        name = reference.stereotype.identifier(fragment=reference.pouring)
        entry_named(statement, name)["has_phase_kind"] = "WITHDRAW"

        (problem,) = self.refused(profiles, suite, pouring, statement).problems

        assert name in problem
        assert "has_phase_kind" in problem

    def test_a_relation_bound_to_the_arguments_of_another_is_refused(
        self, profiles, suite, pouring, statement
    ):
        entry_named(statement, "tilt_ends_guard_argument_1")["binds_argument"] = (
            ArgumentDefinition.EMPTY_ARGUMENT1.name
        )

        problems = self.refused(profiles, suite, pouring, statement).problems

        assert any(
            RelationPattern.__name__ in problem and "tilt_ends_guard_pattern" in problem
            for problem in problems
        )

    def test_a_mismatch_leading_to_the_ordinary_progression_is_refused(
        self, profiles, suite, pouring, statement
    ):
        entry_named(statement, "watching_flow_start")["mismatch_transition"] = (
            "flow_starts"
        )

        problems = self.refused(profiles, suite, pouring, statement).problems

        assert any("watching_flow_start" in problem for problem in problems)


# %% a live model
class TestLivePhaseView:
    @pytest.mark.skipif(
        not os.environ.get("ANTHROPIC_API_KEY"),
        reason="asks a live model, which needs a key",
    )
    def test_a_live_model_writes_the_phase_view_of_a_pouring(
        self, profiles, suite, pouring
    ):
        writer = SliceWriter(
            profiles=profiles,
            client=AnthropicClient(model="claude-sonnet-5-5"),
            suite=suite,
            max_repairs=3,
        )

        writer.write(stereotype=pouring, description_slice=DescriptionViews.phases)

        queries = PhaseQueries(stereotype=pouring)
        assert suite.assess(stereotype=pouring).faults == []
        assert len(queries.phases_in_order()) > 1
        assert all(
            queries.subgoal_boundary(phase=phase).event_kind is not None
            for phase in queries.phases_in_order()[:-1]
        )
