"""
Tests of the tools answering about one part of an action from every view at once: one
phase, one quantity, and what fills one role.
"""

from __future__ import annotations

import copy

import pytest

from llm_reasoner.general_knowledge.causal_tools import CausalResultKey
from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.phase_queries import PhaseQueries
from llm_reasoner.general_knowledge.description.store import (
    DescriptionStore,
    KeptDescription,
)
from llm_reasoner.general_knowledge.description.wording import DescriptionWording
from llm_reasoner.general_knowledge.description_tools import DescriptionResultKey
from llm_reasoner.general_knowledge.dynamical_model_tools import (
    DynamicalModelInputKey,
    DynamicalModelResultKey,
)
from llm_reasoner.general_knowledge.exceptions import (
    PhaseNotOfAction,
    QuantityNotOfAction,
    RoleNotOfAction,
)
from llm_reasoner.general_knowledge.failure_tools import FailureResultKey
from llm_reasoner.general_knowledge.force_dynamic_tools import ForceDynamicResultKey
from llm_reasoner.general_knowledge.image_schema_tools import ImageSchemaResultKey
from llm_reasoner.general_knowledge.joined_tools import (
    DescribePhaseAcrossViews,
    DescribeQuantityAcrossViews,
    DescribeRoleAcrossViews,
    JoinedInputKey,
    JoinedResultKey,
    JoinedToolCatalogue,
    JoinedToolFile,
)
from llm_reasoner.general_knowledge.phase_tools import (
    DescribePhase,
    PhaseInputKey,
    PhaseViewAnswers,
)
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.general_knowledge.tools import GeneralKnowledgeInputKey
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.force_dynamics import (
    ForceDynamicDescription,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseKind,
)
from llm_reasoner.ontology.vocabulary.terms import TermName
from llm_reasoner.tools import ToolErrorKey, ToolOutcome

from .action_names import ActionName
from .pouring_causal_model import CausalName, causal_statement, quantity_name
from .pouring_dynamical_model import ModelName, Symbol, dynamical_model_statement
from .pouring_failures import FailureName
from .pouring_force_dynamics import force_dynamics_statement, phase_name
from .pouring_frame import FrameName, SlotKey, frame_statement
from .pouring_goals import GoalName, goal_statement
from .pouring_image_schemas import image_schema_view_statement
from .pouring_phase_view import PouringPhaseView
from .pouring_views import failures_resuming, phases_with_causes
from .tested_slices import RoleName, filler_names, stated_pouring, writer_stating


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def suite(profiles: ActionProfiles) -> StereotypeSuite:
    return StereotypeSuite.from_vocabulary(vocabulary=profiles.queries.vocabulary)


@pytest.fixture(scope="module")
def phase_statement(profiles: ActionProfiles) -> dict:
    """
    :return: The phase view written by hand, as a model would state it.
    """
    reference = PouringPhaseView(stereotype=stated_pouring(profiles))
    return reference.statement(vocabulary=profiles.queries.vocabulary)


@pytest.fixture(scope="module")
def failures_statement(profiles: ActionProfiles, suite: StereotypeSuite) -> dict:
    """
    :return: The failures and recoveries as a model would state them for a pouring
        holding its phases and its causal view.
    """
    return failures_resuming(phases_with_causes(profiles, suite))


def knowledge_stating(
    tmp_path, profiles: ActionProfiles, suite: StereotypeSuite, statements: list[dict]
) -> DescriptionKnowledge:
    """
    :return: Knowledge over a model stating those statements, one per asking.
    """
    return DescriptionKnowledge(
        writer=writer_stating(profiles, suite, copy.deepcopy(statements)),
        store=DescriptionStore(
            directory=tmp_path, vocabulary=profiles.queries.vocabulary
        ),
    )


def outcome_of(
    tool_class: type, knowledge: DescriptionKnowledge, **inputs
) -> ToolOutcome:
    """
    :return: What comes of asking a tool of the class about a pouring.
    """
    return tool_class(profiles=knowledge.writer.profiles, knowledge=knowledge).run(
        arguments={GeneralKnowledgeInputKey.ACTION: ActionName.POURING, **inputs}
    )


def kept_by(knowledge: DescriptionKnowledge) -> KeptDescription:
    """
    :return: The description of a pouring as the knowledge keeps it.
    """
    return knowledge.current_description(
        action_class_name=ActionName.POURING, description_slices=[]
    )


def entries_placed_in(statement: dict, phase_kind: PhaseKind) -> list[dict]:
    """
    :return: The entries of the statement that name the phase of that kind among the
        phases they hold in.
    """
    return [
        entry
        for entry in statement[FragmentKey.FRAGMENTS]
        if phase_name(phase_kind) in entry.get("at_phase", [])
    ]


# %% the catalogue
class TestJoinedToolCatalogue:
    def test_there_is_one_tool_per_definition_file(self, tmp_path, profiles, suite):
        tools = JoinedToolCatalogue(
            knowledge=knowledge_stating(tmp_path, profiles, suite, [])
        ).tools()

        assert [tool.definition_file for tool in tools] == list(JoinedToolFile)
        assert [tool.definition.name for tool in tools] == [
            tool_file.stem for tool_file in JoinedToolFile
        ]


# %% one phase
class TestDescribePhaseAcrossViews:
    """
    What every view says of one phase.
    """

    @pytest.fixture
    def knowledge(
        self, tmp_path, profiles, suite, phase_statement, failures_statement
    ) -> DescriptionKnowledge:
        return knowledge_stating(
            tmp_path,
            profiles,
            suite,
            [
                phase_statement,
                force_dynamics_statement(),
                image_schema_view_statement(),
                causal_statement(),
                failures_statement,
            ],
        )

    def test_each_view_gives_what_it_places_in_the_phase(self, knowledge):
        steady_pour = phase_name(PhaseKind.STEADY_POUR)

        outcome = outcome_of(
            DescribePhaseAcrossViews, knowledge, **{PhaseInputKey.PHASE: steady_pour}
        )

        assert not outcome.is_error
        answered = outcome.content
        named = kept_by(knowledge).stereotype.fragments_by_identifier()
        assert [
            pattern[ForceDynamicResultKey.LABEL]
            for pattern in answered[JoinedResultKey.FORCE_DYNAMICS]
        ] == [
            entry[FragmentKey.LABEL]
            for entry in entries_placed_in(
                force_dynamics_statement(), PhaseKind.STEADY_POUR
            )
        ]
        assert sorted(
            schema[ImageSchemaResultKey.LABEL]
            for schema in answered[JoinedResultKey.IMAGE_SCHEMAS]
        ) == sorted(
            entry[FragmentKey.LABEL]
            for entry in entries_placed_in(
                image_schema_view_statement(), PhaseKind.STEADY_POUR
            )
        )
        assert {
            link[CausalResultKey.LABEL]
            for link in answered[JoinedResultKey.CAUSAL_LINKS]
        } == {
            named[CausalName.FLOW_FILLS_DESTINATION].label,
            named[CausalName.OVERTILT_SPILLS].label,
        }
        assert {
            failure[FailureResultKey.LABEL]
            for failure in answered[JoinedResultKey.FAILURES]
        } == {named[FailureName.SPILLED].label, named[FailureName.DROPPED].label}
        assert answered[JoinedResultKey.RECOVERIES] == []
        assert answered[JoinedResultKey.DISAGREEMENTS] == []

    def test_the_phase_view_part_is_what_the_phase_tool_answers(self, knowledge):
        tilting = phase_name(PhaseKind.TILT_TO_FLOW_ONSET)
        asked = {PhaseInputKey.PHASE: tilting}

        joined = outcome_of(DescribePhaseAcrossViews, knowledge, **asked).content
        alone = outcome_of(DescribePhase, knowledge, **asked).content

        assert joined[JoinedResultKey.PHASE_VIEW] == {
            key: value
            for key, value in alone.items()
            if key != DescriptionResultKey.STATED_BY
        }

    def test_a_recovery_is_given_for_the_phase_its_transition_leaves(self, knowledge):
        tilting = phase_name(PhaseKind.TILT_TO_FLOW_ONSET)

        answered = outcome_of(
            DescribePhaseAcrossViews, knowledge, **{PhaseInputKey.PHASE: tilting}
        ).content

        named = kept_by(knowledge).stereotype.fragments_by_identifier()
        assert [
            recovery[GradedValueKey.VALUE]
            for recovery in answered[JoinedResultKey.RECOVERIES]
        ] == [named[FailureName.TILT_FURTHER].label]

    def test_a_phase_the_action_does_not_have_is_an_error_to_correct(self, knowledge):
        outcome = outcome_of(
            DescribePhaseAcrossViews, knowledge, **{PhaseInputKey.PHASE: "NoSuchPhase"}
        )

        assert outcome.is_error
        assert outcome.content[ToolErrorKey.ERROR] == PhaseNotOfAction.__name__


# %% one quantity
class TestDescribeQuantityAcrossViews:
    """
    What every view says of one quantity.
    """

    @pytest.fixture
    def knowledge(
        self, tmp_path, profiles, suite, phase_statement, failures_statement
    ) -> DescriptionKnowledge:
        return knowledge_stating(
            tmp_path,
            profiles,
            suite,
            [
                phase_statement,
                causal_statement(),
                goal_statement(),
                failures_statement,
                dynamical_model_statement(),
                frame_statement(),
            ],
        )

    def asked(self, knowledge: DescriptionKnowledge, quantity: ParameterDefinition):
        """
        :return: What the tool answers about the quantity of a pouring.
        """
        outcome = outcome_of(
            DescribeQuantityAcrossViews,
            knowledge,
            **{DynamicalModelInputKey.QUANTITY: quantity_name(quantity)},
        )
        assert not outcome.is_error
        return outcome.content

    def test_a_quantity_comes_with_its_slot_and_every_condition_comparing_it(
        self, knowledge
    ):
        answered = self.asked(knowledge, ParameterDefinition.TARGET_AMOUNT)

        kept = kept_by(knowledge)
        named = kept.stereotype.fragments_by_identifier()
        wording = DescriptionWording(stereotype=kept.stereotype)
        assert (
            answered[JoinedResultKey.REQUIRED_ORIGIN]
            == TermName(
                iri=ParameterDefinition.TARGET_AMOUNT.required_origin.value
            ).local_name
        )
        assert [
            slot[GradedValueKey.VALUE] for slot in answered[JoinedResultKey.FRAME_SLOTS]
        ] == [SlotKey.AMOUNT]
        assert set(answered[JoinedResultKey.CONDITIONS]) == {
            wording.condition(stated=named[GoalName.SUCCESS]),
            wording.condition(stated=named[FrameName.ROOM]),
        }

    def test_a_quantity_comes_with_its_variable_and_what_depends_on_it(self, knowledge):
        answered = self.asked(knowledge, ParameterDefinition.POURING_TILT_ANGLE)

        named = kept_by(knowledge).stereotype.fragments_by_identifier()
        assert answered[JoinedResultKey.PYTHON_FIELD] == (
            ParameterDefinition.POURING_TILT_ANGLE.field_links[
                0
            ].field.python_field_name
        )
        assert [
            standing[GradedValueKey.VALUE]
            for standing in answered[JoinedResultKey.MODEL_VARIABLES]
        ] == [Symbol.TILT]
        assert {
            link[CausalResultKey.LABEL]
            for link in answered[JoinedResultKey.CAUSAL_LINKS]
        } == {
            named[CausalName.TILT_STARTS_FLOW].label,
            named[CausalName.OVERTILT_SPILLS].label,
        }
        assert answered[JoinedResultKey.FRAME_SLOTS] == []

    def test_a_quantity_comes_with_its_property_and_its_objective(self, knowledge):
        capacity = self.asked(knowledge, ParameterDefinition.SOURCE_CAPACITY)
        spill = self.asked(knowledge, ParameterDefinition.SPILL_AMOUNT)

        named = kept_by(knowledge).stereotype.fragments_by_identifier()
        assert [
            given[DynamicalModelResultKey.LABEL]
            for given in capacity[JoinedResultKey.PHYSICAL_PROPERTIES]
        ] == [named[ModelName.SOURCE_CAPACITY].label]
        assert [
            term[GradedValueKey.VALUE] for term in spill[JoinedResultKey.OBJECTIVES]
        ] == [quantity_name(ParameterDefinition.SPILL_AMOUNT)]

    def test_a_quantity_the_action_does_not_declare_is_an_error_to_correct(
        self, knowledge
    ):
        outcome = outcome_of(
            DescribeQuantityAcrossViews,
            knowledge,
            **{DynamicalModelInputKey.QUANTITY: "NoSuchQuantity"},
        )

        assert outcome.is_error
        assert outcome.content[ToolErrorKey.ERROR] == QuantityNotOfAction.__name__


# %% one role
class TestDescribeRoleAcrossViews:
    """
    What every view says of what fills one role.
    """

    @pytest.fixture
    def knowledge(
        self, tmp_path, profiles, suite, phase_statement
    ) -> DescriptionKnowledge:
        return knowledge_stating(
            tmp_path,
            profiles,
            suite,
            [
                phase_statement,
                force_dynamics_statement(),
                image_schema_view_statement(),
                dynamical_model_statement(),
                frame_statement(),
            ],
        )

    def test_a_role_comes_with_what_every_view_says_of_its_filler(self, knowledge):
        outcome = outcome_of(
            DescribeRoleAcrossViews, knowledge, **{JoinedInputKey.ROLE: RoleName.SOURCE}
        )

        assert not outcome.is_error
        answered = outcome.content
        kept = kept_by(knowledge)
        named = kept.stereotype.fragments_by_identifier()
        source = filler_names()[RoleName.SOURCE]
        assert [
            slot[GradedValueKey.VALUE] for slot in answered[JoinedResultKey.FRAME_SLOTS]
        ] == [SlotKey.SOURCE]
        assert sorted(
            pattern[ForceDynamicResultKey.LABEL]
            for pattern in answered[JoinedResultKey.FORCE_DYNAMICS]
        ) == sorted(
            entry[FragmentKey.LABEL]
            for entry in force_dynamics_statement()[FragmentKey.FRAGMENTS]
            if entry[FragmentKey.TYPE] == ForceDynamicDescription.__name__
            and source in (entry["agonist"]["entity"], entry["antagonist"]["entity"])
        )
        assert sorted(
            schema[ImageSchemaResultKey.LABEL]
            for schema in answered[JoinedResultKey.IMAGE_SCHEMAS]
        ) == sorted(
            entry[FragmentKey.LABEL]
            for entry in image_schema_view_statement()[FragmentKey.FRAGMENTS]
            if source in entry.values()
        )
        assert [
            given[DynamicalModelResultKey.LABEL]
            for given in answered[JoinedResultKey.PHYSICAL_PROPERTIES]
        ] == [named[ModelName.SOURCE_CAPACITY].label]
        phases = PhaseViewAnswers(kept=kept)
        assert sorted(
            event[GradedValueKey.VALUE] for event in answered[JoinedResultKey.EVENTS]
        ) == sorted(
            phases.event(boundary=boundary)[GradedValueKey.VALUE]
            for boundary in PhaseQueries(
                stereotype=kept.stereotype
            ).boundaries_concerning(concerned=named[source])
        )
        assert answered[JoinedResultKey.CONDITIONS]

    def test_a_role_the_action_does_not_have_is_an_error_to_correct(self, knowledge):
        outcome = outcome_of(
            DescribeRoleAcrossViews, knowledge, **{JoinedInputKey.ROLE: "NoSuchRole"}
        )

        assert outcome.is_error
        assert outcome.content[ToolErrorKey.ERROR] == RoleNotOfAction.__name__
