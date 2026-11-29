"""
Tests of the goals and objectives of an action: the slice a model writes, the rules the
ontologies hold it to, the questions asked of it, and the tools a model reads it by.
"""

from __future__ import annotations

import copy
import os

import pytest

from llm_reasoner.clients.anthropic_client import AnthropicClient
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.exceptions import AnswerRepairsExhausted
from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.exceptions import ViewNotStated
from llm_reasoner.general_knowledge.description.goal_queries import GoalQueries
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.slice_writer import SliceWriter
from llm_reasoner.general_knowledge.description.stereotype import (
    ActionStereotype,
    ActionStereotypes,
)
from llm_reasoner.general_knowledge.description.store import DescriptionStore
from llm_reasoner.general_knowledge.description.views import (
    DescriptionFieldOfView,
    DescriptionViews,
    ViewName,
)
from llm_reasoner.general_knowledge.description.wording import DescriptionWording
from llm_reasoner.general_knowledge.goal_tools import (
    DescribeActionGoal,
    GoalResultKey,
    GoalToolCatalogue,
    GoalToolFile,
    ListActionObjectives,
)
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.general_knowledge.tools import GeneralKnowledgeInputKey
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    FailureCriterion,
    GoalSpecification,
    ParameterDefinition,
    PreconditionSpecification,
    SuccessCriterion,
)
from llm_reasoner.ontology.vocabulary.generated.planning.objectives_tradeoffs import (
    AggregationPolicy,
    OptimizationDirection,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    ComparisonOperator,
)
from llm_reasoner.ontology.vocabulary.terms import TermName

from ..scripted_client import ScriptedToolClient
from .action_names import ActionName
from .pouring_causal_model import comparison, quantity_name
from .pouring_goals import GoalName, goal_statement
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


@pytest.fixture(scope="module")
def pouring(profiles: ActionProfiles, suite: StereotypeSuite) -> ActionStereotype:
    """
    :return: A pouring with its goals and objectives written by a model stating them.
    """
    stereotype = stated_pouring(profiles)
    writer_stating(profiles, suite, [goal_statement()]).write(
        stereotype=stereotype, description_slice=DescriptionViews.goals_and_objectives
    )
    return stereotype


@pytest.fixture(scope="module")
def queries(pouring: ActionStereotype) -> GoalQueries:
    return GoalQueries(stereotype=pouring)


def entry_named(statement: dict, name: GoalName) -> dict:
    """
    :return: The entry of the statement for the fragment of that name.
    """
    (entry,) = [
        entry
        for entry in statement[FragmentKey.FRAGMENTS]
        if entry[FragmentKey.IDENTIFIER] == name
    ]
    return entry


def refusal_of(profiles, suite, statement) -> list[str]:
    """
    :return: Why the statement is refused, with no repair allowed.
    """
    with pytest.raises(AnswerRepairsExhausted) as refused:
        writer_stating(profiles, suite, [statement], max_repairs=0).write(
            stereotype=stated_pouring(profiles),
            description_slice=DescriptionViews.goals_and_objectives,
        )
    return refused.value.last_rejection.problems


# %% the slice and its rules
class TestGoalSlice:
    """
    What a model is asked for the goals and objectives, and what it is held to.
    """

    def test_the_view_fills_the_goal_the_criteria_and_the_objectives(self):
        view = DescriptionViews.goals_and_objectives

        assert view.name == ViewName.GOALS_AND_OBJECTIVES
        assert {
            part.description_field: part.required_classes for part in view.parts
        }.items() >= {
            DescriptionFieldOfView.GOAL: (GoalSpecification,),
            DescriptionFieldOfView.PRECONDITION: (PreconditionSpecification,),
            DescriptionFieldOfView.SUCCESS_CRITERION: (SuccessCriterion,),
            DescriptionFieldOfView.FAILURE_CRITERION: (FailureCriterion,),
        }.items()

    def test_a_view_that_holds_becomes_part_of_the_description(self, pouring):
        named = pouring.fragments_by_identifier()
        description = pouring.description

        assert description.has_goal is named[GoalName.GOAL]
        assert description.has_success_criterion is named[GoalName.SUCCESS]
        assert description.has_outcome == [named[GoalName.OUTCOME]]
        assert description.has_constraint == [
            named[GoalName.SOURCE_HELD],
            named[GoalName.WITHIN_MAXIMUM_TILT],
        ]
        assert description.has_objective_set == [named[GoalName.OBJECTIVES]]

    def test_a_term_traded_off_against_another_is_traded_off_both_ways(self, pouring):
        named = pouring.fragments_by_identifier()

        assert named[GoalName.LEAST_TIME].trades_off_against == [
            named[GoalName.LEAST_SPILL]
        ]

    def test_two_goals_are_refused_since_an_action_has_one(self, profiles, suite):
        statement = copy.deepcopy(goal_statement())
        second = copy.deepcopy(entry_named(statement, GoalName.GOAL))
        second[FragmentKey.IDENTIFIER] = "another_goal"
        statement[FragmentKey.FRAGMENTS].append(second)

        (problem,) = refusal_of(profiles, suite, statement)

        assert DescriptionFieldOfView.GOAL in problem
        assert "another_goal" in problem

    def test_two_terms_of_one_rank_in_an_order_of_precedence_are_refused(
        self, profiles, suite
    ):
        statement = copy.deepcopy(goal_statement())
        entry_named(statement, GoalName.LEAST_TIME)["rank"] = 1

        problems = refusal_of(profiles, suite, statement)

        assert any(
            "LexicographicRanksShape" in problem and GoalName.OBJECTIVES in problem
            for problem in problems
        )

    def test_one_metric_both_minimised_and_maximised_is_refused(self, profiles, suite):
        statement = copy.deepcopy(goal_statement())
        quick = entry_named(statement, GoalName.LEAST_TIME)
        quick["metric_parameter"] = quantity_name(ParameterDefinition.SPILL_AMOUNT)
        quick["direction"] = OptimizationDirection.MAXIMIZE.name

        problems = refusal_of(profiles, suite, statement)

        assert any("OneDirectionShape" in problem for problem in problems)

    def test_a_condition_comparing_quantities_of_unlike_kinds_is_refused(
        self, profiles, suite
    ):
        statement = copy.deepcopy(goal_statement())
        entry_named(statement, GoalName.FAILURE).update(
            comparison(
                ParameterDefinition.GRIP_FORCE,
                ComparisonOperator.LESS_THAN,
                ParameterDefinition.WRIST_TORQUE,
                condition_type=FailureCriterion,
            )
        )

        problems = refusal_of(profiles, suite, statement)

        assert any(
            "ComparedQuantitiesOfOneKindShape" in problem for problem in problems
        )


# %% the questions
class TestGoalQueries:
    """
    The competency questions of the goals and objectives.
    """

    def test_the_terms_come_in_their_order_of_precedence(self, queries, pouring):
        named = pouring.fragments_by_identifier()

        assert queries.terms_by_precedence() == [
            named[GoalName.LEAST_SPILL],
            named[GoalName.LEAST_TIME],
        ]

    def test_what_a_quantity_is_optimised_by_is_found_by_the_quantity(
        self, queries, pouring
    ):
        named = pouring.fragments_by_identifier()

        assert queries.terms_optimising(quantity=ParameterDefinition.POUR_DURATION) == [
            named[GoalName.LEAST_TIME]
        ]
        assert (
            queries.terms_optimising(quantity=ParameterDefinition.TARGET_AMOUNT) == []
        )

    def test_a_judgement_rests_on_the_quantities_its_criteria_compare(
        self, queries, pouring
    ):
        description = pouring.description

        judged = queries.judged_quantities(
            conditions=[
                description.has_success_criterion,
                description.has_failure_criterion,
            ]
        )

        assert [parameter.has_parameter_definition for parameter in judged] == [
            ParameterDefinition.DELIVERED_AMOUNT,
            ParameterDefinition.TARGET_AMOUNT,
            ParameterDefinition.SPILL_AMOUNT,
            ParameterDefinition.SPILL_TOLERANCE,
        ]

    def test_a_stereotype_without_objectives_has_no_objective_set_to_give(
        self, profiles
    ):
        with pytest.raises(ViewNotStated):
            GoalQueries(stereotype=stated_pouring(profiles)).terms_by_precedence()


# %% the tools
class TestGoalTools:
    """
    The tools a model reads the goals and objectives by.
    """

    @pytest.fixture
    def knowledge(self, tmp_path, profiles, suite) -> DescriptionKnowledge:
        """
        :return: Knowledge over a model stating the goals and objectives once.
        """
        return DescriptionKnowledge(
            writer=writer_stating(profiles, suite, [goal_statement()]),
            store=DescriptionStore(
                directory=tmp_path, vocabulary=profiles.queries.vocabulary
            ),
        )

    def asked(self, tool_class, knowledge) -> dict:
        """
        :return: What a tool of the class answers about a pouring.
        """
        outcome = tool_class(
            profiles=knowledge.writer.profiles, knowledge=knowledge
        ).run(arguments={GeneralKnowledgeInputKey.ACTION: ActionName.POURING})
        assert not outcome.is_error
        return outcome.content

    def test_there_is_one_tool_per_definition_file(self, knowledge):
        tools = GoalToolCatalogue(knowledge=knowledge).tools()

        assert [tool.definition_file for tool in tools] == list(GoalToolFile)
        assert [tool.definition.name for tool in tools] == [
            tool_file.stem for tool_file in GoalToolFile
        ]

    def test_the_goal_and_the_criteria_are_put_into_words(self, knowledge, pouring):
        wording = DescriptionWording(stereotype=pouring)
        description = pouring.description

        answered = self.asked(DescribeActionGoal, knowledge)

        assert answered[GoalResultKey.GOAL] == {
            GradedValueKey.VALUE: wording.condition(stated=description.has_goal),
            GradedValueKey.GRADE: EvidenceGrade.GENERATED.value,
            GoalResultKey.LABEL: description.has_goal.label,
        }
        assert answered[GoalResultKey.SUCCESS_CRITERION][GradedValueKey.VALUE] == (
            "DeliveredAmount >= TargetAmount"
        )
        assert [
            constraint[GradedValueKey.VALUE]
            for constraint in answered[GoalResultKey.CONSTRAINTS]
        ] == [
            wording.condition(stated=constraint)
            for constraint in description.has_constraint
        ]
        (outcome,) = answered[GoalResultKey.OUTCOMES]
        assert outcome[GoalResultKey.BEFORE].endswith("[PreState]")

    def test_the_judgement_names_its_quantities_with_where_their_values_come_from(
        self, knowledge
    ):
        judged = self.asked(DescribeActionGoal, knowledge)[GoalResultKey.JUDGED_BY]

        assert judged == [
            {
                GoalResultKey.QUANTITY: quantity_name(quantity),
                GoalResultKey.REQUIRED_ORIGIN: TermName(
                    iri=quantity.required_origin.value
                ).local_name,
            }
            for quantity in (
                ParameterDefinition.DELIVERED_AMOUNT,
                ParameterDefinition.TARGET_AMOUNT,
                ParameterDefinition.SPILL_AMOUNT,
                ParameterDefinition.SPILL_TOLERANCE,
            )
        ]

    def test_the_objectives_come_in_order_with_what_they_are_traded_off_against(
        self, knowledge
    ):
        answered = self.asked(ListActionObjectives, knowledge)

        assert (
            answered[GoalResultKey.AGGREGATION_POLICY]
            == TermName(iri=AggregationPolicy.LEXICOGRAPHIC.value).local_name
        )
        assert [
            (
                term[GradedValueKey.VALUE],
                term[GoalResultKey.DIRECTION],
                term[GoalResultKey.RANK],
                term[GoalResultKey.TRADES_OFF_AGAINST],
            )
            for term in answered[GoalResultKey.TERMS]
        ] == [
            (
                quantity_name(ParameterDefinition.SPILL_AMOUNT),
                TermName(iri=OptimizationDirection.MINIMIZE.value).local_name,
                1,
                [quantity_name(ParameterDefinition.POUR_DURATION)],
            ),
            (
                quantity_name(ParameterDefinition.POUR_DURATION),
                TermName(iri=OptimizationDirection.MINIMIZE.value).local_name,
                2,
                [quantity_name(ParameterDefinition.SPILL_AMOUNT)],
            ),
        ]
        assert answered[GoalResultKey.HARD_CONSTRAINTS] == [
            "PouringTiltAngle <= MaximumTiltAngle"
        ]

    @pytest.mark.skipif(
        not os.environ.get("ANTHROPIC_API_KEY"),
        reason="asks a live model, which needs a key",
    )
    def test_a_live_model_writes_the_goals_and_objectives_of_a_pouring(
        self, profiles, suite
    ):
        pouring = stated_pouring(profiles)
        writer = SliceWriter(
            profiles=profiles,
            client=AnthropicClient(model="claude-sonnet-5-5"),
            suite=suite,
            max_repairs=3,
        )

        writer.write(
            stereotype=pouring,
            description_slice=DescriptionViews.goals_and_objectives,
        )

        assert suite.assess(stereotype=pouring).faults == []
        assert pouring.description.has_goal is not None
        assert GoalQueries(stereotype=pouring).terms_by_precedence()
