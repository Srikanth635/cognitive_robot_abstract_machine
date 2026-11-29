"""
The tools reading the goals and objectives of an action: what it is for, when it counts
as done, and what it is to do well at the expense of what, as a language model stated it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any

from llm_reasoner.general_knowledge.description.goal_queries import GoalQueries
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.slices import DescriptionSlice
from llm_reasoner.general_knowledge.description.store import KeptDescription
from llm_reasoner.general_knowledge.description.views import DescriptionViews
from llm_reasoner.general_knowledge.description_tools import (
    DescriptionViewTool,
    ViewAnswers,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
    ParameterSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.planning.objectives_tradeoffs import (
    ObjectiveTerm,
)
from llm_reasoner.ontology.vocabulary.terms import TermName


# %% names
class GoalToolFile(PathEnumeration):
    """
    The files defining the tools reading goals and objectives, each named for its tool.
    """

    DESCRIBE_ACTION_GOAL = (
        Path(__file__).parent / "tool_definitions" / "describe_action_goal.json"
    )
    """
    The goal, the conditions around it and what success is judged by.
    """

    LIST_ACTION_OBJECTIVES = (
        Path(__file__).parent / "tool_definitions" / "list_action_objectives.json"
    )
    """
    What the action is to do well, and at the expense of what.
    """


class GoalResultKey(StrEnum):
    """
    The keys of what the tools reading goals and objectives answer.
    """

    GOAL = "goal"
    """
    What the action is meant to bring about.
    """

    PRECONDITION = "precondition"
    """
    What has to hold before the action starts.
    """

    SUCCESS_CRITERION = "success_criterion"
    """
    What the action's success is judged by.
    """

    FAILURE_CRITERION = "failure_criterion"
    """
    What the action's failure is recognised by.
    """

    OUTCOMES = "outcomes"
    """
    The changes the action brings about.
    """

    BEFORE = "before"
    """
    What holds before an outcome is brought about.
    """

    AFTER = "after"
    """
    What holds once an outcome is brought about.
    """

    CONSTRAINTS = "constraints"
    """
    What has to hold while the action is carried out.
    """

    JUDGED_BY = "judged_by"
    """
    The quantities the criteria of success and failure refer to.
    """

    QUANTITY = "quantity"
    """
    The name of a quantity.
    """

    REQUIRED_ORIGIN = "required_origin"
    """
    Where the value of a quantity has to come from.
    """

    LABEL = "label"
    """
    What a fragment stands for, in the words of who stated it.
    """

    AGGREGATION_POLICY = "aggregation_policy"
    """
    How the terms of the objective set are weighed against one another.
    """

    TERMS = "terms"
    """
    The preferences of the objective set.
    """

    DIRECTION = "direction"
    """
    Whether a term makes its quantity as small or as large as it can be.
    """

    RANK = "rank"
    """
    The precedence of a term among the others.
    """

    TRADES_OFF_AGAINST = "trades_off_against"
    """
    The quantities of the terms a term can only be improved at the expense of.
    """

    HARD_CONSTRAINTS = "hard_constraints"
    """
    The conditions that are never traded off.
    """


# %% what the tools answer with
@dataclass(kw_only=True)
class GoalAnswers(ViewAnswers):
    """
    The goals and objectives of one kept description, as the tools state their parts.
    """

    @property
    def queries(self) -> GoalQueries:
        """
        The queries over the description's goals and objectives.
        """
        return GoalQueries(stereotype=self.kept.stereotype)

    def labelled_condition(
        self, *, stated: ConditionSpecification | None
    ) -> dict[str, Any] | None:
        """
        :param stated: A condition, or ``None`` where a field holds none.
        :return: The condition in words with its grade and its label; ``None`` for no
            condition.
        """
        if stated is None:
            return None
        return {
            **self.graded(value=self.condition_words(stated=stated)),
            GoalResultKey.LABEL: stated.label,
        }

    def judged_quantity(self, *, parameter: ParameterSpecification) -> dict[str, Any]:
        """
        :param parameter: A parameter a criterion refers to.
        :return: The quantity by its name, with where its value has to come from;
            ``None`` for a parameter naming no quantity.
        """
        definition = parameter.has_parameter_definition
        return {
            GoalResultKey.QUANTITY: self.wording.quantity(parameter=parameter),
            GoalResultKey.REQUIRED_ORIGIN: (
                None
                if definition is None
                else TermName(iri=definition.required_origin.value).local_name
            ),
        }

    def term(self, *, stated: ObjectiveTerm) -> dict[str, Any]:
        """
        :param stated: A term of the objective set.
        :return: The term: the quantity it optimises with its grade, its direction,
            its rank, its label and the quantities it is traded off against.
        """
        return {
            **self.graded(
                value=self.wording.quantity(parameter=stated.metric_parameter)
            ),
            GoalResultKey.DIRECTION: TermName(iri=stated.direction.value).local_name,
            GoalResultKey.RANK: stated.rank,
            GoalResultKey.LABEL: stated.label,
            GoalResultKey.TRADES_OFF_AGAINST: [
                self.wording.quantity(parameter=other.metric_parameter)
                for other in stated.trades_off_against
            ],
        }


# %% the tools
@dataclass(kw_only=True)
class GoalViewTool(DescriptionViewTool):
    """
    A tool answering from the goals and objectives kept for an action.
    """

    @classproperty
    def views(cls) -> tuple[DescriptionSlice, ...]:
        return (DescriptionViews.goals_and_objectives,)


@dataclass(kw_only=True)
class DescribeActionGoal(GoalViewTool):
    """
    Answers what an action is for, what it requires and what it is judged by.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return GoalToolFile.DESCRIBE_ACTION_GOAL

    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        answers = GoalAnswers(kept=kept)
        description = kept.stereotype.description
        return {
            GoalResultKey.GOAL: answers.labelled_condition(stated=description.has_goal),
            GoalResultKey.PRECONDITION: answers.labelled_condition(
                stated=description.has_precondition
            ),
            GoalResultKey.SUCCESS_CRITERION: answers.labelled_condition(
                stated=description.has_success_criterion
            ),
            GoalResultKey.FAILURE_CRITERION: answers.labelled_condition(
                stated=description.has_failure_criterion
            ),
            GoalResultKey.OUTCOMES: [
                {
                    GoalResultKey.BEFORE: answers.condition_words(
                        stated=outcome.before_condition
                    ),
                    GoalResultKey.AFTER: answers.condition_words(
                        stated=outcome.after_condition
                    ),
                    GoalResultKey.LABEL: outcome.label,
                }
                for outcome in description.has_outcome
            ],
            GoalResultKey.CONSTRAINTS: [
                answers.labelled_condition(stated=constraint)
                for constraint in description.has_constraint
            ],
            GoalResultKey.JUDGED_BY: [
                answers.judged_quantity(parameter=parameter)
                for parameter in answers.queries.judged_quantities(
                    conditions=[
                        description.has_success_criterion,
                        description.has_failure_criterion,
                    ]
                )
            ],
        }


@dataclass(kw_only=True)
class ListActionObjectives(GoalViewTool):
    """
    Answers what an action is to do well, and at the expense of what.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return GoalToolFile.LIST_ACTION_OBJECTIVES

    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        answers = GoalAnswers(kept=kept)
        objectives = answers.queries.objective_set()
        return {
            GoalResultKey.AGGREGATION_POLICY: TermName(
                iri=objectives.aggregation_policy.value
            ).local_name,
            GoalResultKey.TERMS: [
                answers.term(stated=stated)
                for stated in answers.queries.terms_by_precedence()
            ],
            GoalResultKey.HARD_CONSTRAINTS: [
                answers.condition_words(stated=constraint)
                for constraint in objectives.hard_constraint
            ],
        }


# %% the catalogue
@dataclass(kw_only=True)
class GoalToolCatalogue:
    """
    The tools reading the goals and objectives of an action.
    """

    knowledge: DescriptionKnowledge
    """
    Gives the descriptions the tools answer from.
    """

    def tools(self) -> list[DescriptionViewTool]:
        """
        :return: One tool per lookup, in the order of the files defining them.
        """
        tool_classes: list[type[DescriptionViewTool]] = [
            DescribeActionGoal,
            ListActionObjectives,
        ]
        return [
            tool_class(
                profiles=self.knowledge.writer.profiles, knowledge=self.knowledge
            )
            for tool_class in tool_classes
        ]
