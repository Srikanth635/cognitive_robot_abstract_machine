"""
The goals and objectives of a pouring as a model would state them: the liquid is to end
up in the destination, enough of it and without a spill, spilling as little and taking as
little time as it can, in that order.
"""

from __future__ import annotations

from enum import StrEnum

from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConstraintSpecification,
    FailureCriterion,
    GoalSpecification,
    ParameterDefinition,
    PreconditionSpecification,
    SuccessCriterion,
)
from llm_reasoner.ontology.vocabulary.generated.planning.objectives_tradeoffs import (
    AggregationPolicy,
    ObjectiveSet,
    ObjectiveTerm,
    OptimizationDirection,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    ComparisonOperator,
    OutcomeSpecification,
    StateScope,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    RelationDefinition,
)

from .pouring_causal_model import comparison, quantity_name, relation
from .tested_slices import RoleName


# %% names
class GoalName(StrEnum):
    """
    The names the statement gives its fragments.
    """

    GOAL = "poured_into_destination"
    """
    The liquid is to end up in the destination.
    """

    PRECONDITION = "source_holds_liquid"
    """
    The liquid is in the source beforehand.
    """

    SUCCESS = "target_amount_delivered"
    """
    At least the amount asked for was delivered.
    """

    FAILURE = "too_much_spilled"
    """
    More was spilled than is tolerated.
    """

    OUTCOME = "liquid_moved"
    """
    The liquid went from the source into the destination.
    """

    SOURCE_HELD = "source_held"
    """
    The manipulator holds the source all the while.
    """

    WITHIN_MAXIMUM_TILT = "within_maximum_tilt"
    """
    The source is never tilted past its maximum.
    """

    OBJECTIVES = "pour_objectives"
    """
    What the pouring is to do well.
    """

    LEAST_SPILL = "least_spill"
    """
    Spill as little as can be.
    """

    LEAST_TIME = "least_time"
    """
    Take as little time as can be.
    """


# %% the statement
def labelled(condition: dict, name: GoalName) -> dict:
    """
    :return: A condition written in place, given a name of its own and a label.
    """
    return {
        FragmentKey.IDENTIFIER: name,
        FragmentKey.LABEL: name.replace("_", " "),
        **condition,
    }


def objective_term(
    name: GoalName, metric: ParameterDefinition, rank: int, **further
) -> dict:
    """
    :return: A term making the metric as small as it can be, at that rank.
    """
    return {
        FragmentKey.IDENTIFIER: name,
        FragmentKey.TYPE: ObjectiveTerm.__name__,
        FragmentKey.LABEL: name.replace("_", " "),
        "metric_parameter": quantity_name(metric),
        "direction": OptimizationDirection.MINIMIZE.name,
        "rank": rank,
        **further,
    }


def goal_statement() -> dict:
    """
    :return: A statement of a pouring's goals and objectives that holds together.
    """
    in_source = [RoleName.THEME, RoleName.SOURCE]
    in_destination = [RoleName.THEME, RoleName.DESTINATION]
    return {
        FragmentKey.FRAGMENTS: [
            labelled(
                relation(
                    RelationDefinition.CONTAINED_IN,
                    in_destination,
                    condition_type=GoalSpecification,
                    scope=StateScope.POST_STATE,
                ),
                GoalName.GOAL,
            ),
            labelled(
                relation(
                    RelationDefinition.CONTAINED_IN,
                    in_source,
                    condition_type=PreconditionSpecification,
                    scope=StateScope.PRE_STATE,
                ),
                GoalName.PRECONDITION,
            ),
            labelled(
                comparison(
                    ParameterDefinition.DELIVERED_AMOUNT,
                    ComparisonOperator.GREATER_OR_EQUAL,
                    ParameterDefinition.TARGET_AMOUNT,
                    condition_type=SuccessCriterion,
                ),
                GoalName.SUCCESS,
            ),
            labelled(
                comparison(
                    ParameterDefinition.SPILL_AMOUNT,
                    ComparisonOperator.GREATER_THAN,
                    ParameterDefinition.SPILL_TOLERANCE,
                    condition_type=FailureCriterion,
                ),
                GoalName.FAILURE,
            ),
            {
                FragmentKey.IDENTIFIER: GoalName.OUTCOME,
                FragmentKey.TYPE: OutcomeSpecification.__name__,
                FragmentKey.LABEL: "the liquid moved",
                "before_condition": relation(
                    RelationDefinition.CONTAINED_IN,
                    in_source,
                    scope=StateScope.PRE_STATE,
                ),
                "after_condition": relation(
                    RelationDefinition.CONTAINED_IN,
                    in_destination,
                    scope=StateScope.POST_STATE,
                ),
            },
            labelled(
                relation(
                    RelationDefinition.HOLDS,
                    [RoleName.MANIPULATOR, RoleName.SOURCE],
                    condition_type=ConstraintSpecification,
                ),
                GoalName.SOURCE_HELD,
            ),
            labelled(
                comparison(
                    ParameterDefinition.POURING_TILT_ANGLE,
                    ComparisonOperator.LESS_OR_EQUAL,
                    ParameterDefinition.MAXIMUM_TILT_ANGLE,
                    condition_type=ConstraintSpecification,
                ),
                GoalName.WITHIN_MAXIMUM_TILT,
            ),
            {
                FragmentKey.IDENTIFIER: GoalName.OBJECTIVES,
                FragmentKey.TYPE: ObjectiveSet.__name__,
                FragmentKey.LABEL: "spill little, then be quick",
                "aggregation_policy": AggregationPolicy.LEXICOGRAPHIC.name,
                "has_term": [GoalName.LEAST_SPILL, GoalName.LEAST_TIME],
                "hard_constraint": [GoalName.WITHIN_MAXIMUM_TILT],
            },
            objective_term(
                GoalName.LEAST_SPILL,
                ParameterDefinition.SPILL_AMOUNT,
                rank=1,
                trades_off_against=[GoalName.LEAST_TIME],
            ),
            objective_term(
                GoalName.LEAST_TIME, ParameterDefinition.POUR_DURATION, rank=2
            ),
        ]
    }
