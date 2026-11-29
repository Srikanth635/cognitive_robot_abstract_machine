"""
What pouring weissbier changes of the goals and objectives of a pouring, as a model
would state it: success is judged by what spills, the glass is held too, and spilling
little is all the pouring is to do well.
"""

from __future__ import annotations

from enum import StrEnum

from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConstraintSpecification,
    NarrowingSpecification,
    ParameterDefinition,
    SuccessCriterion,
)
from llm_reasoner.ontology.vocabulary.generated.planning.objectives_tradeoffs import (
    AggregationPolicy,
    ObjectiveSet,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    ComparisonOperator,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    RelationDefinition,
)

from .pouring_causal_model import comparison, relation
from .pouring_goals import GoalName, labelled, objective_term
from .tested_slices import RoleName


# %% names
class NarrowGoalName(StrEnum):
    """
    The names the statement gives what pouring weissbier changes of the goals.
    """

    SUCCESS = "foam_kept_in"
    """
    No more than is tolerated spilled: the criterion of success stated anew.
    """

    DESTINATION_HELD = "destination_held"
    """
    The glass is held while it is poured into: a further constraint.
    """

    OBJECTIVES = "weissbier_objectives"
    """
    The objective set stated anew.
    """

    LEAST_FOAM_SPILL = "least_foam_spill"
    """
    The one term of the objective set stated anew.
    """

    SUCCESS_REPLACED = "success_by_spill"
    """
    Sets aside the criterion of success in general.
    """

    OBJECTIVES_REPLACED = "only_spill_matters"
    """
    Sets aside the objective set in general.
    """

    NO_TILT_LIMIT = "no_tilt_limit"
    """
    Sets aside the constraint on the tilt.
    """


# %% the statement
def narrowing(name: NarrowGoalName, set_aside: str, instead: list[str]) -> dict:
    """
    :return: A narrowing setting that part aside, with those holding instead.
    """
    return {
        FragmentKey.IDENTIFIER: name,
        FragmentKey.TYPE: NarrowingSpecification.__name__,
        FragmentKey.LABEL: name.replace("_", " "),
        "sets_aside": [set_aside],
        "holds_instead": instead,
    }


def narrow_goal_statement() -> dict:
    """
    :return: A statement of what pouring weissbier changes of the goals and objectives
        of a pouring that holds together, for a description holding that view.
    """
    return {
        FragmentKey.FRAGMENTS: [
            labelled(
                comparison(
                    ParameterDefinition.SPILL_AMOUNT,
                    ComparisonOperator.LESS_OR_EQUAL,
                    ParameterDefinition.SPILL_TOLERANCE,
                    condition_type=SuccessCriterion,
                ),
                NarrowGoalName.SUCCESS,
            ),
            labelled(
                relation(
                    RelationDefinition.HOLDS,
                    [RoleName.MANIPULATOR, RoleName.DESTINATION],
                    condition_type=ConstraintSpecification,
                ),
                NarrowGoalName.DESTINATION_HELD,
            ),
            {
                FragmentKey.IDENTIFIER: NarrowGoalName.OBJECTIVES,
                FragmentKey.TYPE: ObjectiveSet.__name__,
                FragmentKey.LABEL: "spill no foam",
                "aggregation_policy": AggregationPolicy.LEXICOGRAPHIC.name,
                "has_term": [NarrowGoalName.LEAST_FOAM_SPILL],
            },
            objective_term(
                NarrowGoalName.LEAST_FOAM_SPILL,
                ParameterDefinition.SPILL_AMOUNT,
                rank=1,
            ),
            narrowing(
                NarrowGoalName.SUCCESS_REPLACED,
                GoalName.SUCCESS,
                [NarrowGoalName.SUCCESS],
            ),
            narrowing(
                NarrowGoalName.OBJECTIVES_REPLACED,
                GoalName.OBJECTIVES,
                [NarrowGoalName.OBJECTIVES],
            ),
            narrowing(NarrowGoalName.NO_TILT_LIMIT, GoalName.WITHIN_MAXIMUM_TILT, []),
        ]
    }
