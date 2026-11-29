"""
A causal view of a pouring as a model would state it: tilting past the flow-onset angle
starts the flow, the flow fills the destination, tilting too far spills, and keeping the
tilt within its maximum guards against the spill.
"""

from __future__ import annotations

from enum import StrEnum

from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.ontology.vocabulary.generated.causality.causal_mechanisms import (
    CausalLink,
    CausalModel,
    EnablingCondition,
    InterventionSpecification,
    MechanismSpecification,
    SuppressionSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ApplicabilitySpecification,
    ConditionSpecification,
    ParameterDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    AtomicCondition,
    Comparison,
    ComparisonOperator,
    OutcomeSpecification,
    ParameterReference,
    StateScope,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    ArgumentBinding,
    RelationDefinition,
    RelationPattern,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseKind,
)
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary
from llm_reasoner.ontology.vocabulary.terms import TermName

from .pouring_force_dynamics import phase_name
from .tested_slices import RoleName, filler_names


# %% names
class CausalName(StrEnum):
    """
    The names the statement gives its causal model, links and suppression.
    """

    MODEL = "pour_causes"
    """
    The causal model holding the links.
    """

    TILT_STARTS_FLOW = "tilt_starts_flow"
    """
    Tilting past the flow-onset angle makes the liquid flow out.
    """

    FLOW_FILLS_DESTINATION = "flow_fills_destination"
    """
    The liquid flowing into the destination comes to be inside it.
    """

    OVERTILT_SPILLS = "overtilt_spills"
    """
    Tilting past the maximum angle spills more than is tolerated.
    """

    WITHIN_TILT = "within_tilt"
    """
    Keeping the tilt within its maximum keeps the spill from coming about.
    """


# %% conditions written in place
def quantity_name(quantity: ParameterDefinition) -> str:
    """
    :return: The name a stereotype gives the parameter naming the quantity.
    """
    return TermName(iri=quantity.value).local_name


def comparison(
    left: ParameterDefinition,
    operator: ComparisonOperator,
    right: ParameterDefinition,
    condition_type: type = ConditionSpecification,
) -> dict:
    """
    :return: A condition written in place, comparing two quantities of the action.
    """
    operands = [
        {
            FragmentKey.TYPE: ParameterReference.__name__,
            "parameter": quantity_name(quantity),
            "in_scope": [StateScope.CURRENT_STATE.name],
        }
        for quantity in (left, right)
    ]
    return {
        FragmentKey.TYPE: condition_type.__name__,
        "has_expression": [
            {
                FragmentKey.TYPE: Comparison.__name__,
                "left_operand": operands[0],
                "operator": operator.name,
                "right_operand": operands[1],
            }
        ],
    }


def relation(
    held: RelationDefinition,
    roles: list[RoleName],
    condition_type: type = ConditionSpecification,
    scope: StateScope = StateScope.CURRENT_STATE,
) -> dict:
    """
    :return: A condition written in place, saying that the relation holds of what
        fills the roles, in the order of the relation's arguments.
    """
    return {
        FragmentKey.TYPE: condition_type.__name__,
        "has_expression": [
            {
                FragmentKey.TYPE: AtomicCondition.__name__,
                "in_scope": [scope.name],
                "has_pattern": {
                    FragmentKey.TYPE: RelationPattern.__name__,
                    "uses_relation": held.name,
                    "has_argument_binding": [
                        {
                            FragmentKey.TYPE: ArgumentBinding.__name__,
                            "binds_argument": argument.name,
                            "binds_entity": filler_names()[role],
                        }
                        for argument, role in zip(held.has_argument_definition, roles)
                    ],
                },
            }
        ],
    }


def mechanism(label: str) -> dict:
    """
    :return: A mechanism written in place, with an assumption and an applicability
        given in words. Its type is written with its module, since another ontology
        has a class of the same name.
    """
    return {
        FragmentKey.TYPE: Vocabulary.from_shipped_ontologies().written_name(
            python_type=MechanismSpecification
        ),
        FragmentKey.LABEL: label,
        "assumption": [
            {
                FragmentKey.TYPE: ConditionSpecification.__name__,
                FragmentKey.LABEL: "the liquid flows freely",
            }
        ],
        "has_applicability": [
            {
                FragmentKey.TYPE: ApplicabilitySpecification.__name__,
                FragmentKey.LABEL: "for a liquid in an open container",
            }
        ],
    }


# %% the statement
def causal_statement() -> dict:
    """
    :return: A statement of a pouring's causal model that holds together.
    """
    return {
        FragmentKey.FRAGMENTS: [
            {
                FragmentKey.IDENTIFIER: CausalName.MODEL,
                FragmentKey.TYPE: CausalModel.__name__,
                FragmentKey.LABEL: "how tilting the source fills the destination",
                "has_link": [
                    CausalName.TILT_STARTS_FLOW,
                    CausalName.FLOW_FILLS_DESTINATION,
                    CausalName.OVERTILT_SPILLS,
                ],
                "has_suppression": [CausalName.WITHIN_TILT],
            },
            {
                FragmentKey.IDENTIFIER: CausalName.TILT_STARTS_FLOW,
                FragmentKey.TYPE: CausalLink.__name__,
                FragmentKey.LABEL: "tilting past the onset angle starts the flow",
                "antecedent": comparison(
                    ParameterDefinition.POURING_TILT_ANGLE,
                    ComparisonOperator.GREATER_OR_EQUAL,
                    ParameterDefinition.FLOW_ONSET_TILT_ANGLE,
                ),
                "consequent": relation(
                    RelationDefinition.FLOWING_OUT_OF,
                    [RoleName.THEME, RoleName.SOURCE],
                ),
                "mechanism": mechanism("gravity pulls the liquid over the lowered rim"),
                "enabling_condition": [
                    relation(
                        RelationDefinition.CONTAINED_IN,
                        [RoleName.THEME, RoleName.SOURCE],
                        condition_type=EnablingCondition,
                    )
                ],
                "applies_during": [phase_name(PhaseKind.TILT_TO_FLOW_ONSET)],
                "precedes_link": [CausalName.FLOW_FILLS_DESTINATION],
            },
            {
                FragmentKey.IDENTIFIER: CausalName.FLOW_FILLS_DESTINATION,
                FragmentKey.TYPE: CausalLink.__name__,
                FragmentKey.LABEL: "the flow fills the destination",
                "antecedent": relation(
                    RelationDefinition.FLOWING_INTO,
                    [RoleName.THEME, RoleName.DESTINATION],
                ),
                "consequent": relation(
                    RelationDefinition.CONTAINED_IN,
                    [RoleName.THEME, RoleName.DESTINATION],
                    scope=StateScope.POST_STATE,
                ),
                "mechanism": mechanism("the destination's walls hold what falls in"),
                "applies_during": [phase_name(PhaseKind.STEADY_POUR)],
            },
            {
                FragmentKey.IDENTIFIER: CausalName.OVERTILT_SPILLS,
                FragmentKey.TYPE: CausalLink.__name__,
                FragmentKey.LABEL: "tilting too far spills",
                "antecedent": comparison(
                    ParameterDefinition.POURING_TILT_ANGLE,
                    ComparisonOperator.GREATER_THAN,
                    ParameterDefinition.MAXIMUM_TILT_ANGLE,
                ),
                "consequent": comparison(
                    ParameterDefinition.SPILL_AMOUNT,
                    ComparisonOperator.GREATER_THAN,
                    ParameterDefinition.SPILL_TOLERANCE,
                ),
                "mechanism": mechanism("the stream overshoots the destination"),
                "applies_during": [phase_name(PhaseKind.STEADY_POUR)],
            },
            {
                FragmentKey.IDENTIFIER: CausalName.WITHIN_TILT,
                FragmentKey.TYPE: SuppressionSpecification.__name__,
                FragmentKey.LABEL: "keeping the tilt within its maximum",
                "suppressed_link": CausalName.OVERTILT_SPILLS,
                "intervention": {
                    FragmentKey.TYPE: InterventionSpecification.__name__,
                    FragmentKey.LABEL: "keep the tilt below its maximum",
                    "intended_outcome": {
                        FragmentKey.TYPE: OutcomeSpecification.__name__,
                        "before_condition": comparison(
                            ParameterDefinition.POURING_TILT_ANGLE,
                            ComparisonOperator.LESS_OR_EQUAL,
                            ParameterDefinition.MAXIMUM_TILT_ANGLE,
                        ),
                        "after_condition": comparison(
                            ParameterDefinition.SPILL_AMOUNT,
                            ComparisonOperator.LESS_OR_EQUAL,
                            ParameterDefinition.SPILL_TOLERANCE,
                        ),
                    },
                },
            },
        ]
    }
