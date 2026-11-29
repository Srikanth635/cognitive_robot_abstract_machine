"""
What pouring weissbier changes of the causal view of a pouring, as a model would state
it: the liquid flowing into the glass foams over the rim, and this, not tilting too
far, is what spills.
"""

from __future__ import annotations

from enum import StrEnum

from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.ontology.vocabulary.generated.causality.causal_mechanisms import (
    CausalLink,
    CausalModel,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    NarrowingSpecification,
    ParameterDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    ComparisonOperator,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    RelationDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseKind,
)

from .pouring_causal_model import (
    CausalName,
    comparison,
    mechanism,
    relation,
)
from .pouring_force_dynamics import phase_name
from .tested_slices import RoleName


# %% names
class NarrowCausalName(StrEnum):
    """
    The names the statement gives what pouring weissbier changes of the causal view.
    """

    MODEL = "weissbier_causes"
    """
    The causal model holding what pouring weissbier adds.
    """

    FOAMING = "foam_spills"
    """
    The liquid flowing into the glass foams over its rim.
    """

    NOT_OVERTILT = "foam_not_overtilt"
    """
    Tilting too far is set aside as what spills; foaming holds instead.
    """


# %% the statement
def narrow_causal_statement() -> dict:
    """
    :return: A statement of what pouring weissbier changes of the causal view of a
        pouring that holds together, for a description holding that view.
    """
    return {
        FragmentKey.FRAGMENTS: [
            {
                FragmentKey.IDENTIFIER: NarrowCausalName.MODEL,
                FragmentKey.TYPE: CausalModel.__name__,
                FragmentKey.LABEL: "how pouring weissbier foams",
                "has_link": [NarrowCausalName.FOAMING],
            },
            {
                FragmentKey.IDENTIFIER: NarrowCausalName.FOAMING,
                FragmentKey.TYPE: CausalLink.__name__,
                FragmentKey.LABEL: "foam rises over the rim",
                "antecedent": relation(
                    RelationDefinition.FLOWING_INTO,
                    [RoleName.THEME, RoleName.DESTINATION],
                ),
                "consequent": comparison(
                    ParameterDefinition.SPILL_AMOUNT,
                    ComparisonOperator.GREATER_THAN,
                    ParameterDefinition.SPILL_TOLERANCE,
                ),
                "mechanism": mechanism("the falling stream releases gas as foam"),
                "applies_during": [phase_name(PhaseKind.STEADY_POUR)],
            },
            {
                FragmentKey.IDENTIFIER: NarrowCausalName.NOT_OVERTILT,
                FragmentKey.TYPE: NarrowingSpecification.__name__,
                FragmentKey.LABEL: "foam, not tilting too far, is what spills",
                "sets_aside": [CausalName.OVERTILT_SPILLS],
                "holds_instead": [NarrowCausalName.FOAMING],
            },
        ]
    }
