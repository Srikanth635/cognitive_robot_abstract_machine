"""
A force-dynamic view of a pouring as a model would state it: the source holds the liquid
back until it is tilted far enough, then lets it go, and the manipulator holds the
source up throughout.
"""

from __future__ import annotations

from enum import StrEnum

from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ApplicabilitySpecification,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.force_dynamics import (
    ForceDynamicDescription,
    ForceParticipant,
    Resultant,
    StrengthRelation,
    Tendency,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseKind,
)
from llm_reasoner.ontology.vocabulary.terms import TermName

from .tested_slices import RoleName, filler_names


# %% names
class PatternName(StrEnum):
    """
    The names the statement gives its force-dynamic patterns.
    """

    LIQUID_HELD_BACK = "liquid_held_back"
    """
    The source keeps the liquid from flowing.
    """

    LIQUID_LET_GO = "liquid_let_go"
    """
    The liquid flows out of the tilted source.
    """

    SOURCE_HELD_UP = "source_held_up"
    """
    The manipulator keeps the source from falling.
    """


def phase_name(phase_kind: PhaseKind) -> str:
    """
    :return: The name a stereotype gives the phase of that kind.
    """
    return TermName(iri=phase_kind.value).local_name


# %% the statement
def participant(role: RoleName, tendency: Tendency) -> dict:
    """
    :return: A participant written in place: what fills the role, with its tendency.
    """
    return {
        FragmentKey.TYPE: ForceParticipant.__name__,
        "entity": filler_names()[role],
        "tendency": tendency.name,
    }


def pattern(
    name: PatternName,
    agonist: dict,
    antagonist: dict,
    prevailing: StrengthRelation,
    result: Resultant,
    phases: list[PhaseKind],
) -> dict:
    """
    :return: A pattern as a model states one, its participants and its applicability
        written in place.
    """
    return {
        FragmentKey.IDENTIFIER: name,
        FragmentKey.TYPE: ForceDynamicDescription.__name__,
        FragmentKey.LABEL: name.replace("_", " "),
        "agonist": agonist,
        "antagonist": antagonist,
        "relative_strength": prevailing.name,
        "described_result": result.name,
        "at_phase": [phase_name(phase) for phase in phases],
        "has_applicability": {
            FragmentKey.TYPE: ApplicabilitySpecification.__name__,
            FragmentKey.LABEL: f"when {name.replace('_', ' ')}",
        },
    }


def force_dynamics_statement() -> dict:
    """
    :return: A statement of a pouring's force dynamics that holds together.
    """
    liquid = participant(RoleName.THEME, Tendency.TOWARD_MOTION)
    source = participant(RoleName.SOURCE, Tendency.TOWARD_REST)
    return {
        FragmentKey.FRAGMENTS: [
            pattern(
                PatternName.LIQUID_HELD_BACK,
                agonist=liquid,
                antagonist=source,
                prevailing=StrengthRelation.ANTAGONIST_STRONGER,
                result=Resultant.REST,
                phases=[
                    PhaseKind.APPROACH,
                    PhaseKind.TILT_TO_FLOW_ONSET,
                    PhaseKind.RETURN_UPRIGHT,
                    PhaseKind.WITHDRAW,
                ],
            ),
            pattern(
                PatternName.LIQUID_LET_GO,
                agonist=dict(liquid),
                antagonist=dict(source),
                prevailing=StrengthRelation.AGONIST_STRONGER,
                result=Resultant.MOTION,
                phases=[PhaseKind.STEADY_POUR],
            ),
            pattern(
                PatternName.SOURCE_HELD_UP,
                agonist=participant(RoleName.SOURCE, Tendency.TOWARD_MOTION),
                antagonist=participant(RoleName.MANIPULATOR, Tendency.TOWARD_REST),
                prevailing=StrengthRelation.ANTAGONIST_STRONGER,
                result=Resultant.REST,
                phases=list(PhaseKind),
            ),
        ]
    }
