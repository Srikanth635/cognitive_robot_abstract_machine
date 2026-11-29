"""
The failures of a pouring and what is done about them, as a model would state them: the
liquid is spilled, the flow does not start, or the source is dropped; a spill may come
from tilting too far or from overfilling; no flow is answered by tilting further.
"""

from __future__ import annotations

from enum import StrEnum

from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ApplicabilitySpecification,
    CapabilityRequirement,
    FailureCriterion,
    ParameterDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.integrations.diagnostic_causal_bridge import (
    DiagnosticCausalAssociation,
)
from llm_reasoner.ontology.vocabulary.generated.planning.failure_diagnosis import (
    DiagnosticHypothesis,
    FailureKind,
    FailureProfile,
    FailureSpecification,
    RecoveryOption,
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

from .pouring_causal_model import CausalName, comparison, quantity_name, relation
from .pouring_force_dynamics import phase_name
from .tested_slices import RoleName


# %% names
class FailureName(StrEnum):
    """
    The names the statement gives its profile, failures, hypotheses and recoveries.
    """

    PROFILE = "pour_failures"
    """
    The profile holding every other fragment.
    """

    SPILLED = "liquid_spilled"
    """
    More liquid ended up outside the destination than is tolerated.
    """

    NO_FLOW = "flow_not_started"
    """
    The source was tilted past where the liquid should flow, and none flows.
    """

    DROPPED = "source_dropped"
    """
    The manipulator lost its hold on the source.
    """

    OVERTILTED = "tilted_too_far"
    """
    The spill came from tilting the source past its maximum.
    """

    OVERFILLED = "destination_overfilled"
    """
    The spill came from delivering more than the destination holds.
    """

    OVERTILT_EXPLAINED = "overtilt_explained"
    """
    Tilting too far spills through the causal link from that cause.
    """

    TILT_FURTHER = "tilt_further"
    """
    Tilting the source further until the liquid flows.
    """

    TILT_BACK = "tilt_back"
    """
    Tilting the source back within its maximum.
    """


# %% the parts of the statement
def failure(
    name: FailureName,
    failure_kind: FailureKind,
    recognised_by: dict,
    phases: list[PhaseKind],
) -> dict:
    """
    :return: A way of failing of that kind, recognised by the condition, which may
        occur during the phases of those kinds.
    """
    return {
        FragmentKey.IDENTIFIER: name,
        FragmentKey.TYPE: FailureSpecification.__name__,
        FragmentKey.LABEL: name.replace("_", " "),
        "failure_kind": failure_kind.name,
        "detected_by": [recognised_by],
        "may_occur_during": [phase_name(phase_kind) for phase_kind in phases],
    }


def hypothesis(name: FailureName, cause: dict | str, **further) -> dict:
    """
    :param cause: The cause, written in place or named where the description holds
        it already.
    :return: A proposed cause of the spill.
    """
    return {
        FragmentKey.IDENTIFIER: name,
        FragmentKey.TYPE: DiagnosticHypothesis.__name__,
        FragmentKey.LABEL: name.replace("_", " "),
        "explains_failure": [FailureName.SPILLED],
        "candidate_cause": cause,
        **further,
    }


def recovery(
    name: FailureName,
    addressed: FailureName,
    tried_when: dict,
    brings_back: dict,
    **further,
) -> dict:
    """
    :return: A response to the failure, tried on one condition and meant to bring
        another back, needing an ability named after it.
    """
    return {
        FragmentKey.IDENTIFIER: name,
        FragmentKey.TYPE: RecoveryOption.__name__,
        FragmentKey.LABEL: name.replace("_", " "),
        "addresses_failure": [addressed],
        "guarded_by": tried_when,
        "restores_condition": brings_back,
        "requires_capability": [
            {
                FragmentKey.TYPE: CapabilityRequirement.__name__,
                FragmentKey.LABEL: f"able to {name.replace('_', ' ')}",
            }
        ],
        **further,
    }


# %% the statement
def explanation(link_cause: str) -> dict:
    """
    :param link_cause: The name of the condition that is the cause of the causal link
        by which tilting too far spills.
    :return: An association saying that this link explains the spill from tilting too
        far.
    """
    return {
        FragmentKey.IDENTIFIER: FailureName.OVERTILT_EXPLAINED,
        FragmentKey.TYPE: DiagnosticCausalAssociation.__name__,
        FragmentKey.LABEL: "the stream overshoots once the tilt is too far",
        "hypothesis": FailureName.OVERTILTED,
        "causal_link": CausalName.OVERTILT_SPILLS,
        "cause_condition": link_cause,
        "has_applicability": {
            FragmentKey.TYPE: ApplicabilitySpecification.__name__,
            FragmentKey.LABEL: "while the liquid flows",
        },
    }


def failure_statement(recovery_transition: str, link_cause: str | None = None) -> dict:
    """
    :param recovery_transition: The name of the recovery transition, out of the phase
        the source is tilted in, the description holds already.
    :param link_cause: The name of the cause of the causal link by which tilting too
        far spills, where the description holds that link: the hypothesis of tilting
        too far then refers to it and is associated with the link.
    :return: A statement of a pouring's failures and recoveries that holds together.
    """
    explained = [] if link_cause is None else [explanation(link_cause)]
    return {
        FragmentKey.FRAGMENTS: [
            {
                FragmentKey.IDENTIFIER: FailureName.PROFILE,
                FragmentKey.TYPE: FailureProfile.__name__,
                FragmentKey.LABEL: "how a pouring goes wrong",
                "has_failure": [
                    FailureName.SPILLED,
                    FailureName.NO_FLOW,
                    FailureName.DROPPED,
                ],
                "has_hypothesis": [FailureName.OVERTILTED, FailureName.OVERFILLED],
                "has_recovery_option": [
                    FailureName.TILT_FURTHER,
                    FailureName.TILT_BACK,
                ],
                "has_causal_association": [
                    stated[FragmentKey.IDENTIFIER] for stated in explained
                ],
            },
            *explained,
            failure(
                FailureName.SPILLED,
                FailureKind.SPILLAGE,
                comparison(
                    ParameterDefinition.SPILL_AMOUNT,
                    ComparisonOperator.GREATER_THAN,
                    ParameterDefinition.SPILL_TOLERANCE,
                    condition_type=FailureCriterion,
                ),
                [PhaseKind.STEADY_POUR],
            ),
            failure(
                FailureName.NO_FLOW,
                FailureKind.GOAL_NOT_REACHED,
                comparison(
                    ParameterDefinition.POURING_TILT_ANGLE,
                    ComparisonOperator.GREATER_THAN,
                    ParameterDefinition.FLOW_ONSET_TILT_ANGLE,
                    condition_type=FailureCriterion,
                ),
                [PhaseKind.TILT_TO_FLOW_ONSET],
            ),
            failure(
                FailureName.DROPPED,
                FailureKind.LOSS_OF_CONTROL,
                relation(
                    RelationDefinition.HOLD_LOST,
                    [RoleName.MANIPULATOR, RoleName.SOURCE],
                    condition_type=FailureCriterion,
                ),
                [PhaseKind.TILT_TO_FLOW_ONSET, PhaseKind.STEADY_POUR],
            ),
            hypothesis(
                FailureName.OVERTILTED,
                link_cause
                or comparison(
                    ParameterDefinition.POURING_TILT_ANGLE,
                    ComparisonOperator.GREATER_THAN,
                    ParameterDefinition.MAXIMUM_TILT_ANGLE,
                ),
                alternative_to=[FailureName.OVERFILLED],
            ),
            hypothesis(
                FailureName.OVERFILLED,
                comparison(
                    ParameterDefinition.DELIVERED_AMOUNT,
                    ComparisonOperator.GREATER_THAN,
                    ParameterDefinition.DESTINATION_CAPACITY,
                ),
            ),
            recovery(
                FailureName.TILT_FURTHER,
                FailureName.NO_FLOW,
                comparison(
                    ParameterDefinition.POURING_TILT_ANGLE,
                    ComparisonOperator.LESS_THAN,
                    ParameterDefinition.MAXIMUM_TILT_ANGLE,
                ),
                relation(
                    RelationDefinition.FLOWING_OUT_OF, [RoleName.THEME, RoleName.SOURCE]
                ),
                retry_budget=quantity_name(ParameterDefinition.RETRY_BUDGET),
                resumes_through=recovery_transition,
            ),
            recovery(
                FailureName.TILT_BACK,
                FailureName.SPILLED,
                comparison(
                    ParameterDefinition.POURING_TILT_ANGLE,
                    ComparisonOperator.GREATER_THAN,
                    ParameterDefinition.MAXIMUM_TILT_ANGLE,
                ),
                comparison(
                    ParameterDefinition.POURING_TILT_ANGLE,
                    ComparisonOperator.LESS_OR_EQUAL,
                    ParameterDefinition.MAXIMUM_TILT_ANGLE,
                ),
            ),
        ]
    }
