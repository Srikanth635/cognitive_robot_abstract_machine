"""


Generated from ``failure-diagnosis.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
from llm_reasoner.ontology.vocabulary.generated.planning import capabilities_strategies
from llm_reasoner.ontology.vocabulary.properties import ObjectPropertyDescriptor
from llm_reasoner.ontology.vocabulary.terms import (
    ClassTerm,
    ComplementOf,
    ConceptReference,
    DescriptionEntity,
    EnumeratedClass,
    ExecutedActionClass,
    ExecutedActionField,
    ExternalIndividual,
    FieldExclusion,
    FieldLink,
    FieldLinkKind,
    IntersectionOf,
    NamedClass,
    OpenValuePartition,
    PropertyRestriction,
    PropertyTerm,
    Quantifier,
    UnionOf,
)

# %% value partitions


class FailureKind(OpenValuePartition):
    """
    Reusable category of failure.
    """

    COLLISION = "http://aicor.knowledge/ontologies/failure-diagnosis.owl#Collision"
    """
    Collision
    """

    GOAL_NOT_REACHED = (
        "http://aicor.knowledge/ontologies/failure-diagnosis.owl#GoalNotReached"
    )
    """
    What was carried out ended short of its goal: it stopped approaching it, ran out of time or did not finish.
    """

    LOSS_OF_CONTROL = (
        "http://aicor.knowledge/ontologies/failure-diagnosis.owl#LossOfControl"
    )
    """
    Loss Of Control
    """

    NO_CANDIDATE_LEFT = (
        "http://aicor.knowledge/ontologies/failure-diagnosis.owl#NoCandidateLeft"
    )
    """
    None of the actions that could have been carried out was left to try, or none was admissible.
    """

    SPILLAGE = "http://aicor.knowledge/ontologies/failure-diagnosis.owl#Spillage"
    """
    Spillage
    """

    UNMET_PRECONDITION = (
        "http://aicor.knowledge/ontologies/failure-diagnosis.owl#UnmetPrecondition"
    )
    """
    Unmet Precondition
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            FailureKind.COLLISION: "http://aicor.knowledge/ontologies/failure-diagnosis.owl",
            FailureKind.GOAL_NOT_REACHED: "http://aicor.knowledge/ontologies/failure-diagnosis.owl",
            FailureKind.LOSS_OF_CONTROL: "http://aicor.knowledge/ontologies/failure-diagnosis.owl",
            FailureKind.NO_CANDIDATE_LEFT: "http://aicor.knowledge/ontologies/failure-diagnosis.owl",
            FailureKind.SPILLAGE: "http://aicor.knowledge/ontologies/failure-diagnosis.owl",
            FailureKind.UNMET_PRECONDITION: "http://aicor.knowledge/ontologies/failure-diagnosis.owl",
        }[self]


# %% classes


@dataclass(eq=False, kw_only=True)
class DiagnosticHypothesis(action_description_core.ActionComponent):
    """
    Candidate cause explaining a failure; evidence does not automatically establish root cause.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#DiagnosticHypothesis",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#candidateCause",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#explainsFailure",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#FailureSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    alternative_to: list[DiagnosticHypothesis] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#alternativeTo",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#DiagnosticHypothesis",
        ).as_dict(),
    )
    """
    Alternative explanation; not logical negation.
    """

    candidate_cause: action_description_core.ConditionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#candidateCause",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    Proposed cause condition.
    """

    explains_failure: list[FailureSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#explainsFailure",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#FailureSpecification",
        ).as_dict(),
    )
    """
    Failure explained by this candidate hypothesis.
    """

    refuting_evidence: list[action_description_core.EvidenceRecord] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#refutingEvidence",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EvidenceRecord",
        ).as_dict(),
    )
    """
    Evidence offered against the hypothesis.
    """

    supporting_evidence: list[action_description_core.EvidenceRecord] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#supportingEvidence",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EvidenceRecord",
        ).as_dict(),
    )
    """
    Evidence offered in support; not automatically accepted.
    """


@dataclass(eq=False, kw_only=True)
class FailureProfile(action_description_core.ActionComponent):
    """
    Potential failure descriptions, diagnostic hypotheses and recovery options.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#FailureProfile",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#hasFailure",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#FailureSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    has_failure: list[FailureSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#hasFailure",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#FailureSpecification",
        ).as_dict(),
    )
    """
    Failure modes in this profile.
    """

    has_hypothesis: list[DiagnosticHypothesis] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#hasHypothesis",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#DiagnosticHypothesis",
        ).as_dict(),
    )
    """
    Candidate explanations.
    """

    has_recovery_option: list[RecoveryOption] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#hasRecoveryOption",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#RecoveryOption",
        ).as_dict(),
    )
    """
    Potential recovery options.
    """


@dataclass(eq=False, kw_only=True)
class FailureSpecification(action_description_core.ActionComponent):
    """
    Description of a failure mode; not an observed failure event.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#FailureSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#detectedBy",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#FailureCriterion"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#failureKind",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#FailureKind"
                    ),
                ),
            ),
            definition=None,
        )

    detected_by: list[action_description_core.FailureCriterion] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#detectedBy",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#FailureCriterion",
        ).as_dict(),
    )
    """
    Criterion describing failure detection.
    """

    failure_kind: FailureKind | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#failureKind",
            functional=True,
        ).as_dict(),
    )
    """
    Failure category.
    """


@dataclass(eq=False, kw_only=True)
class RecoveryOption(action_description_core.RecoverySpecification):
    """
    Guarded descriptive recovery option with an intended restored condition.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#RecoveryOption",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#requiresCapability",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#CapabilityRequirement"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#addressesFailure",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#FailureSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#guardedBy",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#restoresCondition",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    addresses_failure: list[FailureSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#addressesFailure",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#FailureSpecification",
        ).as_dict(),
    )
    """
    Failure addressed by a proposed recovery.
    """

    guarded_by: action_description_core.ConditionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#guardedBy",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    Applicability guard.
    """

    restores_condition: action_description_core.ConditionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#restoresCondition",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    Intended restored condition, not a guaranteed effect.
    """

    retry_budget: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#retryBudget",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Optional explicit dimensionless retry budget; no default inferred.
    """

    uses_strategy: capabilities_strategies.ExecutionStrategy | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#usesStrategy",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#ExecutionStrategy",
        ).as_dict(),
    )
    """
    The execution strategy carrying out the recovery option.
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class AddressesFailureProperty(ObjectPropertyDescriptor):
    """
    Failure addressed by a proposed recovery.
    """


@dataclass(kw_only=True, eq=False)
class AlternativeToProperty(ObjectPropertyDescriptor):
    """
    Alternative explanation; not logical negation.
    """


@dataclass(kw_only=True, eq=False)
class CandidateCauseProperty(ObjectPropertyDescriptor):
    """
    Proposed cause condition.
    """


@dataclass(kw_only=True, eq=False)
class DetectedByProperty(ObjectPropertyDescriptor):
    """
    Criterion describing failure detection.
    """


@dataclass(kw_only=True, eq=False)
class ExplainsFailureProperty(ObjectPropertyDescriptor):
    """
    Failure explained by this candidate hypothesis.
    """


@dataclass(kw_only=True, eq=False)
class GuardedByProperty(ObjectPropertyDescriptor):
    """
    Applicability guard.
    """


@dataclass(kw_only=True, eq=False)
class HasFailureProperty(ObjectPropertyDescriptor):
    """
    Failure modes in this profile.
    """


@dataclass(kw_only=True, eq=False)
class HasFailureProfileProperty(action_description_core.HasComponentProperty):
    """
    Potential failures for this action.
    """


@dataclass(kw_only=True, eq=False)
class HasHypothesisProperty(ObjectPropertyDescriptor):
    """
    Candidate explanations.
    """


@dataclass(kw_only=True, eq=False)
class HasRecoveryOptionProperty(ObjectPropertyDescriptor):
    """
    Potential recovery options.
    """


@dataclass(kw_only=True, eq=False)
class RefutingEvidenceProperty(ObjectPropertyDescriptor):
    """
    Evidence offered against the hypothesis.
    """


@dataclass(kw_only=True, eq=False)
class RestoresConditionProperty(ObjectPropertyDescriptor):
    """
    Intended restored condition, not a guaranteed effect.
    """


@dataclass(kw_only=True, eq=False)
class RetryBudgetProperty(ObjectPropertyDescriptor):
    """
    Optional explicit dimensionless retry budget; no default inferred.
    """


@dataclass(kw_only=True, eq=False)
class SupportingEvidenceProperty(ObjectPropertyDescriptor):
    """
    Evidence offered in support; not automatically accepted.
    """


@dataclass(kw_only=True, eq=False)
class UsesStrategyProperty(ObjectPropertyDescriptor):
    """
    The execution strategy carrying out the recovery option.
    """


# %% descriptor attachments

RecoveryOption.addresses_failure = AddressesFailureProperty(
    domain=RecoveryOption, field_name="addresses_failure"
)
DiagnosticHypothesis.alternative_to = AlternativeToProperty(
    domain=DiagnosticHypothesis, field_name="alternative_to"
)
DiagnosticHypothesis.candidate_cause = CandidateCauseProperty(
    domain=DiagnosticHypothesis, field_name="candidate_cause"
)
FailureSpecification.detected_by = DetectedByProperty(
    domain=FailureSpecification, field_name="detected_by"
)
DiagnosticHypothesis.explains_failure = ExplainsFailureProperty(
    domain=DiagnosticHypothesis, field_name="explains_failure"
)
RecoveryOption.guarded_by = GuardedByProperty(
    domain=RecoveryOption, field_name="guarded_by"
)
FailureProfile.has_failure = HasFailureProperty(
    domain=FailureProfile, field_name="has_failure"
)
action_description_core.ActionDescription.has_failure_profile = (
    HasFailureProfileProperty(
        domain=action_description_core.ActionDescription,
        field_name="has_failure_profile",
    )
)
FailureProfile.has_hypothesis = HasHypothesisProperty(
    domain=FailureProfile, field_name="has_hypothesis"
)
FailureProfile.has_recovery_option = HasRecoveryOptionProperty(
    domain=FailureProfile, field_name="has_recovery_option"
)
DiagnosticHypothesis.refuting_evidence = RefutingEvidenceProperty(
    domain=DiagnosticHypothesis, field_name="refuting_evidence"
)
RecoveryOption.restores_condition = RestoresConditionProperty(
    domain=RecoveryOption, field_name="restores_condition"
)
RecoveryOption.retry_budget = RetryBudgetProperty(
    domain=RecoveryOption, field_name="retry_budget"
)
DiagnosticHypothesis.supporting_evidence = SupportingEvidenceProperty(
    domain=DiagnosticHypothesis, field_name="supporting_evidence"
)
RecoveryOption.uses_strategy = UsesStrategyProperty(
    domain=RecoveryOption, field_name="uses_strategy"
)
