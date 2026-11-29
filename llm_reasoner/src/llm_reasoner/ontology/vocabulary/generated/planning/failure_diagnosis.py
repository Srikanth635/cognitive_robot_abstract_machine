"""
The ways an action can fail, what each failure is recognised by and during which phases it may occur, what may have caused it, and what can be done about it. A recovery names the transition of the phase structure the action goes on by, so that a mismatch found at a control point leads to a corrective action (Flanagan, Bowman and Johansson 2006). A profile describes what can go wrong; it reports no failure that happened.

Generated from ``failure-diagnosis.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty
from typing_extensions import TYPE_CHECKING

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
from llm_reasoner.ontology.vocabulary.generated.planning import capabilities_strategies
from llm_reasoner.ontology.vocabulary.generated.structure import phases_transitions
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

if TYPE_CHECKING:
    from llm_reasoner.ontology.vocabulary.generated.integrations import (
        diagnostic_causal_bridge,
    )

# %% value partitions


class FailureKind(OpenValuePartition):
    """
    Reusable category of failure.
    """

    COLLISION = "http://aicor.knowledge/ontologies/failure-diagnosis.owl#Collision"
    """
    A thing of the action touched or struck something it was not meant to touch.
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
    The agent no longer determines what a thing it acts on does, as when a held object slips or drops.
    """

    NO_CANDIDATE_LEFT = (
        "http://aicor.knowledge/ontologies/failure-diagnosis.owl#NoCandidateLeft"
    )
    """
    None of the actions that could have been carried out was left to try, or none was admissible.
    """

    SPILLAGE = "http://aicor.knowledge/ontologies/failure-diagnosis.owl#Spillage"
    """
    Material being transferred ended up outside the place it was meant for.
    """

    UNMET_PRECONDITION = (
        "http://aicor.knowledge/ontologies/failure-diagnosis.owl#UnmetPrecondition"
    )
    """
    Something that has to hold before the action starts did not hold.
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
    A proposed cause of a failure. Evidence for it does not by itself establish it as the root cause.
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
    Another explanation of the same failure: a rival to this one, not its logical negation.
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
    The condition the hypothesis proposes as what brought the failure about.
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
    A failure the hypothesis would explain.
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
    The ways an action can fail, the proposed explanations of those failures and the responses to them.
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

    has_causal_association: list[
        diagnostic_causal_bridge.DiagnosticCausalAssociation
    ] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/diagnostic-causal-bridge.owl#hasCausalAssociation",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/diagnostic-causal-bridge.owl#DiagnosticCausalAssociation",
        ).as_dict(),
    )
    """
    An association of one of the profile's hypotheses with the causal link that would explain it.
    """

    has_failure: list[FailureSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#hasFailure",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#FailureSpecification",
        ).as_dict(),
    )
    """
    A way the action can fail.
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
    A proposed explanation of one of the profile's failures.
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
    A response to one of the profile's failures.
    """


@dataclass(eq=False, kw_only=True)
class FailureSpecification(action_description_core.ActionComponent):
    """
    A way an action can fail: its kind, what it is recognised by and the phases it may occur during. Not a failure that was observed.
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
    A condition the failure is recognised by once it holds.
    """

    failure_kind: FailureKind | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#failureKind",
            functional=True,
        ).as_dict(),
    )
    """
    The kind of failure the failure mode is a case of.
    """

    may_occur_during: list[action_description_core.PhaseSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#mayOccurDuring",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification",
        ).as_dict(),
    )
    """
    A phase of the action during which the failure can come about.
    """


@dataclass(eq=False, kw_only=True)
class RecoveryOption(action_description_core.RecoverySpecification):
    """
    A response to a failure: when it may be tried, what it is meant to bring back, the ability it needs and the transition the action goes on by.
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
    A failure the recovery is a response to.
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
    The condition that has to hold for the recovery to be tried.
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
    The condition the recovery is meant to bring back; intended, not guaranteed.
    """

    resumes_through: phases_transitions.RecoveryTransition | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#resumesThrough",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/phases-transitions.owl#RecoveryTransition",
        ).as_dict(),
    )
    """
    The recovery transition of the phase structure by which the action goes on when the recovery is tried: out of the phase the failure occurred in, into the phase the action continues with.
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
    The quantity saying how often the recovery may be tried; optional, and no default is inferred.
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
    A failure the recovery is a response to.
    """


@dataclass(kw_only=True, eq=False)
class AlternativeToProperty(ObjectPropertyDescriptor):
    """
    Another explanation of the same failure: a rival to this one, not its logical negation.
    """

    @classproperty
    def is_symmetric(cls) -> bool:
        """
        Unlike :attr:`ObjectPropertyDescriptor.is_symmetric`, the property is symmetric.
        """
        return True


@dataclass(kw_only=True, eq=False)
class CandidateCauseProperty(ObjectPropertyDescriptor):
    """
    The condition the hypothesis proposes as what brought the failure about.
    """


@dataclass(kw_only=True, eq=False)
class DetectedByProperty(ObjectPropertyDescriptor):
    """
    A condition the failure is recognised by once it holds.
    """


@dataclass(kw_only=True, eq=False)
class ExplainsFailureProperty(ObjectPropertyDescriptor):
    """
    A failure the hypothesis would explain.
    """


@dataclass(kw_only=True, eq=False)
class GuardedByProperty(ObjectPropertyDescriptor):
    """
    The condition that has to hold for the recovery to be tried.
    """


@dataclass(kw_only=True, eq=False)
class HasFailureProperty(ObjectPropertyDescriptor):
    """
    A way the action can fail.
    """


@dataclass(kw_only=True, eq=False)
class HasFailureProfileProperty(action_description_core.HasComponentProperty):
    """
    What can go wrong with the action, why, and what can be done about it.
    """


@dataclass(kw_only=True, eq=False)
class HasHypothesisProperty(ObjectPropertyDescriptor):
    """
    A proposed explanation of one of the profile's failures.
    """


@dataclass(kw_only=True, eq=False)
class HasRecoveryOptionProperty(ObjectPropertyDescriptor):
    """
    A response to one of the profile's failures.
    """


@dataclass(kw_only=True, eq=False)
class MayOccurDuringProperty(ObjectPropertyDescriptor):
    """
    A phase of the action during which the failure can come about.
    """


@dataclass(kw_only=True, eq=False)
class RefutingEvidenceProperty(ObjectPropertyDescriptor):
    """
    Evidence offered against the hypothesis.
    """


@dataclass(kw_only=True, eq=False)
class RestoresConditionProperty(ObjectPropertyDescriptor):
    """
    The condition the recovery is meant to bring back; intended, not guaranteed.
    """


@dataclass(kw_only=True, eq=False)
class ResumesThroughProperty(ObjectPropertyDescriptor):
    """
    The recovery transition of the phase structure by which the action goes on when the recovery is tried: out of the phase the failure occurred in, into the phase the action continues with.
    """


@dataclass(kw_only=True, eq=False)
class RetryBudgetProperty(ObjectPropertyDescriptor):
    """
    The quantity saying how often the recovery may be tried; optional, and no default is inferred.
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
FailureSpecification.may_occur_during = MayOccurDuringProperty(
    domain=FailureSpecification, field_name="may_occur_during"
)
DiagnosticHypothesis.refuting_evidence = RefutingEvidenceProperty(
    domain=DiagnosticHypothesis, field_name="refuting_evidence"
)
RecoveryOption.restores_condition = RestoresConditionProperty(
    domain=RecoveryOption, field_name="restores_condition"
)
RecoveryOption.resumes_through = ResumesThroughProperty(
    domain=RecoveryOption, field_name="resumes_through"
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
