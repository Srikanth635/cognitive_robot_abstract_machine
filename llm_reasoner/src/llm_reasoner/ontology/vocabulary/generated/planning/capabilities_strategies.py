"""


Generated from ``capabilities-strategies.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
from llm_reasoner.ontology.vocabulary.generated.core import knowledge_context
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
    PropertyRestriction,
    PropertyTerm,
    Quantifier,
    UnionOf,
)

# %% classes


@dataclass(eq=False, kw_only=True)
class CapabilityAssessment(DescriptionEntity):
    """
    Evidence-backed contextual assessment of a requirement, not a provider or robot.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#CapabilityAssessment",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#assessesRequirement",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#CapabilityRequirement"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#assessmentContext",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ApplicabilitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#assessmentOutcome",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/knowledge-context.owl#AssessmentOutcome"
                    ),
                ),
            ),
            definition=None,
        )

    assesses_requirement: action_description_core.CapabilityRequirement | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#assessesRequirement",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#CapabilityRequirement",
        ).as_dict(),
    )
    """
    Requirement under assessment.
    """

    assessment_context: list[action_description_core.ApplicabilitySpecification] = (
        field(
            default_factory=list,
            metadata=PropertyTerm(
                iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#assessmentContext",
                functional=False,
                range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ApplicabilitySpecification",
            ).as_dict(),
        )
    )
    """
    Scope of the assessment.
    """

    assessment_evidence: list[action_description_core.EvidenceRecord] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#assessmentEvidence",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EvidenceRecord",
        ).as_dict(),
    )
    """
    Evidence for a met or unmet outcome.
    """

    assessment_outcome: knowledge_context.AssessmentOutcome | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#assessmentOutcome",
            functional=True,
        ).as_dict(),
    )
    """
    Context-specific assessment outcome.
    """

    sha256: list[str] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#sha256",
            functional=False,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Sha256
    """


@dataclass(eq=False, kw_only=True)
class CapabilityProfile(action_description_core.ActionComponent):
    """
    Grouped capability requirements; no robot capability is asserted.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#CapabilityProfile",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#requiresCapability",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#CapabilityRequirement"
                    ),
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class ExecutionStrategy(action_description_core.ActionComponent):
    """
    Partial-order strategy specification; no executable schedule.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#ExecutionStrategy",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#hasStep",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#StrategyStep"
                    ),
                ),
            ),
            definition=None,
        )

    has_step: list[StrategyStep] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#hasStep",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#StrategyStep",
        ).as_dict(),
    )
    """
    Steps owned by a strategy.
    """


@dataclass(eq=False, kw_only=True)
class ProcessModuleRequirement(action_description_core.ActionComponent):
    """
    Abstract process interface requirement, independent of a provider API.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#ProcessModuleRequirement",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#fulfillsRequirement",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#CapabilityRequirement"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#interfaceKey",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
            ),
            definition=None,
        )

    fulfills_requirement: list[action_description_core.CapabilityRequirement] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#fulfillsRequirement",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#CapabilityRequirement",
        ).as_dict(),
    )
    """
    Capability requirement this interface is intended to fulfill.
    """

    input_parameter: list[action_description_core.ParameterSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#inputParameter",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Required abstract input.
    """

    interface_key: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#interfaceKey",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Stable abstract interface identifier, not a runtime endpoint.
    """

    output_parameter: list[action_description_core.ParameterSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#outputParameter",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Declared abstract output.
    """


@dataclass(eq=False, kw_only=True)
class StrategyStep(action_description_core.ActionComponent):
    """
    Descriptive action step with abstract process requirements.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#StrategyStep",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#appliesDuring",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#requiresProcess",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#ProcessModuleRequirement"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#stepDescription",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionDescription"
                    ),
                ),
            ),
            definition=None,
        )

    applies_during: list[action_description_core.PhaseSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#appliesDuring",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification",
        ).as_dict(),
    )
    """
    Optional phase it applies during.
    """

    completion_condition: list[action_description_core.ConditionSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#completionCondition",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    Descriptive completion requirement.
    """

    precedes_step: list[StrategyStep] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#precedesStep",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#StrategyStep",
        ).as_dict(),
    )
    """
    Partial-order precedence, not a timing guarantee.
    """

    precondition: list[action_description_core.ConditionSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#precondition",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    Descriptive step precondition.
    """

    requires_process: list[ProcessModuleRequirement] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#requiresProcess",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#ProcessModuleRequirement",
        ).as_dict(),
    )
    """
    Required process interface.
    """

    step_description: action_description_core.ActionDescription | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#stepDescription",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionDescription",
        ).as_dict(),
    )
    """
    The description of the action the step performs.
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class AssessesRequirementProperty(ObjectPropertyDescriptor):
    """
    Requirement under assessment.
    """


@dataclass(kw_only=True, eq=False)
class AssessmentContextProperty(ObjectPropertyDescriptor):
    """
    Scope of the assessment.
    """


@dataclass(kw_only=True, eq=False)
class AssessmentEvidenceProperty(ObjectPropertyDescriptor):
    """
    Evidence for a met or unmet outcome.
    """


@dataclass(kw_only=True, eq=False)
class CompletionConditionProperty(ObjectPropertyDescriptor):
    """
    Descriptive completion requirement.
    """


@dataclass(kw_only=True, eq=False)
class FulfillsRequirementProperty(ObjectPropertyDescriptor):
    """
    Capability requirement this interface is intended to fulfill.
    """


@dataclass(kw_only=True, eq=False)
class HasCapabilityProfileProperty(action_description_core.HasComponentProperty):
    """
    Capability requirements for this action.
    """


@dataclass(kw_only=True, eq=False)
class HasStepProperty(ObjectPropertyDescriptor):
    """
    Steps owned by a strategy.
    """


@dataclass(kw_only=True, eq=False)
class HasStrategyProperty(action_description_core.HasComponentProperty):
    """
    Candidate strategy.
    """


@dataclass(kw_only=True, eq=False)
class InputParameterProperty(ObjectPropertyDescriptor):
    """
    Required abstract input.
    """


@dataclass(kw_only=True, eq=False)
class OutputParameterProperty(ObjectPropertyDescriptor):
    """
    Declared abstract output.
    """


@dataclass(kw_only=True, eq=False)
class PrecedesStepProperty(ObjectPropertyDescriptor):
    """
    Partial-order precedence, not a timing guarantee.
    """


@dataclass(kw_only=True, eq=False)
class PreconditionProperty(ObjectPropertyDescriptor):
    """
    Descriptive step precondition.
    """


@dataclass(kw_only=True, eq=False)
class RequiresProcessProperty(ObjectPropertyDescriptor):
    """
    Required process interface.
    """


@dataclass(kw_only=True, eq=False)
class StepDescriptionProperty(ObjectPropertyDescriptor):
    """
    The description of the action the step performs.
    """


# %% descriptor attachments

StrategyStep.applies_during = action_description_core.AppliesDuringProperty(
    domain=StrategyStep, field_name="applies_during"
)
CapabilityAssessment.assesses_requirement = AssessesRequirementProperty(
    domain=CapabilityAssessment, field_name="assesses_requirement"
)
CapabilityAssessment.assessment_context = AssessmentContextProperty(
    domain=CapabilityAssessment, field_name="assessment_context"
)
CapabilityAssessment.assessment_evidence = AssessmentEvidenceProperty(
    domain=CapabilityAssessment, field_name="assessment_evidence"
)
StrategyStep.completion_condition = CompletionConditionProperty(
    domain=StrategyStep, field_name="completion_condition"
)
ProcessModuleRequirement.fulfills_requirement = FulfillsRequirementProperty(
    domain=ProcessModuleRequirement, field_name="fulfills_requirement"
)
action_description_core.ActionDescription.has_capability_profile = (
    HasCapabilityProfileProperty(
        domain=action_description_core.ActionDescription,
        field_name="has_capability_profile",
    )
)
ExecutionStrategy.has_step = HasStepProperty(
    domain=ExecutionStrategy, field_name="has_step"
)
action_description_core.ActionDescription.has_strategy = HasStrategyProperty(
    domain=action_description_core.ActionDescription, field_name="has_strategy"
)
ProcessModuleRequirement.input_parameter = InputParameterProperty(
    domain=ProcessModuleRequirement, field_name="input_parameter"
)
ProcessModuleRequirement.output_parameter = OutputParameterProperty(
    domain=ProcessModuleRequirement, field_name="output_parameter"
)
StrategyStep.precedes_step = PrecedesStepProperty(
    domain=StrategyStep, field_name="precedes_step"
)
StrategyStep.precondition = PreconditionProperty(
    domain=StrategyStep, field_name="precondition"
)
StrategyStep.requires_process = RequiresProcessProperty(
    domain=StrategyStep, field_name="requires_process"
)
StrategyStep.step_description = StepDescriptionProperty(
    domain=StrategyStep, field_name="step_description"
)
