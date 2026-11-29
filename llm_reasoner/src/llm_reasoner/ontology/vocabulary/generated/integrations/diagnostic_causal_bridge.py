"""
Ties the diagnosis of a failure to the causal view: an association says that a causal link would explain a proposed cause of a failure, the cause of the hypothesis being the cause of the link. It proposes an explanation and proves none.

Generated from ``diagnostic-causal-bridge.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
from llm_reasoner.ontology.vocabulary.generated.causality import causal_mechanisms
from llm_reasoner.ontology.vocabulary.generated.planning import failure_diagnosis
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
class DiagnosticCausalAssociation(action_description_core.ActionComponent):
    """
    A proposal that a causal link explains a hypothesis about a failure, with where that explanation applies; never a proof of the root cause.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/diagnostic-causal-bridge.owl#DiagnosticCausalAssociation",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasApplicability",
                    quantifier=Quantifier.MAXIMUM,
                    cardinality=1,
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasApplicability",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ApplicabilitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/diagnostic-causal-bridge.owl#causalLink",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#CausalLink"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/diagnostic-causal-bridge.owl#causeCondition",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/diagnostic-causal-bridge.owl#hypothesis",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#DiagnosticHypothesis"
                    ),
                ),
            ),
            definition=None,
        )

    has_applicability: action_description_core.ApplicabilitySpecification | None = (
        field(
            default=None,
            metadata=PropertyTerm(
                iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasApplicability",
                functional=True,
                range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ApplicabilitySpecification",
            ).as_dict(),
        )
    )
    """
    Domain of applicability, not a universal guarantee.
    """

    causal_link: causal_mechanisms.CausalLink | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/diagnostic-causal-bridge.owl#causalLink",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#CausalLink",
        ).as_dict(),
    )
    """
    The causal link that would explain the hypothesis: the link starting from the cause the hypothesis proposes.
    """

    cause_condition: action_description_core.ConditionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/diagnostic-causal-bridge.owl#causeCondition",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    The condition that is both the cause the hypothesis proposes and the cause of the causal link.
    """

    hypothesis: failure_diagnosis.DiagnosticHypothesis | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/diagnostic-causal-bridge.owl#hypothesis",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#DiagnosticHypothesis",
        ).as_dict(),
    )
    """
    The proposed cause of a failure the association gives an explanation for.
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class CausalLinkProperty(ObjectPropertyDescriptor):
    """
    The causal link that would explain the hypothesis: the link starting from the cause the hypothesis proposes.
    """


@dataclass(kw_only=True, eq=False)
class CauseConditionProperty(ObjectPropertyDescriptor):
    """
    The condition that is both the cause the hypothesis proposes and the cause of the causal link.
    """


@dataclass(kw_only=True, eq=False)
class HasCausalAssociationProperty(ObjectPropertyDescriptor):
    """
    An association of one of the profile's hypotheses with the causal link that would explain it.
    """


@dataclass(kw_only=True, eq=False)
class HypothesisProperty(ObjectPropertyDescriptor):
    """
    The proposed cause of a failure the association gives an explanation for.
    """


# %% descriptor attachments

DiagnosticCausalAssociation.has_applicability = (
    action_description_core.HasApplicabilityProperty(
        domain=DiagnosticCausalAssociation, field_name="has_applicability"
    )
)
DiagnosticCausalAssociation.causal_link = CausalLinkProperty(
    domain=DiagnosticCausalAssociation, field_name="causal_link"
)
DiagnosticCausalAssociation.cause_condition = CauseConditionProperty(
    domain=DiagnosticCausalAssociation, field_name="cause_condition"
)
failure_diagnosis.FailureProfile.has_causal_association = HasCausalAssociationProperty(
    domain=failure_diagnosis.FailureProfile, field_name="has_causal_association"
)
DiagnosticCausalAssociation.hypothesis = HypothesisProperty(
    domain=DiagnosticCausalAssociation, field_name="hypothesis"
)
