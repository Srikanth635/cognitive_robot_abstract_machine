"""


Generated from ``causal-mechanisms.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
from llm_reasoner.ontology.vocabulary.generated.structure import conditions_outcomes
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
class CausalLink(action_description_core.ActionComponent):
    """
    Reified causal hypothesis connecting antecedent and consequent conditions through a mechanism.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#CausalLink",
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
                    property_iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#antecedent",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#consequent",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#mechanism",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#MechanismSpecification"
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

    antecedent: action_description_core.ConditionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#antecedent",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    Described cause condition.
    """

    consequent: action_description_core.ConditionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#consequent",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    Described effect condition.
    """

    enabling_condition: list[EnablingCondition] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#enablingCondition",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#EnablingCondition",
        ).as_dict(),
    )
    """
    Explicit enabling conditions.
    """

    mechanism: MechanismSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#mechanism",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#MechanismSpecification",
        ).as_dict(),
    )
    """
    Proposed explanatory mechanism.
    """

    precedes_link: list[CausalLink] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#precedesLink",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#CausalLink",
        ).as_dict(),
    )
    """
    Explanatory chain order; does not entail transitive causation.
    """


@dataclass(eq=False, kw_only=True)
class CausalModel(action_description_core.CausalSpecification):
    """
    Description of proposed causal relationships, not an identified causal system.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#CausalModel",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#hasLink",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#CausalLink"
                    ),
                ),
            ),
            definition=None,
        )

    has_link: list[CausalLink] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#hasLink",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#CausalLink",
        ).as_dict(),
    )
    """
    Links belonging to this proposed model.
    """

    has_suppression: list[SuppressionSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#hasSuppression",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#SuppressionSpecification",
        ).as_dict(),
    )
    """
    Suppression hypotheses in the model.
    """


@dataclass(eq=False, kw_only=True)
class EnablingCondition(action_description_core.ConditionSpecification):
    """
    Condition enabling a proposed mechanism; not automatically sufficient.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#EnablingCondition",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class InterventionSpecification(action_description_core.ActionComponent):
    """
    Proposed intervention described by an intended outcome. Does not establish an interventional effect.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#InterventionSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#intendedOutcome",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#OutcomeSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    intended_outcome: conditions_outcomes.OutcomeSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#intendedOutcome",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#OutcomeSpecification",
        ).as_dict(),
    )
    """
    Desired intervention outcome.
    """


@dataclass(eq=False, kw_only=True)
class MechanismSpecification(action_description_core.ActionComponent):
    """
    Explanatory mechanism description, with explicit assumptions and applicability.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#MechanismSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasApplicability",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ApplicabilitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#assumption",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    has_applicability: list[action_description_core.ApplicabilitySpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasApplicability",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ApplicabilitySpecification",
        ).as_dict(),
    )
    """
    Domain of applicability, not a universal guarantee.
    """

    assumption: list[action_description_core.ConditionSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#assumption",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    Assumption of the mechanism or physical model.
    """


@dataclass(eq=False, kw_only=True)
class SuppressionSpecification(action_description_core.ActionComponent):
    """
    Hypothesis that an intervention suppresses a specified causal link.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#SuppressionSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#intervention",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#InterventionSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#suppressedLink",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#CausalLink"
                    ),
                ),
            ),
            definition=None,
        )

    intervention: InterventionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#intervention",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#InterventionSpecification",
        ).as_dict(),
    )
    """
    Proposed suppressing intervention.
    """

    suppressed_link: CausalLink | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#suppressedLink",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#CausalLink",
        ).as_dict(),
    )
    """
    Target causal hypothesis.
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class AntecedentProperty(ObjectPropertyDescriptor):
    """
    Described cause condition.
    """


@dataclass(kw_only=True, eq=False)
class AssumptionProperty(ObjectPropertyDescriptor):
    """
    Assumption of the mechanism or physical model.
    """


@dataclass(kw_only=True, eq=False)
class ConsequentProperty(ObjectPropertyDescriptor):
    """
    Described effect condition.
    """


@dataclass(kw_only=True, eq=False)
class EnablingConditionProperty(ObjectPropertyDescriptor):
    """
    Explicit enabling conditions.
    """


@dataclass(kw_only=True, eq=False)
class HasLinkProperty(ObjectPropertyDescriptor):
    """
    Links belonging to this proposed model.
    """


@dataclass(kw_only=True, eq=False)
class HasSuppressionProperty(ObjectPropertyDescriptor):
    """
    Suppression hypotheses in the model.
    """


@dataclass(kw_only=True, eq=False)
class IntendedOutcomeProperty(ObjectPropertyDescriptor):
    """
    Desired intervention outcome.
    """


@dataclass(kw_only=True, eq=False)
class InterventionProperty(ObjectPropertyDescriptor):
    """
    Proposed suppressing intervention.
    """


@dataclass(kw_only=True, eq=False)
class MechanismProperty(ObjectPropertyDescriptor):
    """
    Proposed explanatory mechanism.
    """


@dataclass(kw_only=True, eq=False)
class PrecedesLinkProperty(ObjectPropertyDescriptor):
    """
    Explanatory chain order; does not entail transitive causation.
    """


@dataclass(kw_only=True, eq=False)
class SuppressedLinkProperty(ObjectPropertyDescriptor):
    """
    Target causal hypothesis.
    """


# %% descriptor attachments

CausalLink.applies_during = action_description_core.AppliesDuringProperty(
    domain=CausalLink, field_name="applies_during"
)
MechanismSpecification.has_applicability = (
    action_description_core.HasApplicabilityProperty(
        domain=MechanismSpecification, field_name="has_applicability"
    )
)
CausalLink.antecedent = AntecedentProperty(domain=CausalLink, field_name="antecedent")
MechanismSpecification.assumption = AssumptionProperty(
    domain=MechanismSpecification, field_name="assumption"
)
CausalLink.consequent = ConsequentProperty(domain=CausalLink, field_name="consequent")
CausalLink.enabling_condition = EnablingConditionProperty(
    domain=CausalLink, field_name="enabling_condition"
)
CausalModel.has_link = HasLinkProperty(domain=CausalModel, field_name="has_link")
CausalModel.has_suppression = HasSuppressionProperty(
    domain=CausalModel, field_name="has_suppression"
)
InterventionSpecification.intended_outcome = IntendedOutcomeProperty(
    domain=InterventionSpecification, field_name="intended_outcome"
)
SuppressionSpecification.intervention = InterventionProperty(
    domain=SuppressionSpecification, field_name="intervention"
)
CausalLink.mechanism = MechanismProperty(domain=CausalLink, field_name="mechanism")
CausalLink.precedes_link = PrecedesLinkProperty(
    domain=CausalLink, field_name="precedes_link"
)
SuppressionSpecification.suppressed_link = SuppressedLinkProperty(
    domain=SuppressionSpecification, field_name="suppressed_link"
)
