"""
How an action brings about what follows from it: causal links from a condition that comes to hold to the condition it brings about, each through a mechanism, in chains from what the robot does to the effect in the world, with the interventions that keep an unwanted effect from coming about.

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
    The cause: the condition that, once it holds, brings the consequent about.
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
    The effect: the condition the antecedent brings about.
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
    A condition that has to hold as well for the cause to have its effect, without being the cause itself.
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
    How the cause brings the effect about, such as gravity pulling a liquid over a lowered rim.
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
    A link that follows this one in a causal chain: what this link brings about is what that link starts from. Transitive causation is not entailed.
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
    What the mechanism or physical model takes for granted, such as the liquid flowing freely.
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
    What is done to keep the suppressed link from having its effect.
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
    The causal link whose effect is unwanted and is kept from coming about.
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class AntecedentProperty(ObjectPropertyDescriptor):
    """
    The cause: the condition that, once it holds, brings the consequent about.
    """


@dataclass(kw_only=True, eq=False)
class AssumptionProperty(ObjectPropertyDescriptor):
    """
    What the mechanism or physical model takes for granted, such as the liquid flowing freely.
    """


@dataclass(kw_only=True, eq=False)
class ConsequentProperty(ObjectPropertyDescriptor):
    """
    The effect: the condition the antecedent brings about.
    """


@dataclass(kw_only=True, eq=False)
class EnablingConditionProperty(ObjectPropertyDescriptor):
    """
    A condition that has to hold as well for the cause to have its effect, without being the cause itself.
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
    What is done to keep the suppressed link from having its effect.
    """


@dataclass(kw_only=True, eq=False)
class MechanismProperty(ObjectPropertyDescriptor):
    """
    How the cause brings the effect about, such as gravity pulling a liquid over a lowered rim.
    """


@dataclass(kw_only=True, eq=False)
class PrecedesLinkProperty(ObjectPropertyDescriptor):
    """
    A link that follows this one in a causal chain: what this link brings about is what that link starts from. Transitive causation is not entailed.
    """


@dataclass(kw_only=True, eq=False)
class SuppressedLinkProperty(ObjectPropertyDescriptor):
    """
    The causal link whose effect is unwanted and is kept from coming about.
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
