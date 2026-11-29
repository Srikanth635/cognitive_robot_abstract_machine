"""
Force dynamics after Talmy (1988): how entities stand to one another with respect to force. A focal entity, the agonist, tends by itself toward motion or toward rest; an opposing entity, the antagonist, is the stronger or the weaker of the two; and what becomes of the agonist follows from that.

Generated from ``force-dynamics.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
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


class Resultant(OpenValuePartition):
    """
    Described resultant motion/rest/unknown; never inferred from a force magnitude.
    """

    MOTION = "http://aicor.knowledge/ontologies/force-dynamics.owl#Motion"
    """
    The agonist moves or changes.
    """

    REST = "http://aicor.knowledge/ontologies/force-dynamics.owl#Rest"
    """
    The agonist stays where and as it is.
    """

    UNKNOWN_RESULT = (
        "http://aicor.knowledge/ontologies/force-dynamics.owl#UnknownResult"
    )
    """
    What becomes of the agonist is not described.
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            Resultant.MOTION: "http://aicor.knowledge/ontologies/force-dynamics.owl",
            Resultant.REST: "http://aicor.knowledge/ontologies/force-dynamics.owl",
            Resultant.UNKNOWN_RESULT: "http://aicor.knowledge/ontologies/force-dynamics.owl",
        }[self]


class StrengthRelation(OpenValuePartition):
    """
    Qualitative relative strength, with unknown explicitly representable.
    """

    AGONIST_STRONGER = (
        "http://aicor.knowledge/ontologies/force-dynamics.owl#AgonistStronger"
    )
    """
    The agonist prevails: what it tends toward by itself comes about.
    """

    ANTAGONIST_STRONGER = (
        "http://aicor.knowledge/ontologies/force-dynamics.owl#AntagonistStronger"
    )
    """
    The antagonist prevails: the agonist is kept from what it tends toward by itself.
    """

    BALANCED = "http://aicor.knowledge/ontologies/force-dynamics.owl#Balanced"
    """
    Neither participant prevails.
    """

    UNKNOWN_STRENGTH = (
        "http://aicor.knowledge/ontologies/force-dynamics.owl#UnknownStrength"
    )
    """
    Which participant prevails is not described.
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            StrengthRelation.AGONIST_STRONGER: "http://aicor.knowledge/ontologies/force-dynamics.owl",
            StrengthRelation.ANTAGONIST_STRONGER: "http://aicor.knowledge/ontologies/force-dynamics.owl",
            StrengthRelation.BALANCED: "http://aicor.knowledge/ontologies/force-dynamics.owl",
            StrengthRelation.UNKNOWN_STRENGTH: "http://aicor.knowledge/ontologies/force-dynamics.owl",
        }[self]


class Tendency(OpenValuePartition):
    """
    Qualitative tendency toward motion or rest.
    """

    TOWARD_MOTION = "http://aicor.knowledge/ontologies/force-dynamics.owl#TowardMotion"
    """
    Left to itself, the participant would move or change, as a liquid would fall.
    """

    TOWARD_REST = "http://aicor.knowledge/ontologies/force-dynamics.owl#TowardRest"
    """
    Left to itself, the participant would stay where and as it is.
    """

    UNKNOWN_TENDENCY = (
        "http://aicor.knowledge/ontologies/force-dynamics.owl#UnknownTendency"
    )
    """
    What the participant tends toward by itself is not described.
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            Tendency.TOWARD_MOTION: "http://aicor.knowledge/ontologies/force-dynamics.owl",
            Tendency.TOWARD_REST: "http://aicor.knowledge/ontologies/force-dynamics.owl",
            Tendency.UNKNOWN_TENDENCY: "http://aicor.knowledge/ontologies/force-dynamics.owl",
        }[self]


# %% classes


@dataclass(eq=False, kw_only=True)
class ForceDynamicDescription(action_description_core.PerspectiveDescription):
    """
    Qualitative opposing-force pattern; no measured force or physical prediction.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/force-dynamics.owl#ForceDynamicDescription",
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
                    property_iri="http://aicor.knowledge/ontologies/force-dynamics.owl#agonist",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/force-dynamics.owl#ForceParticipant"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/force-dynamics.owl#antagonist",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/force-dynamics.owl#ForceParticipant"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/force-dynamics.owl#describedResult",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/force-dynamics.owl#Resultant"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/force-dynamics.owl#relativeStrength",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/force-dynamics.owl#StrengthRelation"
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

    agonist: ForceParticipant | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/force-dynamics.owl#agonist",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/force-dynamics.owl#ForceParticipant",
        ).as_dict(),
    )
    """
    The focal participant of the pattern: the one whose tendency is at issue, and of which the pattern says whether it comes to move or to rest.
    """

    antagonist: ForceParticipant | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/force-dynamics.owl#antagonist",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/force-dynamics.owl#ForceParticipant",
        ).as_dict(),
    )
    """
    The participant opposing the agonist: it keeps the agonist from what it tends toward, or fails to.
    """

    at_phase: list[action_description_core.PhaseSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/force-dynamics.owl#atPhase",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification",
        ).as_dict(),
    )
    """
    A phase of the action the pattern holds in.
    """

    described_result: Resultant | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/force-dynamics.owl#describedResult",
            functional=True,
        ).as_dict(),
    )
    """
    What becomes of the agonist under the opposition: it moves or it rests.
    """

    relative_strength: StrengthRelation | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/force-dynamics.owl#relativeStrength",
            functional=True,
        ).as_dict(),
    )
    """
    Which of the two participants prevails.
    """


@dataclass(eq=False, kw_only=True)
class ForceParticipant(action_description_core.ActionComponent):
    """
    Entity specification in a qualitative force role.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/force-dynamics.owl#ForceParticipant",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/force-dynamics.owl#entity",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/force-dynamics.owl#tendency",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/force-dynamics.owl#Tendency"
                    ),
                ),
            ),
            definition=None,
        )

    entity: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/force-dynamics.owl#entity",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    The entity taking the force role.
    """

    tendency: Tendency | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/force-dynamics.owl#tendency",
            functional=True,
        ).as_dict(),
    )
    """
    What the participant tends toward by itself, were nothing opposing it.
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class AgonistProperty(ObjectPropertyDescriptor):
    """
    The focal participant of the pattern: the one whose tendency is at issue, and of which the pattern says whether it comes to move or to rest.
    """


@dataclass(kw_only=True, eq=False)
class AntagonistProperty(ObjectPropertyDescriptor):
    """
    The participant opposing the agonist: it keeps the agonist from what it tends toward, or fails to.
    """


@dataclass(kw_only=True, eq=False)
class AtPhaseProperty(ObjectPropertyDescriptor):
    """
    A phase of the action the pattern holds in.
    """


@dataclass(kw_only=True, eq=False)
class EntityProperty(ObjectPropertyDescriptor):
    """
    The entity taking the force role.
    """


# %% descriptor attachments

ForceDynamicDescription.has_applicability = (
    action_description_core.HasApplicabilityProperty(
        domain=ForceDynamicDescription, field_name="has_applicability"
    )
)
ForceDynamicDescription.agonist = AgonistProperty(
    domain=ForceDynamicDescription, field_name="agonist"
)
ForceDynamicDescription.antagonist = AntagonistProperty(
    domain=ForceDynamicDescription, field_name="antagonist"
)
ForceDynamicDescription.at_phase = AtPhaseProperty(
    domain=ForceDynamicDescription, field_name="at_phase"
)
ForceParticipant.entity = EntityProperty(domain=ForceParticipant, field_name="entity")
