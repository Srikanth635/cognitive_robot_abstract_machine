"""
An action seen as a frame (Minsky 1974): a stereotype with slots for what takes part in it and what has to be settled about it. A slot says what it stands for, how many fillers it takes and what is assumed for it when nothing is said; a frame says which conditions the fillers have to meet together. A frame may specialise another and override what it takes over. The projection classes describe a frame view made from one knowledge record.

Generated from ``frame-perspective.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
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
    PropertyRestriction,
    PropertyTerm,
    Quantifier,
    UnionOf,
)

# %% classes


@dataclass(eq=False, kw_only=True)
class FrameDefinition(action_description_core.PerspectiveDescription):
    """
    A stereotype of a kind of action or situation: its slots and the conditions their fillers have to meet together. It may specialise one parent frame.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#FrameDefinition",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )

    filler_condition: list[action_description_core.ConditionSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#fillerCondition",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    A condition the fillers of the frame's slots have to meet together, such as one container having room for what another holds.
    """

    has_override: list[SlotOverride] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#hasOverride",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#SlotOverride",
        ).as_dict(),
    )
    """
    A change the frame makes to a slot it takes over from its parent frame.
    """

    has_slot: list[SlotDefinition] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#hasSlot",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#SlotDefinition",
        ).as_dict(),
    )
    """
    A slot of the frame.
    """

    parent_frame: FrameDefinition | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#parentFrame",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#FrameDefinition",
        ).as_dict(),
    )
    """
    The more general frame this frame is a special case of and takes its slots over from.
    """


@dataclass(eq=False, kw_only=True)
class FrameProjectionArtifact(DescriptionEntity):
    """
    Frame view made from one version of a knowledge record; not a world event or executable designator.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#FrameProjectionArtifact",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#conformsToSpecification",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/frame-perspective.owl#FrameProjectionSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#derivedFromRecord",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeRecord"
                    ),
                ),
            ),
            definition=None,
        )

    conforms_to_specification: FrameProjectionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#conformsToSpecification",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#FrameProjectionSpecification",
        ).as_dict(),
    )
    """
    The specification the frame view was made by.
    """

    derived_from_record: action_description_core.KnowledgeRecord | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#derivedFromRecord",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeRecord",
        ).as_dict(),
    )
    """
    The version of the knowledge record the frame view was made from.
    """

    has_slot_value: list[FrameSlotValue] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#hasSlotValue",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#FrameSlotValue",
        ).as_dict(),
    )
    """
    Has Slot Value
    """

    includes_claim: list[action_description_core.KnowledgeClaim] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#includesClaim",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeClaim",
        ).as_dict(),
    )
    """
    A claim of the source record that the frame view shows.
    """

    projected_frame: list[FrameDefinition] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#projectedFrame",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#FrameDefinition",
        ).as_dict(),
    )
    """
    Projected Frame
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
class FrameProjectionSpecification(DescriptionEntity):
    """
    Contract mapping one immutable source record to a frame view.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#FrameProjectionSpecification",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Description",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#evidencePolicy",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#frameDefinition",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/frame-perspective.owl#FrameDefinition"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#missingInformationPolicy",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#projectionKey",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
            ),
            definition=None,
        )

    requires_capability: list[action_description_core.CapabilityRequirement] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#requiresCapability",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#CapabilityRequirement",
        ).as_dict(),
    )
    """
    Abstract capability required by a description. This relation states a requirement, not satisfaction, provider availability or execution readiness. Specialized properties retain the kind of requiring description.
    """

    allowed_status: list[action_description_core.EpistemicStatus] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#allowedStatus",
            functional=False,
        ).as_dict(),
    )
    """
    Allowed Status
    """

    evidence_policy: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#evidencePolicy",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Evidence Policy
    """

    frame_definition: FrameDefinition | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#frameDefinition",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#FrameDefinition",
        ).as_dict(),
    )
    """
    Frame Definition
    """

    missing_information_policy: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#missingInformationPolicy",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    What the frame view does with a slot the source record does not fill.
    """

    projection_key: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#projectionKey",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    The name the specification is known by.
    """


@dataclass(eq=False, kw_only=True)
class FrameSlotValue(DescriptionEntity):
    """
    Projected value with source-claim provenance, or an explicitly marked default.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#FrameSlotValue",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#fillsSlot",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/frame-perspective.owl#SlotDefinition"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#valueOrigin",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
            ),
            definition=None,
        )

    entity_value: list[DescriptionEntity | ConceptReference | ExternalIndividual] = (
        field(
            default_factory=list,
            metadata=PropertyTerm(
                iri="http://aicor.knowledge/ontologies/frame-perspective.owl#entityValue",
                functional=False,
                linked_range_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Entity",
            ).as_dict(),
        )
    )
    """
    Entity Value
    """

    fills_slot: SlotDefinition | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#fillsSlot",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#SlotDefinition",
        ).as_dict(),
    )
    """
    Fills Slot
    """

    literal_value: list[str] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#literalValue",
            functional=False,
        ).as_dict(),
    )
    """
    Literal Value
    """

    source_claim: list[action_description_core.KnowledgeClaim] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#sourceClaim",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeClaim",
        ).as_dict(),
    )
    """
    Source Claim
    """

    value_origin: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#valueOrigin",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Value Origin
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
class PathStep(DescriptionEntity):
    """
    One ordered predicate traversal; no executable attachment.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#PathStep",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Description",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#position",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://www.w3.org/2001/XMLSchema#positiveInteger"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#predicateIRI",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#anyURI"),
                ),
            ),
            definition=None,
        )

    requires_capability: list[action_description_core.CapabilityRequirement] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#requiresCapability",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#CapabilityRequirement",
        ).as_dict(),
    )
    """
    Abstract capability required by a description. This relation states a requirement, not satisfaction, provider availability or execution readiness. Specialized properties retain the kind of requiring description.
    """

    position: int | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#position",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#positiveInteger",
        ).as_dict(),
    )
    """
    Position
    """

    predicate_iri: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#predicateIRI",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#anyURI",
        ).as_dict(),
    )
    """
    Predicate IRI
    """


@dataclass(eq=False, kw_only=True)
class SlotDefinition(DescriptionEntity):
    """
    A slot of a frame: its name, what of the action it stands for, how many fillers it takes, and what is assumed for it when nothing is said. A default is an assumption, not a verified value.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#SlotDefinition",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Concept",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#minimumCount",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://www.w3.org/2001/XMLSchema#nonNegativeInteger"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#slotKey",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
            ),
            definition=None,
        )

    default_entity: list[DescriptionEntity | ConceptReference | ExternalIndividual] = (
        field(
            default_factory=list,
            metadata=PropertyTerm(
                iri="http://aicor.knowledge/ontologies/frame-perspective.owl#defaultEntity",
                functional=False,
                linked_range_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Entity",
            ).as_dict(),
        )
    )
    """
    What is assumed to fill the slot when nothing is said: a typical filler, which a request or the scene may replace.
    """

    default_literal: list[str] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#defaultLiteral",
            functional=False,
        ).as_dict(),
    )
    """
    The value assumed for the slot when nothing is said, for a slot holding a plain value.
    """

    filler_frame: FrameDefinition | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#fillerFrame",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#FrameDefinition",
        ).as_dict(),
    )
    """
    The frame every filler of the slot is itself described by, where a filler is a whole with slots of its own, such as each place setting of a table.
    """

    has_mapping: SlotMapping | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#hasMapping",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#SlotMapping",
        ).as_dict(),
    )
    """
    Has Mapping
    """

    maximum_count: int | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#maximumCount",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#nonNegativeInteger",
        ).as_dict(),
    )
    """
    The most fillers the slot takes; unbounded where none is given.
    """

    minimum_count: int | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#minimumCount",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#nonNegativeInteger",
        ).as_dict(),
    )
    """
    The fewest fillers the slot needs before the action can be carried out: zero for a slot that may stay unfilled.
    """

    slot_key: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#slotKey",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    The name of the slot, unique within its frame.
    """

    stands_for_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#standsForParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    The quantity of the action the slot stands for: what fills the slot is that quantity's value.
    """

    stands_for_role: action_description_core.RoleSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#standsForRole",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#RoleSpecification",
        ).as_dict(),
    )
    """
    The role of the action the slot stands for: what fills the slot fills that role.
    """


@dataclass(eq=False, kw_only=True)
class SlotMapping(DescriptionEntity):
    """
    Finite forward predicate path from the source action description.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#SlotMapping",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Description",
            ),
            restrictions=(),
            definition=None,
        )

    requires_capability: list[action_description_core.CapabilityRequirement] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#requiresCapability",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#CapabilityRequirement",
        ).as_dict(),
    )
    """
    Abstract capability required by a description. This relation states a requirement, not satisfaction, provider availability or execution readiness. Specialized properties retain the kind of requiring description.
    """

    has_path_step: list[PathStep] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#hasPathStep",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#PathStep",
        ).as_dict(),
    )
    """
    Has Path Step
    """


@dataclass(eq=False, kw_only=True)
class SlotOverride(DescriptionEntity):
    """
    What a frame changes of a slot it takes over from its parent frame: another typical filler, another assumed value, or nothing assumed.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#SlotOverride",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Description",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#overridesSlot",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/frame-perspective.owl#SlotDefinition"
                    ),
                ),
            ),
            definition=None,
        )

    requires_capability: list[action_description_core.CapabilityRequirement] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#requiresCapability",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#CapabilityRequirement",
        ).as_dict(),
    )
    """
    Abstract capability required by a description. This relation states a requirement, not satisfaction, provider availability or execution readiness. Specialized properties retain the kind of requiring description.
    """

    override_reason: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#overrideReason",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Why the frame changes the slot, in words: what makes another filler fit, or why nothing is assumed.
    """

    overrides_slot: list[SlotDefinition] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#overridesSlot",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/frame-perspective.owl#SlotDefinition",
        ).as_dict(),
    )
    """
    The slot of the parent frame an override changes.
    """

    replacement_entity: list[
        DescriptionEntity | ConceptReference | ExternalIndividual
    ] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#replacementEntity",
            functional=False,
            linked_range_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Entity",
        ).as_dict(),
    )
    """
    What is assumed to fill the overridden slot in this frame, in place of what the parent frame assumes: a typical filler for the narrower kind of action.
    """

    replacement_literal: list[str] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#replacementLiteral",
            functional=False,
        ).as_dict(),
    )
    """
    The plain value assumed for the overridden slot in this frame, in place of what the parent frame assumes.
    """

    suppress_default: bool | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/frame-perspective.owl#suppressDefault",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#boolean",
        ).as_dict(),
    )
    """
    Whether nothing is assumed for the overridden slot in this frame, although the parent frame assumes something.
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class ConformsToSpecificationProperty(ObjectPropertyDescriptor):
    """
    The specification the frame view was made by.
    """


@dataclass(kw_only=True, eq=False)
class DerivedFromRecordProperty(ObjectPropertyDescriptor):
    """
    The version of the knowledge record the frame view was made from.
    """


@dataclass(kw_only=True, eq=False)
class FillerConditionProperty(ObjectPropertyDescriptor):
    """
    A condition the fillers of the frame's slots have to meet together, such as one container having room for what another holds.
    """


@dataclass(kw_only=True, eq=False)
class FillerFrameProperty(ObjectPropertyDescriptor):
    """
    The frame every filler of the slot is itself described by, where a filler is a whole with slots of its own, such as each place setting of a table.
    """


@dataclass(kw_only=True, eq=False)
class FillsSlotProperty(ObjectPropertyDescriptor):
    """
    Fills Slot
    """


@dataclass(kw_only=True, eq=False)
class FrameDefinitionProperty(ObjectPropertyDescriptor):
    """
    Frame Definition
    """


@dataclass(kw_only=True, eq=False)
class HasMappingProperty(ObjectPropertyDescriptor):
    """
    Has Mapping
    """


@dataclass(kw_only=True, eq=False)
class HasOverrideProperty(ObjectPropertyDescriptor):
    """
    A change the frame makes to a slot it takes over from its parent frame.
    """


@dataclass(kw_only=True, eq=False)
class HasPathStepProperty(ObjectPropertyDescriptor):
    """
    Has Path Step
    """


@dataclass(kw_only=True, eq=False)
class HasSlotProperty(ObjectPropertyDescriptor):
    """
    A slot of the frame.
    """


@dataclass(kw_only=True, eq=False)
class HasSlotValueProperty(ObjectPropertyDescriptor):
    """
    Has Slot Value
    """


@dataclass(kw_only=True, eq=False)
class IncludesClaimProperty(ObjectPropertyDescriptor):
    """
    A claim of the source record that the frame view shows.
    """


@dataclass(kw_only=True, eq=False)
class OverridesSlotProperty(ObjectPropertyDescriptor):
    """
    The slot of the parent frame an override changes.
    """


@dataclass(kw_only=True, eq=False)
class ParentFrameProperty(ObjectPropertyDescriptor):
    """
    The more general frame this frame is a special case of and takes its slots over from.
    """


@dataclass(kw_only=True, eq=False)
class ProjectedFrameProperty(ObjectPropertyDescriptor):
    """
    Projected Frame
    """


@dataclass(kw_only=True, eq=False)
class SourceClaimProperty(ObjectPropertyDescriptor):
    """
    Source Claim
    """


@dataclass(kw_only=True, eq=False)
class StandsForParameterProperty(ObjectPropertyDescriptor):
    """
    The quantity of the action the slot stands for: what fills the slot is that quantity's value.
    """


@dataclass(kw_only=True, eq=False)
class StandsForRoleProperty(ObjectPropertyDescriptor):
    """
    The role of the action the slot stands for: what fills the slot fills that role.
    """


# %% descriptor attachments

FrameProjectionSpecification.requires_capability = (
    action_description_core.RequiresCapabilityProperty(
        domain=FrameProjectionSpecification, field_name="requires_capability"
    )
)
PathStep.requires_capability = action_description_core.RequiresCapabilityProperty(
    domain=PathStep, field_name="requires_capability"
)
SlotMapping.requires_capability = action_description_core.RequiresCapabilityProperty(
    domain=SlotMapping, field_name="requires_capability"
)
SlotOverride.requires_capability = action_description_core.RequiresCapabilityProperty(
    domain=SlotOverride, field_name="requires_capability"
)
FrameProjectionArtifact.conforms_to_specification = ConformsToSpecificationProperty(
    domain=FrameProjectionArtifact, field_name="conforms_to_specification"
)
FrameProjectionArtifact.derived_from_record = DerivedFromRecordProperty(
    domain=FrameProjectionArtifact, field_name="derived_from_record"
)
FrameDefinition.filler_condition = FillerConditionProperty(
    domain=FrameDefinition, field_name="filler_condition"
)
SlotDefinition.filler_frame = FillerFrameProperty(
    domain=SlotDefinition, field_name="filler_frame"
)
FrameSlotValue.fills_slot = FillsSlotProperty(
    domain=FrameSlotValue, field_name="fills_slot"
)
FrameProjectionSpecification.frame_definition = FrameDefinitionProperty(
    domain=FrameProjectionSpecification, field_name="frame_definition"
)
SlotDefinition.has_mapping = HasMappingProperty(
    domain=SlotDefinition, field_name="has_mapping"
)
FrameDefinition.has_override = HasOverrideProperty(
    domain=FrameDefinition, field_name="has_override"
)
SlotMapping.has_path_step = HasPathStepProperty(
    domain=SlotMapping, field_name="has_path_step"
)
FrameDefinition.has_slot = HasSlotProperty(
    domain=FrameDefinition, field_name="has_slot"
)
FrameProjectionArtifact.has_slot_value = HasSlotValueProperty(
    domain=FrameProjectionArtifact, field_name="has_slot_value"
)
FrameProjectionArtifact.includes_claim = IncludesClaimProperty(
    domain=FrameProjectionArtifact, field_name="includes_claim"
)
SlotOverride.overrides_slot = OverridesSlotProperty(
    domain=SlotOverride, field_name="overrides_slot"
)
FrameDefinition.parent_frame = ParentFrameProperty(
    domain=FrameDefinition, field_name="parent_frame"
)
FrameProjectionArtifact.projected_frame = ProjectedFrameProperty(
    domain=FrameProjectionArtifact, field_name="projected_frame"
)
FrameSlotValue.source_claim = SourceClaimProperty(
    domain=FrameSlotValue, field_name="source_claim"
)
SlotDefinition.stands_for_parameter = StandsForParameterProperty(
    domain=SlotDefinition, field_name="stands_for_parameter"
)
SlotDefinition.stands_for_role = StandsForRoleProperty(
    domain=SlotDefinition, field_name="stands_for_role"
)
