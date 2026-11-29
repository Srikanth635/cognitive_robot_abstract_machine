"""
Image schemas after Johnson (1987) and Lakoff (1987): recurring patterns of bodily experience in space, such as a thing being in a container, resting on a support, touching another or moving along a path, which an action is understood through.

Generated from ``image-schemas.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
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
class ImageSchemaDescription(action_description_core.PerspectiveDescription):
    """
    Relational schematic perspective; geometric truth is externally grounded.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/image-schemas.owl#ImageSchemaDescription",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )

    at_phase: list[action_description_core.PhaseSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/image-schemas.owl#atPhase",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification",
        ).as_dict(),
    )
    """
    A phase of the action the schema holds in.
    """


@dataclass(eq=False, kw_only=True)
class ContactSchema(ImageSchemaDescription):
    """
    Two things touching each other; no force between them is implied.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/image-schemas.owl#ContactSchema",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/image-schemas.owl#firstContactEntity",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/image-schemas.owl#secondContactEntity",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
            ),
            definition=None,
        )

    first_contact_entity: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/image-schemas.owl#firstContactEntity",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    One of the two things touching each other.
    """

    second_contact_entity: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/image-schemas.owl#secondContactEntity",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    The other of the two things touching each other.
    """


@dataclass(eq=False, kw_only=True)
class ContainmentSchema(ImageSchemaDescription):
    """
    A thing being inside another: a content within the boundary of a container.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/image-schemas.owl#ContainmentSchema",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/image-schemas.owl#container",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/image-schemas.owl#content",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
            ),
            definition=None,
        )

    container: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/image-schemas.owl#container",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    What holds the content within its boundary.
    """

    content: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/image-schemas.owl#content",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    What is held within the container.
    """


@dataclass(eq=False, kw_only=True)
class PathElement(action_description_core.ActionComponent):
    """
    Ordered symbolic location specification, not a measured pose.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/image-schemas.owl#PathElement",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/image-schemas.owl#location",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/image-schemas.owl#position",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://www.w3.org/2001/XMLSchema#positiveInteger"
                    ),
                ),
            ),
            definition=None,
        )

    location: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/image-schemas.owl#location",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    The place the theme passes: a thing, or a part of one such as its rim.
    """

    position: int | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/image-schemas.owl#position",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#positiveInteger",
        ).as_dict(),
    )
    """
    The place's rank along the path, counted from one at the source.
    """


@dataclass(eq=False, kw_only=True)
class SourcePathGoalSchema(ImageSchemaDescription):
    """
    A thing moving from where it starts, by the places it passes in order, to where it ends up.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/image-schemas.owl#SourcePathGoalSchema",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/image-schemas.owl#goal",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/image-schemas.owl#source",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/image-schemas.owl#theme",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
            ),
            definition=None,
        )

    goal: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/image-schemas.owl#goal",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    Where the theme ends up.
    """

    has_path_element: list[PathElement] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/image-schemas.owl#hasPathElement",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/image-schemas.owl#PathElement",
        ).as_dict(),
    )
    """
    A place the theme passes on its way, in the order of the places' positions.
    """

    source: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/image-schemas.owl#source",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    Where the theme starts from.
    """

    theme: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/image-schemas.owl#theme",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    What moves along the path.
    """


@dataclass(eq=False, kw_only=True)
class SupportSchema(ImageSchemaDescription):
    """
    A thing resting on another that carries it; that it rests stably is not implied.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/image-schemas.owl#SupportSchema",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/image-schemas.owl#supported",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/image-schemas.owl#supporter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
            ),
            definition=None,
        )

    supported: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/image-schemas.owl#supported",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    What rests on the supporter and would fall without it.
    """

    supporter: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/image-schemas.owl#supporter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    What carries the supported thing from below.
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class AtPhaseProperty(ObjectPropertyDescriptor):
    """
    A phase of the action the schema holds in.
    """


@dataclass(kw_only=True, eq=False)
class ContainerProperty(ObjectPropertyDescriptor):
    """
    What holds the content within its boundary.
    """


@dataclass(kw_only=True, eq=False)
class ContentProperty(ObjectPropertyDescriptor):
    """
    What is held within the container.
    """


@dataclass(kw_only=True, eq=False)
class FirstContactEntityProperty(ObjectPropertyDescriptor):
    """
    One of the two things touching each other.
    """


@dataclass(kw_only=True, eq=False)
class GoalProperty(ObjectPropertyDescriptor):
    """
    Where the theme ends up.
    """


@dataclass(kw_only=True, eq=False)
class HasPathElementProperty(ObjectPropertyDescriptor):
    """
    A place the theme passes on its way, in the order of the places' positions.
    """


@dataclass(kw_only=True, eq=False)
class LocationProperty(ObjectPropertyDescriptor):
    """
    The place the theme passes: a thing, or a part of one such as its rim.
    """


@dataclass(kw_only=True, eq=False)
class SecondContactEntityProperty(ObjectPropertyDescriptor):
    """
    The other of the two things touching each other.
    """


@dataclass(kw_only=True, eq=False)
class SourceProperty(ObjectPropertyDescriptor):
    """
    Where the theme starts from.
    """


@dataclass(kw_only=True, eq=False)
class SupportedProperty(ObjectPropertyDescriptor):
    """
    What rests on the supporter and would fall without it.
    """


@dataclass(kw_only=True, eq=False)
class SupporterProperty(ObjectPropertyDescriptor):
    """
    What carries the supported thing from below.
    """


@dataclass(kw_only=True, eq=False)
class ThemeProperty(ObjectPropertyDescriptor):
    """
    What moves along the path.
    """


# %% descriptor attachments

ImageSchemaDescription.at_phase = AtPhaseProperty(
    domain=ImageSchemaDescription, field_name="at_phase"
)
ContainmentSchema.container = ContainerProperty(
    domain=ContainmentSchema, field_name="container"
)
ContainmentSchema.content = ContentProperty(
    domain=ContainmentSchema, field_name="content"
)
ContactSchema.first_contact_entity = FirstContactEntityProperty(
    domain=ContactSchema, field_name="first_contact_entity"
)
SourcePathGoalSchema.goal = GoalProperty(domain=SourcePathGoalSchema, field_name="goal")
SourcePathGoalSchema.has_path_element = HasPathElementProperty(
    domain=SourcePathGoalSchema, field_name="has_path_element"
)
PathElement.location = LocationProperty(domain=PathElement, field_name="location")
ContactSchema.second_contact_entity = SecondContactEntityProperty(
    domain=ContactSchema, field_name="second_contact_entity"
)
SourcePathGoalSchema.source = SourceProperty(
    domain=SourcePathGoalSchema, field_name="source"
)
SupportSchema.supported = SupportedProperty(
    domain=SupportSchema, field_name="supported"
)
SupportSchema.supporter = SupporterProperty(
    domain=SupportSchema, field_name="supporter"
)
SourcePathGoalSchema.theme = ThemeProperty(
    domain=SourcePathGoalSchema, field_name="theme"
)
