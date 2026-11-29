"""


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


@dataclass(eq=False, kw_only=True)
class ContactSchema(ImageSchemaDescription):
    """
    Contact pattern without inferred force.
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
    First Contact Entity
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
    Second Contact Entity
    """


@dataclass(eq=False, kw_only=True)
class ContainmentSchema(ImageSchemaDescription):
    """
    Content/container pattern.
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
    Container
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
    Content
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
    Location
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
    Position
    """


@dataclass(eq=False, kw_only=True)
class SourcePathGoalSchema(ImageSchemaDescription):
    """
    Theme moving from source through ordered path elements to goal.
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
    Goal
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
    Has Path Element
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
    Source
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
    Theme
    """


@dataclass(eq=False, kw_only=True)
class SupportSchema(ImageSchemaDescription):
    """
    Support/supportee pattern without inferred physical stability.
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
    Supported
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
    Supporter
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class ContainerProperty(ObjectPropertyDescriptor):
    """
    Container
    """


@dataclass(kw_only=True, eq=False)
class ContentProperty(ObjectPropertyDescriptor):
    """
    Content
    """


@dataclass(kw_only=True, eq=False)
class FirstContactEntityProperty(ObjectPropertyDescriptor):
    """
    First Contact Entity
    """


@dataclass(kw_only=True, eq=False)
class GoalProperty(ObjectPropertyDescriptor):
    """
    Goal
    """


@dataclass(kw_only=True, eq=False)
class HasPathElementProperty(ObjectPropertyDescriptor):
    """
    Has Path Element
    """


@dataclass(kw_only=True, eq=False)
class LocationProperty(ObjectPropertyDescriptor):
    """
    Location
    """


@dataclass(kw_only=True, eq=False)
class SecondContactEntityProperty(ObjectPropertyDescriptor):
    """
    Second Contact Entity
    """


@dataclass(kw_only=True, eq=False)
class SourceProperty(ObjectPropertyDescriptor):
    """
    Source
    """


@dataclass(kw_only=True, eq=False)
class SupportedProperty(ObjectPropertyDescriptor):
    """
    Supported
    """


@dataclass(kw_only=True, eq=False)
class SupporterProperty(ObjectPropertyDescriptor):
    """
    Supporter
    """


@dataclass(kw_only=True, eq=False)
class ThemeProperty(ObjectPropertyDescriptor):
    """
    Theme
    """


# %% descriptor attachments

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
