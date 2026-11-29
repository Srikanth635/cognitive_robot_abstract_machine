"""
Classes written as the generated vocabulary writes them, each named for the pattern of
properties it exercises.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.properties import ObjectPropertyDescriptor
from llm_reasoner.ontology.vocabulary.terms import (
    ClassTerm,
    DescriptionEntity,
    PropertyTerm,
)


# %% a property with a sub-property, and a symmetric property
@dataclass(eq=False, kw_only=True)
class EntityWithPartsAndNeighbours(DescriptionEntity):
    """
    An entity with a general property, a property specialising it, and a symmetric one.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(iri="http://example.org/mimic#EntityWithPartsAndNeighbours")

    has_part: list[EntityWithPartsAndNeighbours] = field(
        default_factory=list,
        metadata=PropertyTerm(iri="http://example.org/mimic#hasPart").as_dict(),
    )
    """
    The parts of the entity, of whatever sort.
    """

    has_component: list[EntityWithPartsAndNeighbours] = field(
        default_factory=list,
        metadata=PropertyTerm(iri="http://example.org/mimic#hasComponent").as_dict(),
    )
    """
    The parts the entity is built from, each of which is a part of it.
    """

    borders: list[EntityWithPartsAndNeighbours] = field(
        default_factory=list,
        metadata=PropertyTerm(iri="http://example.org/mimic#borders").as_dict(),
    )
    """
    The entities lying next to the entity, each of which it lies next to in turn.
    """

    partner: EntityWithPartsAndNeighbours | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://example.org/mimic#partner", functional=True
        ).as_dict(),
    )
    """
    The one entity paired with the entity, which is paired with it in turn.
    """


@dataclass(kw_only=True)
class HasPartProperty(ObjectPropertyDescriptor):
    """
    The property of having a part.
    """


@dataclass(kw_only=True)
class HasComponentProperty(HasPartProperty):
    """
    The property of having a component, which specialises having a part.
    """


@dataclass(kw_only=True)
class BordersProperty(ObjectPropertyDescriptor):
    """
    The symmetric property of lying next to something.
    """

    @classproperty
    def is_symmetric(cls) -> bool:
        return True


@dataclass(kw_only=True)
class PartnerProperty(BordersProperty):
    """
    The symmetric property of being paired with one thing.
    """


EntityWithPartsAndNeighbours.has_part = HasPartProperty(
    domain=EntityWithPartsAndNeighbours, field_name="has_part"
)
EntityWithPartsAndNeighbours.has_component = HasComponentProperty(
    domain=EntityWithPartsAndNeighbours, field_name="has_component"
)
EntityWithPartsAndNeighbours.borders = BordersProperty(
    domain=EntityWithPartsAndNeighbours, field_name="borders"
)
EntityWithPartsAndNeighbours.partner = PartnerProperty(
    domain=EntityWithPartsAndNeighbours, field_name="partner"
)


# %% a specialisation, which keeps the properties of what it specialises
@dataclass(eq=False, kw_only=True)
class EntityNarrowingItsParts(EntityWithPartsAndNeighbours):
    """
    An entity declaring nothing but what it inherits.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(iri="http://example.org/mimic#EntityNarrowingItsParts")
