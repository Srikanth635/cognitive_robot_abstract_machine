"""
Deciding which entities belong to an OWL class expression, reading a description as a
closed world: a value that is absent counts as false.

A negative condition is computed as the entities a positive query did not return:
negation as failure over the fragments of one description.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from operator import attrgetter

from krrood.entity_query_language.factories import (
    an,
    entity,
    flat_variable,
    in_,
    variable,
)
from rdflib import XSD
from typing_extensions import Any, Sequence

from llm_reasoner.ontology.acceptance.exceptions import UnsupportedClassExpression
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary
from llm_reasoner.ontology.vocabulary.terms import (
    ClassExpression,
    ComplementOf,
    ConceptReference,
    DescriptionEntity,
    EnumeratedClass,
    IntersectionOf,
    NamedClass,
    PropertyRestriction,
    PropertyTerm,
    Quantifier,
    TermName,
    UnionOf,
)


# %% entities sharing one attribute
@dataclass(frozen=True, kw_only=True)
class PropertyHolders:
    """
    Entities of one type that have an attribute for one property.
    """

    entity_type: type
    """
    The type of the entities.
    """

    functional: bool
    """
    Whether the attribute holds one value.
    """

    entities: list[Any]
    """
    The entities.
    """


# %% membership
@dataclass(kw_only=True)
class ClosedWorldMembership:
    """
    Decides which of some entities belong to a class expression.
    """

    vocabulary: Vocabulary
    """
    The generated vocabulary the expressions' IRIs are looked up in.
    """

    def members(
        self,
        *,
        expression: ClassExpression,
        entities: Sequence[Any],
        reached_through: PropertyTerm | None = None,
    ) -> list[Any]:
        """
        :param expression: A class expression.
        :param entities: The entities asked about.
        :param reached_through: The property the entities are values of, if any, whose
            range places a concept of the description's own.
        :return: The given entities that belong to the class expression, in their order.
        :raises UnsupportedClassExpression: For an expression of an unknown kind.
        """
        if isinstance(expression, NamedClass):
            return self.instances(
                expression=expression,
                entities=entities,
                reached_through=reached_through,
            )
        if isinstance(expression, EnumeratedClass):
            return [
                candidate
                for candidate in entities
                if isinstance(candidate, StrEnum)
                and candidate.value in expression.members
            ]
        if isinstance(expression, IntersectionOf):
            remaining = list(entities)
            for operand in expression.operands:
                remaining = self.members(
                    expression=operand,
                    entities=remaining,
                    reached_through=reached_through,
                )
            return remaining
        if isinstance(expression, UnionOf):
            belonging = {
                id(member)
                for operand in expression.operands
                for member in self.members(
                    expression=operand,
                    entities=entities,
                    reached_through=reached_through,
                )
            }
            return [candidate for candidate in entities if id(candidate) in belonging]
        if isinstance(expression, ComplementOf):
            return self._others(
                entities=entities,
                excluded=self.members(
                    expression=expression.operand,
                    entities=entities,
                    reached_through=reached_through,
                ),
            )
        if isinstance(expression, PropertyRestriction):
            return self.entities_meeting(restriction=expression, entities=entities)
        raise UnsupportedClassExpression(expression=expression)

    def instances(
        self,
        *,
        expression: NamedClass,
        entities: Sequence[Any],
        reached_through: PropertyTerm | None = None,
    ) -> list[Any]:
        """
        :param expression: A named class or a datatype.
        :param entities: The entities asked about.
        :param reached_through: The property the entities are values of, if any.
        :return: The given entities that are instances of the class, or meet its
            definition when it is defined. A concept belongs to a class of a linked
            ontology its class specialises; every other entity belongs to one; every
            present value belongs to a datatype.
        """
        if expression.iri.startswith(str(XSD)):
            return [candidate for candidate in entities if candidate is not None]
        definition = self.vocabulary.definition_named(iri=expression.iri)
        if definition is None:
            return [
                candidate
                for candidate in entities
                if not isinstance(candidate, ConceptReference)
                or self.is_subsumed(
                    concept=candidate,
                    general_iri=expression.iri,
                    reached_through=reached_through,
                )
            ]
        typed = [
            candidate for candidate in entities if isinstance(candidate, definition)
        ]
        if (
            not issubclass(definition, DescriptionEntity)
            or definition.term.definition is None
        ):
            return typed
        classified = self.members(
            expression=definition.term.definition,
            entities=self._others(entities=entities, excluded=typed),
        )
        return self._others(
            entities=entities,
            excluded=self._others(entities=entities, excluded=[*typed, *classified]),
        )

    def is_subsumed(
        self,
        *,
        concept: ConceptReference,
        general_iri: str,
        reached_through: PropertyTerm | None,
    ) -> bool:
        """
        :param concept: A concept, named by its class.
        :param general_iri: The IRI of a class.
        :param reached_through: The property the concept is a value of, if any.
        :return: Whether the concept's class specialises the class. A class the
            hierarchy lacks, such as a concept of the description's own, specialises
            only itself and the range of the property it is a value of.
        """
        hierarchy = self.vocabulary.hierarchy
        if hierarchy.is_subclass(specific=concept.iri, general=general_iri):
            return True
        return (
            not hierarchy.declares(iri=concept.iri)
            and reached_through is not None
            and bool(reached_through.linked_range_iri)
            and hierarchy.is_subclass(
                specific=reached_through.linked_range_iri, general=general_iri
            )
        )

    # %% property restrictions
    def entities_meeting(
        self, *, restriction: PropertyRestriction, entities: Sequence[Any]
    ) -> list[Any]:
        """
        :param restriction: A property restriction.
        :param entities: The entities asked about.
        :return: The given entities meeting the restriction.
        """
        property_iri = restriction.property_iri
        if restriction.quantifier == Quantifier.VALUE:
            return self.entities_having_any(
                property_iri=property_iri,
                entities=entities,
                accepted_values=[
                    self.vocabulary.python_value(stated=restriction.value)
                ],
            )
        values = [
            value
            for holder in entities
            for value in self.vocabulary.property_values(
                entity=holder, property_iri=property_iri
            )
        ]
        qualifying = (
            values
            if restriction.filler is None
            else self.members(
                expression=restriction.filler,
                entities=values,
                reached_through=self.vocabulary.property_term(
                    entities=entities, property_iri=property_iri
                ),
            )
        )
        if restriction.quantifier == Quantifier.SOME:
            return self.entities_having_any(
                property_iri=property_iri, entities=entities, accepted_values=qualifying
            )
        if restriction.quantifier == Quantifier.ONLY:
            return self._others(
                entities=entities,
                excluded=self.entities_having_any(
                    property_iri=property_iri,
                    entities=entities,
                    accepted_values=self._others(entities=values, excluded=qualifying),
                ),
            )
        return self.entities_meeting_cardinality(
            restriction=restriction, entities=entities, qualifying=qualifying
        )

    def entities_meeting_cardinality(
        self,
        *,
        restriction: PropertyRestriction,
        entities: Sequence[Any],
        qualifying: Sequence[Any],
    ) -> list[Any]:
        """
        :param restriction: A cardinality restriction.
        :param entities: The entities asked about.
        :param qualifying: The values that belong to the restriction's filler.
        :return: The given entities whose number of qualifying values the restriction
            allows.
        """
        qualifying_ids = {id(value) for value in qualifying}
        accepted = []
        for holder in entities:
            count = sum(
                id(value) in qualifying_ids
                for value in self.vocabulary.property_values(
                    entity=holder, property_iri=restriction.property_iri
                )
            )
            allowed = {
                Quantifier.MINIMUM: count >= restriction.cardinality,
                Quantifier.MAXIMUM: count <= restriction.cardinality,
                Quantifier.EXACTLY: count == restriction.cardinality,
            }
            if allowed[restriction.quantifier]:
                accepted.append(holder)
        return accepted

    def entities_having_any(
        self,
        *,
        property_iri: str,
        entities: Sequence[Any],
        accepted_values: Sequence[Any],
    ) -> list[Any]:
        """
        :param property_iri: The IRI of a property.
        :param entities: The entities asked about.
        :param accepted_values: The values looked for.
        :return: The given entities having at least one of the accepted values for the
            property.
        """
        if not accepted_values:
            return []
        name = TermName(iri=property_iri).python_attribute_name
        found_ids: set[int] = set()
        for holders in self.property_holders(
            property_iri=property_iri, entities=entities
        ):
            subject = variable(holders.entity_type, domain=holders.entities)
            value = attrgetter(name)(subject)
            candidate = value if holders.functional else flat_variable(value)
            query = an(entity(subject).where(in_(candidate, list(accepted_values))))
            found_ids |= {id(found) for found in query.evaluate()}
        return [holder for holder in entities if id(holder) in found_ids]

    def property_holders(
        self, *, property_iri: str, entities: Sequence[Any]
    ) -> list[PropertyHolders]:
        """
        :param property_iri: The IRI of a property.
        :param entities: The entities asked about.
        :return: The entities that have an attribute for the property, grouped by type
            and by whether the attribute holds one value.
        """
        grouped: dict[tuple[type, bool], list[Any]] = {}
        for holder in entities:
            functional = self.vocabulary.is_functional(
                entity=holder, property_iri=property_iri
            )
            if functional is not None:
                grouped.setdefault((type(holder), functional), []).append(holder)
        return [
            PropertyHolders(
                entity_type=entity_type, functional=functional, entities=held
            )
            for (entity_type, functional), held in grouped.items()
        ]

    # %% helpers
    @staticmethod
    def _others(*, entities: Sequence[Any], excluded: Sequence[Any]) -> list[Any]:
        """
        :param entities: Some entities.
        :param excluded: The entities to leave out, told apart by identity.
        :return: The entities that are not among the excluded ones, in their order.
        """
        excluded_ids = {id(left_out) for left_out in excluded}
        return [
            candidate for candidate in entities if id(candidate) not in excluded_ids
        ]
