"""
The acceptance rules derived from the ontologies themselves: every fragment meets the
restrictions of its classes, read closed-world, and holds values its properties allow.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from operator import attrgetter

from krrood.class_diagrams.class_diagram import WrappedClass
from krrood.class_diagrams.wrapped_field import WrappedField
from typing_extensions import Any, Sequence

from llm_reasoner.ontology.acceptance.restrictions import ClosedWorldMembership
from llm_reasoner.ontology.acceptance.rules import AcceptanceRule, Violation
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


# %% rule names
class DerivedRule(StrEnum):
    """
    The acceptance rules derived from the ontologies.
    """

    RANGES_HOLD = "ranges_hold"
    """
    Every value a fragment holds is of the type its property's range allows. A language
    model links fragments by identifier, so nothing but this check stops it from
    linking a field to a fragment of the wrong kind.
    """

    SHAPES_HOLD = "shapes_hold"
    """
    Every fragment meets the structural rules the SHACL shapes beside the ontologies
    state, such as the transitions of a structure connecting all its phases: rules
    relating several fragments, which no restriction on one class expresses.
    """

    RESTRICTIONS_HOLD = "restrictions_hold"
    """
    Every fragment meets the restrictions its classes state, including the classes its
    values classify it into, and what is absent counts as false. Read open-world, a
    phase without a terminating event would merely be underspecified.
    """


# %% violations
@dataclass(frozen=True, kw_only=True)
class RestrictionViolation(Violation):
    """
    A fragment failing one restriction of one of its classes.
    """

    owner: type[DescriptionEntity]
    """
    The class stating the restriction.
    """

    expression: ClassExpression
    """
    The restriction the fragment fails.
    """


@dataclass(frozen=True, kw_only=True)
class RangeViolation(Violation):
    """
    A fragment holding a value of a type its field's property does not allow.
    """

    field_name: str
    """
    The field holding the value.
    """


# %% class expressions in words
@dataclass(kw_only=True)
class ClassExpressionWording:
    """
    Words a class expression, naming properties by their field names.
    """

    vocabulary: Vocabulary
    """
    The generated vocabulary the expressions' classes are named by.
    """

    def describe(
        self, *, expression: ClassExpression, explains_definitions: bool = True
    ) -> str:
        """
        :param expression: A class expression.
        :param explains_definitions: Whether a defined class is followed by its
            definition, which says what a fragment must state to belong to it.
            Definitions inside a definition are not explained again.
        :return: The class expression in words.
        """
        if isinstance(expression, NamedClass):
            return self.describe_named_class(
                named_class=expression, explains_definitions=explains_definitions
            )
        if isinstance(expression, EnumeratedClass):
            return "one of " + ", ".join(
                TermName(iri=member).local_name for member in expression.members
            )
        if isinstance(expression, IntersectionOf):
            return " and ".join(
                self._bracketed(operand=operand, explains=explains_definitions)
                for operand in expression.operands
            )
        if isinstance(expression, UnionOf):
            return " or ".join(
                self._bracketed(operand=operand, explains=explains_definitions)
                for operand in expression.operands
            )
        if isinstance(expression, ComplementOf):
            operand = self._bracketed(
                operand=expression.operand, explains=explains_definitions
            )
            return f"not {operand}"
        return self.describe_restriction(
            restriction=expression, explains_definitions=explains_definitions
        )

    def describe_named_class(
        self, *, named_class: NamedClass, explains_definitions: bool
    ) -> str:
        """
        :param named_class: A named class.
        :param explains_definitions: Whether a defined class is followed by its
            definition.
        :return: The name the class is written by, followed by its definition in words
            when it has one and definitions are explained.
        """
        generated = self.vocabulary.definition_named(iri=named_class.iri)
        if not (
            isinstance(generated, type) and issubclass(generated, DescriptionEntity)
        ):
            return TermName(iri=named_class.iri).local_name
        name = self.vocabulary.written_name(python_type=generated)
        definition = generated.term.definition
        if not explains_definitions or definition is None:
            return name
        explained = self.describe(expression=definition, explains_definitions=False)
        return f"{name}, that is: {explained}"

    def describe_restriction(
        self, *, restriction: PropertyRestriction, explains_definitions: bool
    ) -> str:
        """
        :param restriction: A property restriction.
        :param explains_definitions: Whether a defined class is followed by its
            definition.
        :return: The restriction in words.
        """
        name = TermName(iri=restriction.property_iri).python_attribute_name
        filler = (
            "anything"
            if restriction.filler is None
            else self.describe(
                expression=restriction.filler,
                explains_definitions=explains_definitions,
            )
        )
        if restriction.quantifier == Quantifier.SOME:
            return f"{name} has a {filler}"
        if restriction.quantifier == Quantifier.ONLY and isinstance(
            restriction.filler, NamedClass
        ):
            return f"every {name} is {filler}"
        if restriction.quantifier == Quantifier.ONLY:
            return f"every {name} meets: {filler}"
        if restriction.quantifier == Quantifier.VALUE:
            value = restriction.value
            stated = TermName(iri=value).local_name if isinstance(value, str) else value
            return f"{name} is {stated}"
        return f"{name} has {restriction.quantifier} {restriction.cardinality} {filler}"

    def _bracketed(self, *, operand: ClassExpression, explains: bool) -> str:
        """
        :param operand: An operand of a class expression.
        :param explains: Whether a defined class is followed by its definition.
        :return: The operand in words, in brackets.
        """
        described = self.describe(expression=operand, explains_definitions=explains)
        return f"({described})"


# %% restrictions
@dataclass(kw_only=True)
class RestrictionsHold(AcceptanceRule):
    """
    Checks every fragment against the restrictions and definitions of its classes.
    """

    membership: ClosedWorldMembership
    """
    Decides which fragments meet a restriction.
    """

    @property
    def name(self) -> StrEnum:
        return DerivedRule.RESTRICTIONS_HOLD

    def fragments_by_owner(
        self, *, fragments: Sequence[DescriptionEntity]
    ) -> dict[type[DescriptionEntity], list[DescriptionEntity]]:
        """
        :param fragments: The fragments of one description.
        :return: Every class whose restrictions apply, with the fragments they apply to:
            the classes a fragment instantiates and the defined classes its values
            classify it into.
        """
        owned: dict[type[DescriptionEntity], list[DescriptionEntity]] = {}
        for fragment in fragments:
            for owner in type(fragment).__mro__:
                if (
                    owner is not DescriptionEntity
                    and issubclass(owner, DescriptionEntity)
                    and "term" in vars(owner)
                ):
                    owned.setdefault(owner, []).append(fragment)
        for defined in self.membership.vocabulary.defined_classes:
            unclassified = [
                fragment for fragment in fragments if not isinstance(fragment, defined)
            ]
            for fragment in self.membership.members(
                expression=defined.term.definition, entities=unclassified
            ):
                owned.setdefault(defined, []).append(fragment)
        return owned

    def violations(self, *, fragments: Sequence[DescriptionEntity]) -> list[Violation]:
        wording = ClassExpressionWording(vocabulary=self.membership.vocabulary)
        violations: list[Violation] = []
        for owner, owned in self.fragments_by_owner(fragments=fragments).items():
            expressions = list(owner.term.restrictions)
            if owner.term.definition is not None:
                expressions.append(owner.term.definition)
            for expression in expressions:
                meeting = {
                    id(member)
                    for member in self.membership.members(
                        expression=expression, entities=owned
                    )
                }
                required = wording.describe(expression=expression)
                violations.extend(
                    RestrictionViolation(
                        rule=self.name,
                        fragment=fragment,
                        reason=f"{owner.__name__} requires: {required}",
                        owner=owner,
                        expression=expression,
                    )
                    for fragment in owned
                    if id(fragment) not in meeting
                )
        return violations


# %% ranges
@dataclass(kw_only=True)
class RangesHold(AcceptanceRule):
    """
    Checks every value of every fragment against the type its field allows.
    """

    membership: ClosedWorldMembership
    """
    Decides whether a concept lies within the class a property ranges over.
    """

    @property
    def name(self) -> StrEnum:
        return DerivedRule.RANGES_HOLD

    def violations(self, *, fragments: Sequence[DescriptionEntity]) -> list[Violation]:
        return [
            violation
            for fragment in fragments
            for wrapped in WrappedClass(clazz=type(fragment)).fields
            for violation in self.field_violations(fragment=fragment, wrapped=wrapped)
        ]

    def field_violations(
        self, *, fragment: DescriptionEntity, wrapped: WrappedField
    ) -> list[RangeViolation]:
        """
        :param fragment: A fragment of a description.
        :param wrapped: One of its fields.
        :return: A violation for each value of the field that is not of the type the
            field allows, or is a concept outside the class its property ranges over.
        """
        name = wrapped.field.name
        term = PropertyTerm.of_field(clazz=type(fragment), field_name=name)
        if term is None:
            return []
        value = attrgetter(name)(fragment)
        allowed = self.membership.vocabulary.field_value_type(
            owner=type(fragment), name=name, annotated=wrapped.type_endpoint
        )
        return [
            RangeViolation(
                rule=self.name, fragment=fragment, reason=reason, field_name=name
            )
            for held in (value if isinstance(value, list) else [value])
            if held is not None
            for reason in [
                self.reason_out_of_range(
                    field_name=name, held=held, allowed=allowed, term=term
                )
            ]
            if reason is not None
        ]

    def reason_out_of_range(
        self, *, field_name: str, held: Any, allowed: type, term: PropertyTerm
    ) -> str | None:
        """
        :param field_name: The name of the field holding the value.
        :param held: The value.
        :param allowed: The type the field allows.
        :param term: The property the field stands for.
        :return: Why the value lies outside its field's range: it is not of the allowed
            type, an integer counting as a floating-point number, or is a concept
            outside the class its property ranges over; ``None`` when it lies within.
        """
        counts_as_float = (
            allowed is float and isinstance(held, int) and not isinstance(held, bool)
        )
        if not (counts_as_float or isinstance(held, allowed)):
            return (
                f"{field_name} holds a {type(held).__name__}, not a {allowed.__name__}"
            )
        if (
            isinstance(held, ConceptReference)
            and term.linked_range_iri
            and not self.membership.is_subsumed(
                concept=held, general_iri=term.linked_range_iri, reached_through=term
            )
        ):
            return (
                f"{field_name} holds an instance of "
                f"{TermName(iri=held.iri).local_name}, not of "
                f"{TermName(iri=term.linked_range_iri).local_name}"
            )
        return None
