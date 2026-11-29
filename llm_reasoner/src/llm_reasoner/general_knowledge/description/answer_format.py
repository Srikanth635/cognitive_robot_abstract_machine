"""
The format a language model states fragments in: the generated classes it may state,
each with the fields it may give, read from the generated vocabulary.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from enum import Enum, StrEnum
from functools import cached_property

from typing_extensions import Any

from llm_reasoner.attribute_docstrings import AttributeDocstrings
from llm_reasoner.general_knowledge.description.slices import ExtendedFields
from llm_reasoner.ontology.acceptance.derived import ClassExpressionWording
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary
from llm_reasoner.ontology.vocabulary.terms import (
    DescriptionEntity,
    ExternalIndividual,
    OpenValuePartition,
    PropertyRestriction,
    PropertyTerm,
)


# %% names
class FragmentKey(StrEnum):
    """
    The keys of a statement of fragments and of each fragment in it.
    """

    FRAGMENTS = "fragments"
    """
    The list of fragments stated.
    """

    IDENTIFIER = "id"
    """
    The name a fragment is referred to by.
    """

    TYPE = "type"
    """
    The class a fragment is of, by the name it is written by.
    """

    LABEL = "label"
    """
    The field every fragment has for a name in plain words.
    """


class FieldKind(StrEnum):
    """
    What a field of a fragment holds, as a model writes it.
    """

    FRAGMENT = "fragment"
    """
    The name of another fragment.
    """

    ENUMERATION = "enumeration"
    """
    The name of a member of a fixed list of options.
    """

    CONCEPT = "concept"
    """
    A term of a linked ontology, or a concept none of them has.
    """

    NUMBER = "number"
    """
    A number.
    """

    TRUTH_VALUE = "truth_value"
    """
    True or false.
    """

    TEXT = "text"
    """
    Free text.
    """

    @classmethod
    def literal_kind(cls, *, python_type: Any) -> FieldKind | None:
        """
        :param python_type: The type one value of a field is declared to hold.
        :return: The kind of a field holding plain values of that type; ``None`` for
            a type that is no plain value.
        """
        if python_type is bool:
            return cls.TRUTH_VALUE
        if python_type in (float, int):
            return cls.NUMBER
        if python_type is str:
            return cls.TEXT
        return None


class TypeKey(StrEnum):
    """
    The keys of a class as a model is told it.
    """

    NAME = "name"
    """
    The name the class is written by.
    """

    KIND_OF = "kind_of"
    """
    The classes told that the class is a kind of.
    """

    MEANING = "meaning"
    """
    What the ontologies say the class is.
    """

    REQUIRES = "requires"
    """
    What the ontologies require of every fragment of the class.
    """

    FIELDS = "fields"
    """
    The fields a fragment of the class may give.
    """


class FieldKey(StrEnum):
    """
    The keys of a field of a class as a model is told it.
    """

    NAME = "name"
    """
    The name of the field.
    """

    TAKES = "takes"
    """
    What one value of the field is.
    """

    MANY = "many"
    """
    Whether the field takes a list of values.
    """

    MEANING = "meaning"
    """
    What the ontologies say the field means.
    """


class MemberKey(StrEnum):
    """
    The keys of a member of an enumeration as a model is told it.
    """

    NAME = "name"
    """
    The name the member is written by.
    """

    MEANING = "meaning"
    """
    What the ontologies say the member means.
    """


# %% the format of a field and of a class
@dataclass(frozen=True, kw_only=True)
class FieldFormat:
    """
    One field a fragment of a class may give.
    """

    name: str
    """
    The name of the field.
    """

    meaning: str
    """
    What the ontologies say the field means.
    """

    kind: FieldKind
    """
    What the field holds.
    """

    holds_several: bool
    """
    Whether the field holds a list of values and not one.
    """

    value_type: Any
    """
    The type one value of the field is declared to hold.
    """

    accepted_classes: tuple[type[DescriptionEntity], ...] = ()
    """
    The classes whose fragments a field holding fragments may refer to.
    """

    options: tuple[Enum, ...] = ()
    """
    The members a field holding an enumeration may take.
    """

    def takes(self, *, vocabulary: Vocabulary) -> dict[str, Any]:
        """
        :param vocabulary: Names the classes a field may refer to.
        :return: What one value of the field is, as a model is told it.
        """
        if self.kind is FieldKind.FRAGMENT:
            return {
                self.kind: [
                    vocabulary.written_name(python_type=accepted)
                    for accepted in self.accepted_classes
                ]
            }
        if self.kind is FieldKind.ENUMERATION:
            return {self.kind: [option.name for option in self.options]}
        return {self.kind: True}


@dataclass(frozen=True, kw_only=True)
class TypeFormat:
    """
    One generated class a model may state fragments of.
    """

    python_type: type[DescriptionEntity]
    """
    The generated class.
    """

    written_name: str
    """
    The name the class is written by.
    """

    fields: tuple[FieldFormat, ...]
    """
    Every field a fragment of the class may give, inherited ones included.
    """

    def field_named(self, *, name: str) -> FieldFormat | None:
        """
        :param name: The name of a field.
        :return: The field of that name, ``None`` when the class has none.
        """
        return next((stated for stated in self.fields if stated.name == name), None)


# %% the format of a statement
@dataclass(kw_only=True)
class AnswerFormat:
    """
    What a statement of fragments may hold: fragments of the stated classes, referring
    to one another and to given fragments.
    """

    vocabulary: Vocabulary
    """
    The generated vocabulary the classes are read from.
    """

    stated_classes: tuple[type[DescriptionEntity], ...]
    """
    The generated classes a statement may hold fragments of.
    """

    given_classes: tuple[type[DescriptionEntity], ...]
    """
    The classes of the fragments a statement may refer to without stating them.
    """

    member_ontology_iris: tuple[str, ...]
    """
    The IRIs of the ontologies whose members of an open value partition are offered.
    """

    extended_fields: tuple[ExtendedFields, ...] = ()
    """
    The fields a statement may give given fragments, by the fragments' class.
    """

    left_out_fields: tuple[str, ...] = ()
    """
    The names of the fields left out of every class that does not require them.
    """

    @cached_property
    def types(self) -> dict[str, TypeFormat]:
        """
        The format of every stated class, by the name the class is written by.
        """
        formats = [
            self._type_format(python_type=stated) for stated in self.stated_classes
        ]
        return {stated.written_name: stated for stated in formats}

    @cached_property
    def extended_types(self) -> dict[str, TypeFormat]:
        """
        The format of every class whose given fragments a statement may extend, with
        the fields it may give them, by the name the class is written by.
        """
        formats = []
        for extended in self.extended_fields:
            whole = self._type_format(python_type=extended.fragment_class)
            formats.append(
                TypeFormat(
                    python_type=whole.python_type,
                    written_name=whole.written_name,
                    fields=tuple(
                        stated_field
                        for stated_field in whole.fields
                        if stated_field.name in extended.field_names
                    ),
                )
            )
        return {extended.written_name: extended for extended in formats}

    def extended_type_named(self, *, name: str) -> TypeFormat | None:
        """
        :param name: The name a class is written by.
        :return: The format given fragments of that class are extended in, ``None``
            for a class whose fragments are not extended.
        """
        return self.extended_types.get(name)

    def type_named(self, *, name: str) -> TypeFormat | None:
        """
        :param name: The name a class is written by.
        :return: The format of the stated class of that name, ``None`` for any other.
        """
        return self.types.get(name)

    def type_of(self, *, fragment: DescriptionEntity) -> TypeFormat | None:
        """
        :param fragment: A fragment.
        :return: The format of the fragment's class, ``None`` when it is not stated.
        """
        return self.type_named(
            name=self.vocabulary.written_name(python_type=type(fragment))
        )

    def referable_given_classes(self) -> list[type[DescriptionEntity]]:
        """
        :return: The given classes some field of a stated class may refer to, in the
            order they were given.
        """
        accepted = {
            accepted
            for stated in (*self.types.values(), *self.extended_types.values())
            for stated_field in stated.fields
            for accepted in stated_field.accepted_classes
        }
        extended = {stated.python_type for stated in self.extended_types.values()}
        return [
            given
            for given in self.given_classes
            if given in accepted or given in extended
        ]

    def described_types(self) -> list[dict[str, Any]]:
        """
        :return: Every stated class as a model is told it: its name, the stated
            classes it is a kind of, its meaning, what the ontologies require of it
            and its fields, in the order of the names.
        """
        wording = ClassExpressionWording(vocabulary=self.vocabulary)
        return [
            {
                TypeKey.NAME: stated.written_name,
                TypeKey.KIND_OF: [
                    self.vocabulary.written_name(python_type=general)
                    for general in stated.python_type.__mro__[1:]
                    if general in self.stated_classes
                ],
                TypeKey.MEANING: inspect.getdoc(stated.python_type) or "",
                TypeKey.REQUIRES: [
                    wording.describe(expression=required, explains_definitions=False)
                    for general in stated.python_type.__mro__
                    if isinstance(general, type)
                    and issubclass(general, DescriptionEntity)
                    and general is not DescriptionEntity
                    for required in general.term.restrictions
                ],
                TypeKey.FIELDS: self._described_fields(stated=stated),
            }
            for _, stated in sorted(self.types.items())
        ]

    def described_extensions(self) -> list[dict[str, Any]]:
        """
        :return: Every class whose given fragments a statement may extend, as a model
            is told it: its name and the fields it may give, in the order of the names.
        """
        return [
            {
                TypeKey.NAME: extended.written_name,
                TypeKey.FIELDS: self._described_fields(stated=extended),
            }
            for _, extended in sorted(self.extended_types.items())
        ]

    def described_members(self) -> dict[str, list[dict[str, Any]]]:
        """
        :return: The members every enumeration a field takes offers, by the name of
            the enumeration, each with its name, its meaning and the members of other
            enumerations the ontologies tie it to, such as a relation's arguments.
        """
        offered: dict[type[Enum], dict[Enum, None]] = {}
        for stated in (*self.types.values(), *self.extended_types.values()):
            for stated_field in stated.fields:
                if stated_field.kind is FieldKind.ENUMERATION:
                    offered.setdefault(stated_field.value_type, {}).update(
                        dict.fromkeys(stated_field.options)
                    )
        return {
            enumeration.__name__: [
                self._described_member(member=member) for member in members
            ]
            for enumeration, members in sorted(
                offered.items(), key=lambda entry: entry[0].__name__
            )
        }

    def _described_fields(self, *, stated: TypeFormat) -> list[dict[str, Any]]:
        """
        :param stated: The format of a class.
        :return: The fields of the format as a model is told them.
        """
        return [
            {
                FieldKey.NAME: stated_field.name,
                FieldKey.TAKES: stated_field.takes(vocabulary=self.vocabulary),
                FieldKey.MANY: stated_field.holds_several,
                FieldKey.MEANING: stated_field.meaning,
            }
            for stated_field in stated.fields
        ]

    @staticmethod
    def _described_member(*, member: Enum) -> dict[str, Any]:
        """
        :param member: A member of an enumeration.
        :return: The member as a model is told it: its name, its meaning, and under
            the name of each property of its enumeration that gives members of an
            enumeration, the names of those members.
        """
        described: dict[str, Any] = {
            MemberKey.NAME: member.name,
            MemberKey.MEANING: AttributeDocstrings(described_class=type(member))
            .by_member_name()
            .get(member.name, ""),
        }
        for name, declared in vars(type(member)).items():
            if not isinstance(declared, property) or name in vars(OpenValuePartition):
                continue
            held = declared.fget(member)
            tied = held if isinstance(held, tuple) else (held,)
            if tied and all(isinstance(other, Enum) for other in tied):
                described[name] = [other.name for other in tied]
        return described

    # %% reading the generated classes
    def _type_format(self, *, python_type: type[DescriptionEntity]) -> TypeFormat:
        """
        :param python_type: A stated class.
        :return: The class with the fields a model may give: not those the ontologies
            infer, those holding only individuals outside the knowledge, or those
            holding fragments of no stated or given class.
        """
        meanings = self.vocabulary.field_meanings(python_type=python_type)
        fields = []
        for name, annotated in self.vocabulary.declared_value_types(
            owner=python_type
        ).items():
            term = PropertyTerm.of_field(clazz=python_type, field_name=name)
            if name != FragmentKey.LABEL and (
                term is None or python_type.infers(field_name=name)
            ):
                continue
            if name in self.left_out_fields and not self._requires(
                python_type=python_type, property_iri=term.iri
            ):
                continue
            stated_field = self._field_format(
                name=name,
                meaning=meanings.get(name, ""),
                value_type=self.vocabulary.field_value_type(
                    owner=python_type, name=name, annotated=annotated
                ),
                holds_several=term is not None and not term.functional,
            )
            if stated_field is not None:
                fields.append(stated_field)
        return TypeFormat(
            python_type=python_type,
            written_name=self.vocabulary.written_name(python_type=python_type),
            fields=tuple(fields),
        )

    @staticmethod
    def _requires(*, python_type: type[DescriptionEntity], property_iri: str) -> bool:
        """
        :param python_type: A generated class.
        :param property_iri: The IRI of a property.
        :return: Whether the class or a class it specialises requires every fragment
            to state a value of the property.
        """
        return any(
            isinstance(required, PropertyRestriction)
            and required.property_iri == property_iri
            and not required.quantifier.holds_without_values
            for general in python_type.__mro__
            if isinstance(general, type)
            and issubclass(general, DescriptionEntity)
            and general is not DescriptionEntity
            for required in general.term.restrictions
        )

    def _field_format(
        self, *, name: str, meaning: str, value_type: Any, holds_several: bool
    ) -> FieldFormat | None:
        """
        :param value_type: The type one value of the field is declared to hold.
        :return: The format of the field, or ``None`` for a field a model does not
            give.
        """
        kind = FieldKind.literal_kind(python_type=value_type)
        accepted: tuple[type[DescriptionEntity], ...] = ()
        options: tuple[Enum, ...] = ()
        if value_type is ExternalIndividual:
            return None
        if isinstance(value_type, type) and issubclass(value_type, DescriptionEntity):
            kind = FieldKind.FRAGMENT
            accepted = tuple(
                candidate
                for candidate in dict.fromkeys(
                    (*self.stated_classes, *self.given_classes)
                )
                if issubclass(candidate, value_type)
            )
            if not accepted:
                return None
        elif isinstance(value_type, type) and issubclass(value_type, Enum):
            kind = FieldKind.ENUMERATION
            options = tuple(
                member for member in value_type if self._offers(member=member)
            )
        elif self.vocabulary.admits_concepts(value_type=value_type):
            kind = FieldKind.CONCEPT
        if kind is None:
            return None
        return FieldFormat(
            name=name,
            meaning=meaning,
            kind=kind,
            holds_several=holds_several,
            value_type=value_type,
            accepted_classes=accepted,
            options=options,
        )

    def _offers(self, *, member: Enum) -> bool:
        """
        :param member: A member of an enumeration a field holds.
        :return: Whether a statement may use the member: every member of a closed
            enumeration, and of an open value partition those the offered ontologies
            declare.
        """
        return (
            not isinstance(member, OpenValuePartition)
            or member.declaring_ontology_iri in self.member_ontology_iris
        )
