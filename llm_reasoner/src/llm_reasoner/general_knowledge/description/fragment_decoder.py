"""
Reading what a language model states as fragments into instances of the generated
vocabulary. A statement is a flat list of fragments naming one another, so fragments
are made first and linked second; what cannot be read is returned, never raised.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from operator import attrgetter

from typing_extensions import Any

from llm_reasoner.general_knowledge.description.answer_format import (
    AnswerFormat,
    FieldFormat,
    FieldKind,
    FragmentKey,
    TypeFormat,
)
from llm_reasoner.ontology.representation.rdf import HypothesisNamespace
from llm_reasoner.ontology.vocabulary.linked import LinkedOntologyTerms
from llm_reasoner.ontology.vocabulary.terms import ConceptReference, DescriptionEntity
from llm_reasoner.rejection import Rejection
from llm_reasoner.tools import ToolErrorKey


# %% names
class ConceptPrefix(StrEnum):
    """
    The prefixes a model may write a concept with.
    """

    HYPOTHESIS = "hypothesis"
    """
    A concept no linked ontology has, named by the model.
    """


# %% what decoding gives
@dataclass(frozen=True, kw_only=True)
class FragmentsRefused(Rejection):
    """
    What a model stated as fragments is refused.
    """

    problems: list[str]
    """
    Everything wrong with what was stated, each naming the fragment at fault.
    """

    def details(self) -> dict[str, Any]:
        """
        Unlike :meth:`Rejection.details`, gives the problems under the key every tool
        error lists them by.
        """
        return {ToolErrorKey.PROBLEMS: list(self.problems)}


@dataclass(frozen=True, kw_only=True)
class UnreadValue:
    """
    A value a model wrote that the field it was written for does not take.
    """

    reason: str
    """
    Why the field does not take the value.
    """


@dataclass(frozen=True, kw_only=True)
class FragmentExtension:
    """
    A value a statement gives a field of a fragment the description holds already.
    """

    fragment: DescriptionEntity
    """
    The given fragment.
    """

    field_name: str
    """
    The field of the fragment, which holds nothing yet.
    """

    value: Any
    """
    What the statement gives the field.
    """


@dataclass(kw_only=True)
class StatedFragments:
    """
    The fragments a model stated, as instances of the vocabulary linked to one another
    and to the fragments they were given.
    """

    fragments: list[DescriptionEntity]
    """
    Every fragment stated, in the order the model listed them.
    """

    identifiers: dict[int, str] = field(default_factory=dict)
    """
    The name the model gave each fragment, keyed by the fragment's identity.
    """

    extensions: list[FragmentExtension] = field(default_factory=list)
    """
    What the statement gives fields of given fragments, which is not applied yet.
    """


# %% the decoder
@dataclass(kw_only=True)
class FragmentDecoder:
    """
    Reads statements of fragments against an answer format.
    """

    answer_format: AnswerFormat
    """
    The classes and fields a statement may use.
    """

    given: Mapping[str, DescriptionEntity]
    """
    The fragments a statement may refer to without stating them, by their names.
    """

    linked_terms: LinkedOntologyTerms = field(default_factory=LinkedOntologyTerms)
    """
    The classes the linked ontologies declare, which a concept named in their
    namespaces must be among.
    """

    def decode(
        self, *, stated: Mapping[str, Any]
    ) -> StatedFragments | FragmentsRefused:
        """
        :param stated: A statement of fragments, of the shape its tool gives it.
        :return: The fragments it states, with what it gives given fragments, or
            everything that keeps it from being read. A given fragment is not changed.
        """
        entries, problems = self._flattened(entries=stated[FragmentKey.FRAGMENTS])
        problems.extend(self._entry_problems(entries=entries))
        if problems:
            return FragmentsRefused(problems=problems)
        instances = {
            entry[FragmentKey.IDENTIFIER]: self.answer_format.type_named(
                name=entry[FragmentKey.TYPE]
            ).python_type()
            for entry in entries
            if entry[FragmentKey.IDENTIFIER] not in self.given
        }
        references = {**self.given, **instances}
        extensions: list[FragmentExtension] = []
        for entry in entries:
            identifier = entry[FragmentKey.IDENTIFIER]
            extends_given = identifier in self.given
            values, unread = self._read_values(
                entry=entry,
                stated_type=(
                    self.answer_format.extended_type_named(name=entry[FragmentKey.TYPE])
                    if extends_given
                    else self.answer_format.type_named(name=entry[FragmentKey.TYPE])
                ),
                references=references,
            )
            problems.extend(unread)
            if not extends_given:
                for name, value in values.items():
                    setattr(instances[identifier], name, value)
                continue
            problems.extend(
                self._overwriting_problems(identifier=identifier, values=values)
            )
            extensions.extend(
                FragmentExtension(
                    fragment=self.given[identifier], field_name=name, value=value
                )
                for name, value in values.items()
            )
        if problems:
            return FragmentsRefused(problems=problems)
        for instance in instances.values():
            self.answer_format.vocabulary.fill_entailed_values(instance=instance)
        return StatedFragments(
            fragments=list(instances.values()),
            identifiers={
                id(instance): identifier for identifier, instance in instances.items()
            },
            extensions=extensions,
        )

    @staticmethod
    def _flattened(
        *, entries: list[Mapping[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """
        :param entries: The fragments as stated, some written in place inside others.
        :return: Every fragment as an entry of its own, a fragment written in place
            named after the fragment and the field holding it and referred to by that
            name, and what is wrong with the fragments written in place.
        """
        flat: list[dict[str, Any]] = []
        problems: list[str] = []
        pending = [dict(entry) for entry in entries]
        while pending:
            entry = pending.pop(0)
            flat.append(entry)
            for name, written in list(entry.items()):
                values = written if isinstance(written, list) else [written]
                if not any(isinstance(value, dict) for value in values):
                    continue
                named = []
                for position, value in enumerate(values, start=1):
                    if not isinstance(value, dict):
                        named.append(value)
                        continue
                    suffix = f"_{position}" if isinstance(written, list) else ""
                    identifier = value.get(
                        FragmentKey.IDENTIFIER,
                        f"{entry[FragmentKey.IDENTIFIER]}_{name}{suffix}",
                    )
                    if not isinstance(value.get(FragmentKey.TYPE), str):
                        problems.append(
                            f"the fragment written in place in field '{name}' of "
                            f"fragment '{entry[FragmentKey.IDENTIFIER]}' has no "
                            f'"{FragmentKey.TYPE}"'
                        )
                        continue
                    pending.append({**value, FragmentKey.IDENTIFIER: identifier})
                    named.append(identifier)
                if len(named) == len(values):
                    entry[name] = named if isinstance(written, list) else named[0]
        return flat, problems

    def _entry_problems(self, *, entries: list[Mapping[str, Any]]) -> list[str]:
        """
        :param entries: The fragments as stated, each an entry of its own.
        :return: What is wrong with their names and types.
        """
        problems = []
        seen: set[str] = set()
        for entry in entries:
            identifier, type_name = (
                entry[FragmentKey.IDENTIFIER],
                entry[FragmentKey.TYPE],
            )
            if identifier in seen:
                problems.append(f"the id '{identifier}' is used twice")
            seen.add(identifier)
            if identifier in self.given:
                problems.extend(
                    self._extension_problems(identifier=identifier, type_name=type_name)
                )
                continue
            if self.answer_format.type_named(name=type_name) is None:
                problems.append(
                    f"fragment '{identifier}' has the type '{type_name}', which is "
                    "none of the types you may state: "
                    + ", ".join(sorted(self.answer_format.types))
                )
        return problems

    def _extension_problems(self, *, identifier: str, type_name: str) -> list[str]:
        """
        :param identifier: The name of a given fragment an entry is stated for.
        :param type_name: The type the entry states.
        :return: Why the entry may not give the given fragment fields: fragments of
            its class are not extended, or the entry states another type than it has.
        """
        vocabulary = self.answer_format.vocabulary
        given_type = vocabulary.written_name(python_type=type(self.given[identifier]))
        if self.answer_format.extended_type_named(name=given_type) is None:
            return [
                f"the id '{identifier}' names a given fragment; refer to it, and "
                "give a fragment you state an id of its own"
            ]
        if type_name != given_type:
            return [
                f"the given fragment '{identifier}' is a {given_type}, not a "
                f"{type_name}; state it with its own type to give it fields"
            ]
        return []

    def _overwriting_problems(
        self, *, identifier: str, values: Mapping[str, Any]
    ) -> list[str]:
        """
        :param identifier: The name of a given fragment.
        :param values: What a statement gives its fields, by field name.
        :return: For every field the given fragment states already, that it may not
            be stated anew.
        """
        return [
            f"field '{name}' of the given fragment '{identifier}' is stated already "
            "and may not be stated anew"
            for name in values
            if attrgetter(name)(self.given[identifier]) not in (None, [])
        ]

    def _read_values(
        self,
        *,
        entry: Mapping[str, Any],
        stated_type: TypeFormat,
        references: Mapping[str, DescriptionEntity],
    ) -> tuple[dict[str, Any], list[str]]:
        """
        :param entry: One fragment as stated.
        :param stated_type: The format the entry's fields are read in.
        :param references: Every fragment a value may refer to, by its name.
        :return: The value the entry gives each field it states, by field name, and
            what is wrong with the fields that could not be read.
        """
        identifier = entry[FragmentKey.IDENTIFIER]
        values: dict[str, Any] = {}
        problems = []
        for name, written in entry.items():
            if name in (FragmentKey.IDENTIFIER, FragmentKey.TYPE):
                continue
            stated_field = stated_type.field_named(name=name)
            if stated_field is None:
                problems.append(
                    self._unknown_field(
                        identifier=identifier, stated_type=stated_type, name=name
                    )
                )
                continue
            written_values = written if isinstance(written, list) else [written]
            if not stated_field.holds_several and len(written_values) != 1:
                problems.append(
                    f"field '{name}' of fragment '{identifier}' takes one value, not "
                    f"{len(written_values)}"
                )
                continue
            read = [
                self._value(
                    stated_field=stated_field, written=value, references=references
                )
                for value in written_values
            ]
            unread = [value for value in read if isinstance(value, UnreadValue)]
            problems.extend(
                f"field '{name}' of fragment '{identifier}': {value.reason}"
                for value in unread
            )
            if not unread:
                values[name] = read if stated_field.holds_several else read[0]
        return values, problems

    @staticmethod
    def _unknown_field(*, identifier: str, stated_type: TypeFormat, name: str) -> str:
        """
        :return: That a fragment states a field its type does not have, with the
            fields it has.
        """
        return (
            f"fragment '{identifier}' of type {stated_type.written_name} has no field "
            f"'{name}'; its fields are "
            + ", ".join(stated_field.name for stated_field in stated_type.fields)
        )

    def _value(
        self,
        *,
        stated_field: FieldFormat,
        written: Any,
        references: Mapping[str, DescriptionEntity],
    ) -> Any:
        """
        :param stated_field: The field a value was written for.
        :param written: The value as the model wrote it.
        :param references: Every fragment a value may refer to, by its name.
        :return: The value the field holds for it, or why the field does not take it.
        """
        if stated_field.kind is FieldKind.FRAGMENT:
            return self._referred_fragment(
                stated_field=stated_field, written=written, references=references
            )
        if stated_field.kind is FieldKind.ENUMERATION:
            return self._member(stated_field=stated_field, written=written)
        if stated_field.kind is FieldKind.CONCEPT:
            return self._concept(written=written)
        if stated_field.kind is FieldKind.NUMBER:
            return self._number(stated_field=stated_field, written=written)
        if stated_field.kind is FieldKind.TRUTH_VALUE:
            if isinstance(written, bool):
                return written
            return UnreadValue(reason=f"{written!r} is not true or false")
        if isinstance(written, str):
            return written
        return UnreadValue(reason=f"{written!r} is not text")

    def _referred_fragment(
        self,
        *,
        stated_field: FieldFormat,
        written: Any,
        references: Mapping[str, DescriptionEntity],
    ) -> Any:
        """
        :return: The fragment a written name refers to, or why the field does not
            take it.
        """
        referred = references.get(written) if isinstance(written, str) else None
        vocabulary = self.answer_format.vocabulary
        accepted = ", ".join(
            vocabulary.written_name(python_type=accepted_class)
            for accepted_class in stated_field.accepted_classes
        )
        if referred is None:
            return UnreadValue(
                reason=f"{written!r} is not the id of a fragment; the field takes "
                f"the id of a fragment of type {accepted}"
            )
        if not isinstance(referred, stated_field.value_type):
            return UnreadValue(
                reason=f"'{written}' is a "
                f"{vocabulary.written_name(python_type=type(referred))}; the field "
                f"takes only {accepted}"
            )
        return referred

    @staticmethod
    def _member(*, stated_field: FieldFormat, written: Any) -> Any:
        """
        :return: The offered member a written name stands for, or why none does.
        """
        for option in stated_field.options:
            if written in (option.name, option.value):
                return option
        return UnreadValue(
            reason=f"{written!r} is not one of "
            + ", ".join(option.name for option in stated_field.options)
        )

    @staticmethod
    def _number(*, stated_field: FieldFormat, written: Any) -> Any:
        """
        :return: The number as the field holds it, or why the field does not take it.
        """
        if isinstance(written, bool) or not isinstance(written, (int, float)):
            return UnreadValue(reason=f"{written!r} is not a number")
        if stated_field.value_type is not int:
            return float(written)
        if float(written).is_integer():
            return int(written)
        return UnreadValue(reason=f"{written!r} is not a whole number")

    def _concept(self, *, written: Any) -> Any:
        """
        :return: The concept a prefixed name or an IRI stands for, or why it is none;
            a concept in the namespace of a linked ontology has to be a class it
            declares.
        """
        prefix, _, local_name = (
            written.partition(":") if isinstance(written, str) else ("", "", "")
        )
        if isinstance(written, str) and written.startswith(("http://", "https://")):
            iri = written
        elif prefix == ConceptPrefix.HYPOTHESIS and local_name:
            iri = HypothesisNamespace.CONCEPTS + local_name
        else:
            return UnreadValue(
                reason=f"{written!r} is neither an IRI nor a term written "
                f"{ConceptPrefix.HYPOTHESIS}:<Name>"
            )
        if self.linked_terms.concerns(iri=iri) and not self.linked_terms.declares(
            iri=iri
        ):
            closest = ", ".join(self.linked_terms.closest(iri=iri))
            return UnreadValue(
                reason=f"{written!r} is no class a linked ontology declares"
                + (f"; the closest they declare: {closest}" if closest else "")
                + f"; write {ConceptPrefix.HYPOTHESIS}:<Name> for a concept they lack"
            )
        return ConceptReference(iri=iri)
