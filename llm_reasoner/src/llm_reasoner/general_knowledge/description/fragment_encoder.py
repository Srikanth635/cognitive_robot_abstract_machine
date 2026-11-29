"""
Writing a fragment as a language model states fragments: its name, its type, and each
value it holds, another fragment by that fragment's name.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from operator import attrgetter

from typing_extensions import Any

from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary
from llm_reasoner.ontology.vocabulary.terms import (
    ConceptReference,
    DescriptionEntity,
    PropertyTerm,
)


# %% the encoder
@dataclass(frozen=True, kw_only=True)
class FragmentEncoder:
    """
    Writes fragments as entries of a statement.
    """

    vocabulary: Vocabulary
    """
    The generated vocabulary the fragments are instances of.
    """

    identifiers: Mapping[int, str]
    """
    The name of every fragment that has one, keyed by the fragment's identity.
    """

    def entry(
        self, *, fragment: DescriptionEntity, field_names: Sequence[str] | None = None
    ) -> dict[str, Any]:
        """
        :param fragment: A named fragment.
        :param field_names: The fields to write; every field when ``None``.
        :return: The fragment as a statement gives one: its name, its type, and each
            value it states, leaving out what the ontologies infer and a fragment
            without a name.
        """
        entry: dict[str, Any] = {
            FragmentKey.IDENTIFIER: self.identifiers[id(fragment)],
            FragmentKey.TYPE: self.vocabulary.written_name(python_type=type(fragment)),
        }
        owner = type(fragment)
        for name in self.vocabulary.declared_value_types(owner=owner):
            if field_names is not None and name not in field_names:
                continue
            if name != FragmentKey.LABEL and (
                PropertyTerm.of_field(clazz=owner, field_name=name) is None
                or owner.infers(field_name=name)
            ):
                continue
            held = attrgetter(name)(fragment)
            values = held if isinstance(held, list) else [held]
            written = [
                value
                for value in (self._written(value=value) for value in values)
                if value is not None and value != ""
            ]
            if written:
                entry[name] = written if isinstance(held, list) else written[0]
        return entry

    def _written(self, *, value: Any) -> Any:
        """
        :param value: A value a field holds.
        :return: The value as a statement gives it: a fragment by its name, an
            enumeration member by its name, a concept by its IRI, a plain value as it
            is; ``None`` for a fragment without a name.
        """
        if isinstance(value, DescriptionEntity):
            return self.identifiers.get(id(value))
        if isinstance(value, Enum):
            return value.name
        if isinstance(value, ConceptReference):
            return value.iri
        return value
