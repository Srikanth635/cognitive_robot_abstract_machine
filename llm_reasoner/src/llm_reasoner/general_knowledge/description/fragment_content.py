"""
What a fragment of a description states, as a value two fragments of two descriptions
are compared by: its class and what its fields hold, whatever name or label a model gave
it.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from enum import Enum
from operator import attrgetter

from typing_extensions import Any

from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.general_knowledge.description.condition_meaning import (
    ConditionMeaning,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    Expression,
)
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary
from llm_reasoner.ontology.vocabulary.terms import DescriptionEntity, PropertyTerm


# %% what a fragment states
@dataclass(frozen=True, kw_only=True)
class StatedContent:
    """
    What one fragment states.

    Two fragments stating the same have equal contents.
    """

    class_name: str
    """
    The name of the class of the fragment.
    """

    held: Hashable
    """
    What the fields of the fragment hold, by field name: for a fragment given to both
    descriptions its name, for one stated its content, for anything else its value.

    A fragment stating nothing else is told apart by its label.
    """


@dataclass(frozen=True, kw_only=True)
class SingleStatement:
    """
    One thing a description states of some fragment of a class: that a field of it holds
    a value.

    Which fragment states it is left out, so two descriptions state it alike whenever
    each has a fragment of the class with that value in that field.
    """

    class_name: str
    """
    The name of the class of the fragment stating it.
    """

    field_name: str
    """
    The name of the field.
    """

    held: Hashable
    """
    What the field holds: the name of a given fragment, what a condition says, the label
    of a fragment stating nothing else, or a plain value.
    """


@dataclass(kw_only=True)
class FragmentContent:
    """
    Reads what the fragments of one description state, for comparing them with the
    fragments of another description that shares its given fragments.

    A fragment is read with what it refers to one step away: a difference further away
    does not make it differ. A condition is always read whole.
    """

    vocabulary: Vocabulary
    """
    The generated vocabulary, which tells the fields of a fragment.
    """

    given_names: Mapping[int, str]
    """
    The name of every fragment both descriptions were given, by the identity of the
    fragment in this description.
    """

    references_followed: int = 1
    """
    How many steps from a fragment to the fragments it refers to are read into its
    content; a fragment further away counts by its class alone.
    """

    def content(self, *, fragment: Any) -> Hashable:
        """
        :param fragment: A fragment, or a value a field holds.
        :return: The name of a given fragment, what a stated fragment states, the
            members of a list in no order, and any other value as it is.
        """
        return self._content(value=fragment, steps_left=self.references_followed)

    def single_statements(self, *, fragment: DescriptionEntity) -> set[SingleStatement]:
        """
        :param fragment: A stated fragment.
        :return: What the fragment states field by field, one statement per value.
            A value that is itself a stated fragment with fields of its own is left
            out, since it is read on its own; a condition is not left out.
        """
        return {
            SingleStatement(
                class_name=type(fragment).__name__,
                field_name=name,
                held=self._content(value=member, steps_left=0),
            )
            for name, held in self._stated_fields(fragment=fragment)
            for member in (held if isinstance(held, list) else [held])
            if not self._read_on_its_own(value=member)
        }

    def _read_on_its_own(self, *, value: Any) -> bool:
        """
        :param value: A value a field holds.
        :return: Whether the value is a stated fragment with fields of its own that
            is neither a condition nor part of one.
        """
        return (
            isinstance(value, DescriptionEntity)
            and id(value) not in self.given_names
            and not isinstance(value, (ConditionSpecification, Expression))
            and bool(self._stated_fields(fragment=value))
        )

    def _content(self, *, value: Any, steps_left: int) -> Hashable:
        """
        :param value: A fragment, or a value a field holds.
        :param steps_left: How many further steps of reference are still read.
        :return: The content of the value, read that far.
        """
        if isinstance(value, list):
            return frozenset(
                self._content(value=member, steps_left=steps_left) for member in value
            )
        if not isinstance(value, DescriptionEntity):
            return value.name if isinstance(value, Enum) else value
        if id(value) in self.given_names:
            return self.given_names[id(value)]
        if isinstance(value, Expression):
            return ConditionMeaning(
                identified_by=lambda thing: self._content(value=thing, steps_left=0)
            ).expression_meaning(stated=value)
        return self._stated(fragment=value, steps_left=steps_left)

    def _stated(self, *, fragment: DescriptionEntity, steps_left: int) -> Hashable:
        """
        :param fragment: A fragment the description was not given, other than an
            expression.
        :param steps_left: How many further steps of reference are still read.
        :return: The class of the fragment with what its fields hold; with its label
            where it states nothing else; its class alone where no step is left and it
            is no condition.
        """
        stated = self._stated_fields(fragment=fragment)
        if not stated:
            return StatedContent(
                class_name=type(fragment).__name__, held=fragment.label
            )
        whole = isinstance(fragment, ConditionSpecification)
        if steps_left < 0 and not whole:
            return type(fragment).__name__
        return StatedContent(
            class_name=type(fragment).__name__,
            held=frozenset(
                (
                    name,
                    self._content(
                        value=held, steps_left=steps_left if whole else steps_left - 1
                    ),
                )
                for name, held in stated
            ),
        )

    def _stated_fields(self, *, fragment: DescriptionEntity) -> list[tuple[str, Any]]:
        """
        :return: The fields of the fragment that hold something, with what they hold:
            not its label, and not a field the ontologies infer from others.
        """
        owner = type(fragment)
        stated = []
        for name in self.vocabulary.declared_value_types(owner=owner):
            if name == FragmentKey.LABEL:
                continue
            if PropertyTerm.of_field(clazz=owner, field_name=name) is None:
                continue
            if owner.infers(field_name=name):
                continue
            value = attrgetter(name)(fragment)
            if value is None or value == []:
                continue
            stated.append((name, value))
        return stated
