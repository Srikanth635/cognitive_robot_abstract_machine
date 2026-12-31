"""
What a statement says itself, lists or leaves open, and how a filled pattern takes over
everything that it says.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from inspect import isclass

from krrood.entity_query_language.core.base_expressions import SymbolicExpression
from krrood.entity_query_language.factories import a
from krrood.entity_query_language.query.match import Match
from typing_extensions import Any, Iterator, Mapping


def stated_values(*, pattern: Match) -> dict[str, Any]:
    """
    :return: By the field, what a pattern says of it: a value, an expression, another
        pattern, or ``...`` if it is left open.
    """
    return {**{name: ... for name in pattern._fields_asked_for_}, **pattern._kwargs_}


def is_listed(*, value: Any) -> bool:
    """
    :return: Whether what is stated is an expression that has several values.
    """
    return isinstance(value, SymbolicExpression) and not isinstance(value, Match)


def has_open_part(*, value: Any) -> bool:
    """
    :return: Whether something is left open, also deeper in a pattern.
    """
    if not isinstance(value, Match):
        return value is ...
    return any(
        has_open_part(value=each) for each in stated_values(pattern=value).values()
    )


def has_listed_part(*, value: Any) -> bool:
    """
    :return: Whether something is listed, also deeper in a pattern.
    """
    if not isinstance(value, Match):
        if isinstance(value, list | tuple):
            return any(map(lambda each: has_listed_part(value=each), value))
        return is_listed(value=value)
    return any(
        has_listed_part(value=each) for each in stated_values(pattern=value).values()
    )


def patterns_in(*, pattern: Match) -> Iterator[Match]:
    """
    :return: A pattern, and all patterns that it states for its fields.
    """
    yield pattern
    for each in stated_values(pattern=pattern).values():
        if isinstance(each, Match):
            yield from patterns_in(pattern=each)


def stated_at(*, pattern: Match, path: str) -> Any:
    """
    :param path: The names of the fields, with dots between them.
    :return: What a pattern says there, or ``...`` if it says nothing.
    """
    name, _, rest = path.partition(".")
    value = stated_values(pattern=pattern).get(name, ...)
    if not rest:
        return value
    if isinstance(value, Match):
        return stated_at(pattern=value, path=rest)
    return ... if value is ... else getattr(value, rest.partition(".")[0], ...)


@dataclass(kw_only=True)
class TakingOver:
    """
    Puts what a statement says itself into a pattern that was filled for it.
    """

    replaced: Mapping[int, Any] = field(default_factory=dict)
    """
    By the identity of an expression of the statement, what stands for it now.
    """

    left_open: list[tuple[Match, str]] = field(default_factory=list, init=False)
    """
    The fields that nobody has filled and that are needed, with their patterns.
    """

    passed_on: list[tuple[Match, str]] = field(default_factory=list, init=False)
    """
    The fields that are left to the enumeration of CRAM, since all their values are
    known.
    """

    def merged(self, *, filled: Match, stated: Match) -> Match:
        """
        :param filled: The pattern with everything that was found.
        :param stated: What the plan says.
        :return: A new pattern with what the plan says, and the rest as it was filled.
        """
        values = stated_values(pattern=filled)
        for name, value in stated_values(pattern=stated).items():
            found = values.get(name, ...)
            if isinstance(value, Match) and isinstance(found, Match):
                values[name] = self.merged(filled=found, stated=value)
            elif found is not ... and has_open_part(value=value):
                continue
            elif has_open_part(value=value):
                self._leave(values=values, stated=stated, name=name, value=value)
            else:
                values[name] = self._replacement(value=value)
        kind = filled._type_
        if issubclass(stated._type_, kind):
            kind = stated._type_
        return a(kind)(**values)

    def _replacement(self, *, value: Any) -> Any:
        """
        :return: What stands for a value that the plan states.
        """
        if isinstance(value, list | tuple):
            return type(value)(self._replacement(value=each) for each in value)
        return self.replaced.get(id(value), value)

    def _leave(
        self, *, values: dict[str, Any], stated: Match, name: str, value: Any
    ) -> None:
        """
        Decides what becomes of an open field that nobody has filled.
        """
        if isinstance(value, Match):
            values[name] = self.merged(filled=a(value._type_)(), stated=value)
            return
        parameter = stated._factory_parameters_[name]
        kind = parameter.type_endpoint
        if isclass(kind) and issubclass(kind, Enum):
            values[name] = ...
            self.passed_on.append((stated, name))
        elif parameter.can_be_omitted:
            values.pop(name, None)
        else:
            self.left_open.append((stated, name))
