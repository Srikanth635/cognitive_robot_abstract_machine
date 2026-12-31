"""
What an action designator says, field by field, and what it leaves open.  A designator is a pattern of KRROOD's entity query
language, such as ``a(PickUpAction)(arm=...)``, or an action with everything in it.  This is the only file that looks into
such patterns.
"""

from __future__ import annotations

import dataclasses
import enum
import typing
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

from krrood.entity_query_language.factories import a
from krrood.entity_query_language.query.match import Match

PLUMBING = {"name", "ticking_framework"}
"""Fields of every action that say nothing about it."""


class State(enum.Enum):
    """How much a designator says about a field."""

    STATED = "stated"
    CANDIDATES = "candidates"
    """One of several is to be chosen."""
    OPEN = "open"
    DEFAULT = "default"
    """Not mentioned, so it keeps what the class of the action says."""


@dataclass(frozen=True, kw_only=True)
class DesignatorField:
    path: str
    """With dots between the fields if it is in a nested action."""
    type: type | None
    state: State
    value: typing.Any = None
    """What is stated, or the default."""
    candidates: tuple[typing.Any, ...] | None = None
    """What it is to be chosen from.  None if that is worked out only when the action is carried out."""


@dataclass(frozen=True, kw_only=True)
class Designator:
    """An action designator, taken apart."""

    name: str
    """The name of the class of the action."""
    fields: tuple[DesignatorField, ...]

    @classmethod
    def of(cls, designator: typing.Any) -> typing.Self:
        """
        :param designator: a pattern for an action, or an action.
        """
        if isinstance(designator, Match):
            return cls(name=designator._type_.__name__, fields=tuple(_fields(designator, designator._kwargs_)))
        return cls.of_action(designator)

    @classmethod
    def of_action(cls, action: typing.Any) -> typing.Self:
        """An action that is specified fully."""
        return cls(name=type(action).__name__, fields=tuple(_fields(a(type(action)), _values(action))))

    @classmethod
    def of_class(cls, action: type) -> typing.Self:
        """An action of which nothing is said yet."""
        return cls(name=action.__name__, fields=tuple(_fields(a(action), {})))

    def field(self, path: str) -> DesignatorField | None:
        return next((found for found in self.fields if found.path == path), None)


def _values(action: typing.Any) -> dict[str, typing.Any]:
    """What an action says that is not just the default of its class."""
    values = {n: (getattr(action, n), p) for n, p in a(type(action))._factory_parameters_.items() if hasattr(action, n)}
    return {name: value for name, (value, p) in values.items() if p.is_required or value is not p.unset_value}


def _fields(pattern: Match, said: Mapping[str, typing.Any], at: str = "") -> Iterator[DesignatorField]:
    """
    Every field.  Of a nested action there are its own fields instead.

    :param said: the fields that something is said about.
    :param at: where the pattern is itself, ending in a dot.
    """
    for name, parameter in pattern._factory_parameters_.items():
        if not parameter.is_public or name in PLUMBING:
            continue
        path, kind = f"{at}{name}", parameter.type_endpoint
        nested = kind if _is_action(kind) else None
        is_open = said[name] is ... if name in said else parameter.is_required or name in pattern._fields_asked_for_
        value = said.get(name, parameter.unset_value if not is_open else None)
        if nested and is_open:
            yield from _fields(a(nested), {}, f"{path}.")
        elif is_open:
            yield DesignatorField(path=path, type=kind, state=State.OPEN)
        elif name not in said:
            yield DesignatorField(path=path, type=kind, state=State.DEFAULT, value=value)
        elif nested and isinstance(value, Match):
            yield from _fields(value, value._kwargs_, f"{path}.")
        elif nested and _is_action(type(value)):
            yield from _fields(a(type(value)), _values(value), f"{path}.")
        elif isinstance(value, Match) or not hasattr(value, "_domain_"):
            yield DesignatorField(path=path, type=kind, state=State.STATED, value=value)
        else:
            yield DesignatorField(
                path=path, type=kind, state=State.CANDIDATES, value=value, candidates=_listed(value._domain_)
            )


def _is_action(kind: typing.Any) -> bool:
    """Whether it is an action itself, which is told by the name that all of them end in."""
    return isinstance(kind, type) and dataclasses.is_dataclass(kind) and kind.__name__.endswith("Action")


def _listed(domain: typing.Any) -> tuple[typing.Any, ...] | None:
    """
    The candidates, if somebody has listed them.  Others are worked out one by one while the action is tried, such as
    where to stand, and that is not for us to start.
    """
    kind, listed = getattr(domain, "type_", object), getattr(domain, "domain", domain)
    if not isinstance(listed, list | tuple | set | frozenset):
        return None
    return tuple(value for value in listed if isinstance(value, kind))


def owner_in(value: typing.Any, name: str) -> typing.Any:
    """
    What candidates that are not worked out yet will all belong to, if whatever works them out was told so: the object
    whose grasps are to be sorted.  None if that is not known.
    """
    source = getattr(value, "_domain_", None)
    said = getattr(source, "_kwargs_", None)
    return said.get(name) if isinstance(said, Mapping) else None
