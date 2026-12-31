"""
Every property as something to ask of a thing in a query, in the same form as CRAM's own predicates::

    entity(mug).where(
        SupportedBy(supported=mug.root, supporting=table.root),    # CRAM's
        IsFragile(thing=mug),
        not_(IsHeatable(thing=mug)),
        MaterialOf(thing=mug) == "ceramic",
        WeightOf(thing=mug) < 0.5,
    )

What the two forms do is said in the core (:mod:`kr_systems.predicates`).  The classes are made from the attributes of :class:`~kr_systems.knowledge_systems.properties.things.Thing`, so a new property has one at once.  What is yes or no becomes a
``Predicate``, such as ``IsFragile``, and what has a value becomes a ``SymbolicFunction``, such as ``WeightOf``.

A predicate holds only if it is known to be so, and ``not_`` turns that around, as everywhere in EQL: ``not_(IsFragile(thing=mug))`` also
finds what nobody knows about.  ``IsFragile(thing=mug) == False`` finds only what is known not to be fragile, and ``== None`` what is not known.
"""

from __future__ import annotations

import typing
from abc import ABC

import kr_systems as core
from kr_systems import YesOrNo, made

from kr_systems.knowledge_systems.properties.asking import known_of
from kr_systems.knowledge_systems.properties.things import Thing, property_names

NAMED_OTHERWISE = {
    "has_handle": "HasAHandle",
    "flat_top": "HasAFlatTop",
    "flat_bottom": "HasAFlatBottom",
    "graspable": "AffordsGrasping",
    "cutting": "ServesCutting",
    "wiping": "ServesWiping",
    "backing": "ServesAsBase",
}
"""Those for which ``Is`` and the name would be no good English, or would say something else, as
``IsCutting`` would, or are already a class of the semantic digital twin, such as ``IsGraspable``."""


class IsSo(YesOrNo, ABC):
    """Whether a thing has a property that is yes or no."""

    property_name: typing.ClassVar[str]

    @property
    def said(self) -> typing.Any:
        """True, False or what is not known."""
        return getattr(known_of(self.thing), self.property_name)


class ValueOf(core.ValueOf, ABC):
    """What a thing has as one of its properties, such as its weight."""

    property_name: typing.ClassVar[str]

    def __call__(self) -> typing.Any:
        return getattr(known_of(self.thing), self.property_name)


def in_capitals(name: str) -> str:
    return "".join(word.capitalize() for word in name.split("_"))


def predicate_for(name: str, kind: type) -> type[IsSo] | type[ValueOf]:
    """
    The class for one property that holds values of that type.  Its ``thing`` is an annotation of the semantic digital twin, or whatever else
    :meth:`~kr_systems.knowledge_systems.properties.asking.Properties.of` takes.
    """
    if kind is bool:
        called = NAMED_OTHERWISE.get(name, f"Is{in_capitals(name)}")
        doc = f"Whether ``{name}`` is true of a thing.  What is not known does not count."
        return made(IsSo, called, doc, module=__name__, property_name=name)
    doc = f"The {name.replace('_', ' ')} of a thing, or what is not known."
    return made(ValueOf, f"{in_capitals(name)}Of", doc, module=__name__, holds=kind, property_name=name)


_types: dict[str, type] = typing.get_type_hints(Thing)
PREDICATES = {name: predicate_for(name, _types[name]) for name in property_names()}
"""The class for each property, by the name of the property."""
globals().update({each.__name__: each for each in PREDICATES.values()})
__all__ = ["PREDICATES", *(each.__name__ for each in PREDICATES.values())]


def for_editors() -> str:
    """What ``predicates.pyi`` has to hold, so that editors and type checkers know these classes too."""
    head = '''"""Made by ``for_editors`` in ``predicates.py``.  A test tells when it has to be made again."""

import typing

from krrood.entity_query_language.predicate import Predicate, SymbolicFunction

from kr_systems.knowledge_systems.properties.values import {values}

class IsSo(Predicate):
    property_name: typing.ClassVar[str]
    thing: typing.Any
    def __init__(self, *, thing: typing.Any) -> None: ...
    @property
    def said(self) -> typing.Any: ...
    def __call__(self) -> bool: ...

class ValueOf(SymbolicFunction):
    property_name: typing.ClassVar[str]
    thing: typing.Any
    def __init__(self, *, thing: typing.Any) -> None: ...

PREDICATES: dict[str, type[IsSo] | type[ValueOf]]

def for_editors() -> str: ...

'''
    values = {kind.__name__ for kind in _types.values() if kind.__module__.endswith(".values")}
    lines = [
        f"class {each.__name__}(IsSo): ..."
        if issubclass(each, IsSo)
        else f"class {each.__name__}(ValueOf):\n    def __call__(self) -> {_types[name].__name__}: ...\n"
        for name, each in PREDICATES.items()
    ]
    return head.replace("{values}", ", ".join(sorted(values))) + "\n".join(lines) + "\n"
