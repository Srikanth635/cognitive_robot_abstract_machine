"""
The slots of the frames, each as something to ask in a query, in the same form as CRAM's own predicates::

    entity(mug).where(
        SupportedBy(supported=mug.root, supporting=table.root),    # CRAM's
        LocationOf(thing=mug) == table,
        not_(IsSingleUse(thing=mug)),
    )

``mug`` can be an annotation of the semantic digital twin, a frame, or the name of one.  Of an annotation, what its world says counts first, and
what the world does not say is filled with what is usual of such things.  Of a name or a stored frame it is what is usual.

What the two forms do is said in the core (:mod:`kr_systems.predicates`).  The classes are made from the slots of all frames that people wrote, so a new slot has one at once.  What is yes or no becomes a ``Predicate``, such as
``IsSingleUse``, and what has a value a ``SymbolicFunction``, such as ``LocationOf``.  For what was learned since, there is
``SlotValueOf(frame=mug, slot="insulated")``.

A predicate holds only if it is known to be so, and ``not_`` turns that around, as everywhere in EQL.  ``IsSingleUse(thing=mug) == False``
finds only what is known not to be, and ``== None`` what is not known.
"""

from __future__ import annotations

import types
import typing
from abc import ABC
from collections.abc import Iterator
from dataclasses import dataclass

import kr_systems as core
from kr_systems import made
from krrood.entity_query_language.predicate import RenderedFields, SymbolicFunction
from krrood.entity_query_language.verbalization.fragments.base import VerbalizationFragment
from krrood.entity_query_language.verbalization.vocabulary.parts_of_speech import (
    FunctionVerbalizationTemplates,
    Noun,
)

from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.background import Trait
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.generated import Parameter
from kr_systems.knowledge_systems.frames.frame_classes.naming import class_name
from kr_systems.knowledge_systems.frames.frame_classes.slots import _hints, own_slots
from kr_systems.knowledge_systems.frames.frame_classes.values import typed
from kr_systems.knowledge_systems.frames.writing.library import household
from kr_systems.knowledge_systems.frames.asking.in_use import frames_in_use, known_of
from kr_systems.knowledge_systems.frames.asking.known import KnownFrame, KnownState

GENERIC = frozenset(
    {
        "capacity", "colour", "finish", "form", "hard", "has_handle", "height", "length", "material", "open_at", "weight", "width",
    }  # fmt: skip
)
"""
Slots that have no predicate here.  They hold plain facts about things, for which the property system has ``MaterialOf``, ``WeightOf`` and so on.  The frames
need them all the same to recognise things and to act, and have values of their own, so that neither system depends on the other.  Whoever has only the
frames asks with ``frames.frame(mug).material`` or ``SlotValueOf(frame=mug, slot="material")``.
"""

NAMED_OTHERWISE = {
    "allergen": "IsAnAllergen",
    "choking_hazard": "IsAChokingHazard",
    "cut_before_serving": "IsCutBeforeServing",
    "fat_may_splash": "MaySplashFat",
    "hand_empty": "HasAnEmptyHand",
    "keep_dry": "ShouldBeKeptDry",
    "keep_from_children": "ShouldBeKeptFromChildren",
    "keep_upright": "ShouldBeKeptUpright",
    "keeps_for": "ShelfLifeOf",
    "kept_in": "VesselOf",
    "lasts_once_open": "ShelfLifeOnceOpenOf",
    "no_metal_inside": "ShouldNotHoldMetal",
    "wash_before_eating": "IsWashedBeforeEating",
    "wash_hands_after": "RequiresWashingHands",
}
"""Slots of which the usual rule, see :func:`called`, makes no good English."""


def called(slot: str, is_yes_or_no: bool) -> str:
    """
    The name of the predicate for a slot: ``LocationOf``, ``IsElectric``, ``HasASpout``.  What is a verb already stays: ``LeavesWaste``, ``MayBurn``.
    ``HasHandle`` is a class of the semantic digital twin, hence the article.
    """
    if slot in NAMED_OTHERWISE:
        return NAMED_OTHERWISE[slot]
    first, _, rest = slot.partition("_")
    if not is_yes_or_no:
        return f"{class_name(slot)}Of"
    if first == "has":
        return f"Has{'An' if rest[0] in 'aeiou' else 'A'}{class_name(rest)}"
    is_a_verb = first == "may" or first.endswith("s") and not first.endswith(("ss", "us"))
    return class_name(slot) if is_a_verb else f"Is{class_name(slot)}"


def filled(of: typing.Any, slot: str) -> typing.Any:
    """What is in a slot of something: what its world says, and else what is usual.  A frame of an answer has what was seen there."""
    known = known_of(of)
    if known is not of and (seen := frames_in_use().seen(of, slot)) is not None:
        return seen
    return known.usual(slot).value if isinstance(known, KnownFrame) else getattr(known, slot)


class YesOrNo(core.YesOrNo, ABC):
    """Whether something has a property that is yes or no.  :attr:`about` is ``thing`` or ``action``."""

    slot_name: typing.ClassVar[str]

    @property
    def said(self) -> typing.Any:
        """True, False or what is not known."""
        return filled(getattr(self, self.about), self.slot_name)


class ValueOf(core.ValueOf, ABC):
    """What fills a slot, such as the location of a thing or the tool of an action."""

    slot_name: typing.ClassVar[str]

    def __call__(self) -> typing.Any:
        return filled(getattr(self, self.about), self.slot_name)


@dataclass(kw_only=True, eq=False)
class SlotValueOf(SymbolicFunction):
    """What fills any slot, by its name.  It also reaches slots that were only learned, for which there is no class here."""

    frame: typing.Any
    slot: str

    def __call__(self) -> typing.Any:
        return filled(self.frame, self.slot)

    @classmethod
    def _verbalization_fragment_(cls, *, fields: RenderedFields) -> VerbalizationFragment:
        noun = type(f"{class_name(str(fields['slot'].value))}", (), {})
        return FunctionVerbalizationTemplates.possessive(Noun(content=fields["frame"]), function_class=noun)


@dataclass(kw_only=True, eq=False)
class ChanceOf(SymbolicFunction):
    """
    How often something is so for such things in general, whatever a world says of this one: ``ChanceOf(frame=mug, state="material", value="plastic") > 0.1``, or with ``of``, how often it becomes so for such
    a thing: ``ChanceOf(frame="Falling", state="broken", of=mug) > 0.5``.
    """

    frame: typing.Any
    state: str | KnownState
    value: typing.Any = True
    of: typing.Any = None

    def __call__(self) -> float:
        return known_of(self.frame).chance_of(self.state, self.value, self.of)

    @classmethod
    def _verbalization_fragment_(cls, *, fields: RenderedFields) -> VerbalizationFragment:
        value = fields["value"].value if "value" in fields else True
        noun = type("ChanceOf" + class_name(f"{fields['state'].value} being {value}"), (), {})
        return FunctionVerbalizationTemplates.possessive(Noun(content=fields["frame"]), function_class=noun)


# One for each slot ----------------------------------------------------------------------------------


def predicate_for(name: str, holds: type, about: str = "thing") -> type[YesOrNo] | type[ValueOf]:
    """
    The class for one slot.

    :param holds: the type of what is in it.
    :param about: whose slot it is, ``thing`` or ``action``.
    """
    if holds is bool:
        doc = f"Whether ``{name}`` is true of {_an(about)}.  What is not known does not count."
        return made(YesOrNo, called(name, True), doc, module=__name__, about=about, slot_name=name)
    doc = f"The {name.replace('_', ' ')} of {_an(about)}, or what is not known."
    return made(ValueOf, called(name, False), doc, module=__name__, about=about, holds=holds, slot_name=name)


def _an(word: str) -> str:
    return f"an {word}" if word[0] in "aeiou" else f"a {word}"


def _declared() -> Iterator[tuple[str, type, str]]:
    """The slots of all frames that people wrote, in Python or in a file: the name, the type of what is in it, and whose it is."""
    for general, about in ((Entity, "thing"), (Action, "action")):
        for kind in (general, *_below(general)):
            for name in own_slots(kind):
                yield name, _type_in(_hints(kind)[name]), about
    library = household()
    for described in filter(None, map(library.on_file, library.kind_names)):
        yield from ((part.name, KnownFrame, "thing") for part in described.parts)
        yield from ((trait.name, _type_of(trait), "thing") for trait in described.traits)
    for action in library.written_actions.values():
        yield from ((role.name, KnownFrame, "action") for role in action.roles)
        yield from ((each.name, _type_of(each), "action") for each in (*action.parameters, *action.traits))
        yield from ((slot.name, bool if slot.yes_or_no else float, "thing") for slot in action.new_slots)


def _below(kind: type) -> Iterator[type]:
    for each in kind.__subclasses__():
        yield each
        yield from _below(each)


def _type_in(annotation: typing.Any) -> type:
    """What a slot holds if it is not empty.  A slot for a thing holds the frame of one."""
    kinds = typing.get_args(annotation) if isinstance(annotation, types.UnionType) or typing.get_args(annotation) else (annotation,)
    kind = next(each for each in kinds if each is not type(None))
    return KnownFrame if isinstance(kind, type) and issubclass(kind, Frame) else kind


def _type_of(told: Trait | Parameter) -> type:
    """The type of the value that somebody told."""
    value = told.value if isinstance(told, Trait) else told.typical
    return type(typed(told.name, value, told.unit))


def _made() -> dict[str, type[YesOrNo] | type[ValueOf]]:
    first: dict[str, tuple[type, str]] = {}
    for name, holds, about in _declared():
        first.setdefault(name, (holds, about))
    return {name: predicate_for(name, *first[name]) for name in sorted(first) if name not in GENERIC}


PREDICATES = _made()
"""The class for each slot, by the name of the slot."""
globals().update({each.__name__: each for each in PREDICATES.values()})
__all__ = ["ChanceOf", "SlotValueOf", *(each.__name__ for each in PREDICATES.values())]


def for_editors() -> str:
    """What ``predicates.pyi`` has to hold, so that editors and type checkers know these classes too."""
    types_used = {each.__call__.__annotations__["return"] for each in PREDICATES.values() if issubclass(each, ValueOf)}
    values = sorted(each.__name__ for each in types_used if each.__module__.endswith(".values"))
    head = f'''"""Made by ``for_editors`` in ``predicates.py``.  A test tells when it has to be made again."""

import typing

from krrood.entity_query_language.predicate import Predicate, SymbolicFunction

from kr_systems.knowledge_systems.frames.frame_classes.values import {", ".join(values)}
from kr_systems.knowledge_systems.frames.asking.known import KnownFrame, KnownState

class YesOrNo(Predicate):
    slot_name: typing.ClassVar[str]
    about: typing.ClassVar[str]
    @property
    def said(self) -> typing.Any: ...
    def __call__(self) -> bool: ...

class ValueOf(SymbolicFunction):
    slot_name: typing.ClassVar[str]
    about: typing.ClassVar[str]

class SlotValueOf(SymbolicFunction):
    def __init__(self, *, frame: typing.Any, slot: str) -> None: ...
    def __call__(self) -> typing.Any: ...

class ChanceOf(SymbolicFunction):
    def __init__(self, *, frame: typing.Any, state: str | KnownState, value: typing.Any = True, of: typing.Any = None) -> None: ...
    def __call__(self) -> float: ...

PREDICATES: dict[str, type[YesOrNo] | type[ValueOf]]

def filled(of: typing.Any, slot: str) -> typing.Any: ...
def predicate_for(name: str, holds: type, about: str = ...) -> type[YesOrNo] | type[ValueOf]: ...
def called(slot: str, is_yes_or_no: bool) -> str: ...
def for_editors() -> str: ...
'''
    made = []
    for each in PREDICATES.values():
        general = YesOrNo if issubclass(each, YesOrNo) else ValueOf
        made.append(f"\nclass {each.__name__}({general.__name__}):\n    def __init__(self, *, {each.about}: typing.Any) -> None: ...\n")
        if general is ValueOf:
            made.append(f"    def __call__(self) -> {each.__call__.__annotations__['return'].__name__}: ...\n")
    return head + "".join(made)
