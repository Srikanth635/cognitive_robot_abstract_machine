"""
Frames for what is going on in a room, such as a breakfast that is over.  Nobody has to say so: like
a thing, a situation is recognised by holding its frame against what is seen.

Each terminal of the frame says what is usually there, or usually not.  It is a slot like any other,
with a default and a confidence, so it is inherited and shifted by what was seen.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from types import SimpleNamespace

from kr_systems.knowledge_systems.frames.frame_classes.background import Trait, traits
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity
from kr_systems.knowledge_systems.frames.frame_classes.events import BROKEN, USED
from kr_systems.knowledge_systems.frames.frame_classes.expectations import Check, Verdict
from kr_systems.knowledge_systems.frames.frame_classes.expressions import evaluate, paths
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame, UnknownValue
from kr_systems.knowledge_systems.frames.frame_classes.generated import ActionDescription, GeneratedExpectation, NewSlot, Role
from kr_systems.knowledge_systems.frames.frame_classes.records import documented
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, slot


@dataclass(frozen=True, kw_only=True)
class Terminal:
    """Something that belongs to a situation, or that speaks against it."""

    name: str = documented("snake_case, e.g. used_dishes.")
    kind: str = documented("The class of what fills it, e.g. Item or Person. The most general one that fits.")
    place: str | None = documented(
        "The class of the surface it has to be on or at, or null for anywhere.", default=None
    )
    given: str | None = documented(
        "An expression over target that must hold for it, e.g. 'target.used == True', or null.", default=None
    )
    expected: bool = documented("Whether it is usually there. False if its absence is typical.", default=True)
    confidence: float = documented("0 to 1, how often that is so in such a situation.")
    if_filled: str = documented("The clue in words, if it is there.")
    if_empty: str = documented("The same if it is not.")

    def check(self, thing: Entity) -> Check | None:
        """Hold the condition against a thing, or None if there is none."""
        if self.given is None:
            return None
        return GeneratedExpectation(condition=self.given, sentence=self.name).check(TerminalCase(target=thing))

    def in_words(self, is_filled: bool) -> str:
        return self.if_filled if is_filled else self.if_empty


@dataclass(frozen=True, kw_only=True)
class Relation:
    """
    How the things that fill two terminals, or more, belong together.  Whatever does not go with the rest has no
    place in the situation, even if it would fit its terminal on its own.
    """

    condition: str = documented(
        "An expression over the names of two or more terminals and their slots, e.g. one.location == other.location, or one.seat == other.seat and other.seat == third.seat."
    )
    if_apart: str = documented("In words, if they do not: 'nobody sits where the used dishes are'.")

    @property
    def terminals(self) -> tuple[str, ...]:
        """The names of those that it is about."""
        return tuple(dict.fromkeys(path[0] for path in paths(self.condition)))

    def as_action(self, kinds: dict[str, str]) -> ActionDescription:
        """In the form that the checks for actions understand, which want something to be the target."""
        return ActionDescription(
            name="BelongingTogether",
            summary=self.if_apart,
            roles=(
                Role(name="target", kind="Item", prepositions=()),
                *(Role(name=name, kind=kind, prepositions=()) for name, kind in kinds.items()),
            ),
            parameters=(),
            new_slots=(),
            expectations=(GeneratedExpectation(condition=self.condition, sentence="they belong together"),),
            steps=(),
            before=(),
            after=(),
        )

    def verdict(self, fillers: dict[str, Entity]) -> Verdict:
        """Whether some things, by the terminal that they fill, belong together like that."""
        try:
            return Verdict.SATISFIED if evaluate(self.condition, SimpleNamespace(**fillers)) else Verdict.VIOLATED
        except UnknownValue:
            return Verdict.UNKNOWN


@dataclass(kw_only=True, eq=False)
class TerminalCase(Frame):
    """A terminal, held against one thing."""

    target: Entity


@dataclass(kw_only=True, eq=False)
class Situation(Frame):
    """What is going on in a room."""

    described_by: typing.ClassVar[SituationDescription]
    terminals: typing.ClassVar[dict[str, Terminal]] = {}
    """Its own and the inherited ones."""
    relations: typing.ClassVar[tuple[Relation, ...]] = ()
    """The same for how they belong together."""

    next: str | None = slot(varies=True)
    """What usually comes after it."""


@dataclass(frozen=True, kw_only=True)
class SituationDescription:
    """Everything needed to make a :class:`Situation`."""

    name: str = documented("CamelCase, e.g. BreakfastFinished.")
    parent: str | None = documented("A known situation it is a special case of, or null.", default=None)
    summary: str
    new_slots: tuple[NewSlot, ...] = documented("Properties that a terminal needs and no class has.", default=())
    terminals: tuple[Terminal, ...] = documented(
        "What can be seen that tells it from others. Those of the parent are inherited, and need not be repeated."
    )
    relations: tuple[Relation, ...] = documented(
        "How things in different terminals belong together, if they have to. Those of the parent are inherited. "
        "Often none.",
        default=(),
    )
    next: str | None = documented("The situation that usually comes after it, or null.", default=None)
    aims: tuple[str, ...] = documented(
        "What people usually want then: known states of a room, such as tidy. Often none.", default=()
    )
    traits: tuple[Trait, ...] = traits()
    origin: str = "handwritten"

    def make_class(self, parent: type[Situation]) -> type[Situation]:
        fields: list[tuple[str, typing.Any, typing.Any]] = [
            (
                t.name,
                bool | None,
                field(
                    default=t.expected,
                    metadata={"slot": Slot(typical=t.expected, confidence=t.confidence, yes_or_no=True, varies=True)},
                ),
            )
            for t in self.terminals
        ]
        if self.next:
            fields.append(("next", str | None, slot(self.next, 0.5, varies=True)))
        namespace = {
            "__doc__": self.summary,
            "described_by": self,
            "terminals": parent.terminals | {t.name: t for t in self.terminals},
            "relations": tuple(dict.fromkeys([*parent.relations, *self.relations])),
        }
        return dataclasses.make_dataclass(
            self.name, fields, bases=(parent,), namespace=namespace, kw_only=True, eq=False
        )

    def terminal_as_action(self, terminal: Terminal) -> ActionDescription:
        """In the form that the checks for actions understand."""
        condition = terminal.given or "True"
        return ActionDescription(
            name=self.name,
            summary=self.summary,
            roles=(Role(name="target", kind=terminal.kind, prepositions=("",)),),
            parameters=(),
            new_slots=self.new_slots,
            expectations=(GeneratedExpectation(condition=condition, sentence=terminal.name),),
            steps=(),
            before=(),
            after=(),
        )


EMPTY_CHAIRS = Terminal(
    name="people_at_table", kind="Person", place="DiningTable", expected=False, confidence=0.9,
    if_filled="somebody is at the table", if_empty="nobody is at the table",
)  # fmt: skip
USED_DISHES = Terminal(
    name="used_dishes", kind="Item", place="DiningTable", given="target.used == True", confidence=0.9,
    if_filled="there are used dishes on the table", if_empty="there are no used dishes on the table",
)  # fmt: skip


def _together(one: str, other: str, if_apart: str) -> Relation:
    return Relation(condition=f"{one}.location == {other}.location", if_apart=if_apart)


AT_THE_SAME_TABLE = _together("people_at_table", "used_dishes", "nobody sits where the used dishes are")


def _food(name: str, kind: str, words: str, confidence: float) -> Terminal:
    return Terminal(
        name=name, kind=kind, place="DiningTable", confidence=confidence,
        if_filled=f"there is {words} on the table", if_empty=f"there is no {words} on the table",
    )  # fmt: skip


BREAKFAST_FOOD = (
    _food("jam", "JamJar", "jam", 0.7),
    _food("milk", "MilkCarton", "milk", 0.6),
    _food("bread", "BreadBasket", "bread", 0.6),
)

FOOD_WITH_DISHES = (
    _together("jam", "used_dishes", "the jam is not where the used dishes are"),
    _together("milk", "used_dishes", "the milk is not where the used dishes are"),
    _together("bread", "used_dishes", "the bread is not where the used dishes are"),
)

SITUATIONS: tuple[SituationDescription, ...] = (
    SituationDescription(
        name="TableLaid",
        summary="A table is laid, and nobody has started to eat.",
        new_slots=(USED,),
        terminals=(
            Terminal(
                name="clean_dishes", kind="Item", place="DiningTable", given="target.used == False", confidence=0.95,
                if_filled="there are clean dishes on the table", if_empty="there are no clean dishes on the table",
            ),
            dataclasses.replace(USED_DISHES, expected=False),
            dataclasses.replace(EMPTY_CHAIRS, confidence=0.6),
        ),
        relations=(
            _together("used_dishes", "clean_dishes", "there are no used dishes among the clean ones"),
            _together("people_at_table", "clean_dishes", "nobody sits where the clean dishes are"),
        ),
        next="MealInProgress",
    ),
    SituationDescription(
        name="MealInProgress",
        summary="People are at the table and eat.",
        new_slots=(USED,),
        terminals=(
            dataclasses.replace(EMPTY_CHAIRS, expected=True, confidence=0.95),
            dataclasses.replace(USED_DISHES, confidence=0.8),
        ),
        relations=(AT_THE_SAME_TABLE,),
        next="MealFinished",
    ),
    SituationDescription(
        name="BreakfastInProgress",
        parent="MealInProgress",
        summary="People are at the table and have breakfast.",
        terminals=BREAKFAST_FOOD,
        relations=FOOD_WITH_DISHES,
        next="BreakfastFinished",
    ),
    SituationDescription(
        name="MealFinished",
        summary="People have eaten and left, and nobody has cleared the table.",
        new_slots=(USED,),
        terminals=(EMPTY_CHAIRS, USED_DISHES),
        relations=(AT_THE_SAME_TABLE,),
        aims=("cleared", "tidy"),
    ),
    SituationDescription(
        name="BreakfastFinished",
        parent="MealFinished",
        summary="People have had breakfast and left, and nobody has cleared the table.",
        terminals=BREAKFAST_FOOD,
        relations=FOOD_WITH_DISHES,
        aims=("cleared", "tidy"),
    ),
    SituationDescription(
        name="CookingInProgress",
        summary="Somebody is preparing food.",
        new_slots=(USED,),
        terminals=(
            Terminal(
                name="cook", kind="Person", place="Countertop", confidence=0.95,
                if_filled="somebody is at the countertop", if_empty="nobody is at the countertop",
            ),
            Terminal(
                name="used_tools", kind="Item", place="Countertop", given="target.used == True", confidence=0.7,
                if_filled="there are used things on the countertop",
                if_empty="there are no used things on the countertop",
            ),
        ),
        relations=(_together("cook", "used_tools", "nobody is where the used things are"),),
        next="TableLaid",
    ),
    SituationDescription(
        name="MishapHappened",
        summary="Something broke, and nobody has seen to it.",
        new_slots=(BROKEN,),
        terminals=(
            Terminal(
                name="broken_things", kind="Item", given="target.broken == True", confidence=0.95,
                if_filled="something is broken", if_empty="nothing is broken",
            ),
            Terminal(
                name="broken_on_the_floor", kind="Item", place="Floor", given="target.broken == True", confidence=0.7,
                if_filled="it is on the floor", if_empty="it is not on the floor",
            ),
        ),
        aims=("swept", "tidy"),
    ),
)  # fmt: skip
