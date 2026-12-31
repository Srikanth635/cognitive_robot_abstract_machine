"""
Frames for how a room should be, such as tidy.  Like any frame, such a goal has slots with defaults,
for instance where used dishes go, and can be a special case of another.  Its rules are expectations
about every thing of some kind.  What is to be done follows from the rules that are broken, so another
sort of state takes another description, and no code.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.background import Trait, traits
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item, Surface
from kr_systems.knowledge_systems.frames.frame_classes.events import BROKEN, CLEAN, USED, WHOLE
from kr_systems.knowledge_systems.frames.frame_classes.expectations import Verdict
from kr_systems.knowledge_systems.frames.frame_classes.expressions import evaluate
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame, UnknownValue
from kr_systems.knowledge_systems.frames.frame_classes.generated import (
    ActionDescription,
    Argument,
    GeneratedExpectation,
    NewSlot,
    RepairBy,
    Role,
)
from kr_systems.knowledge_systems.frames.frame_classes.records import documented
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import Scenario, Wanted
from kr_systems.knowledge_systems.frames.frame_classes.slots import slot


@dataclass(frozen=True, kw_only=True)
class Rule:
    """Something that has to be the case for every one of a kind."""

    name: str | None = documented(
        "snake_case. A rule replaces the inherited one of the same name. Null if it has none.", default=None
    )
    kind: str = documented("The most general known class it holds for. Every one of these in the room is the target.")
    partner: str | None = documented(
        "The most general known class of a second thing, called partner, if the rule is about two of them. It then "
        "has to hold for every pair. Null for most rules.",
        default=None,
    )
    given: str | None = documented("An expression that says to which of them it applies, or null.", default=None)
    if_unknown: bool = documented("Whether it applies as long as nobody can tell if 'given' holds.", default=True)
    expectation: GeneratedExpectation = documented(
        "Written over target, home, which is where a thing is kept, partner, and the slots of the state."
    )


@dataclass(frozen=True, kw_only=True)
class GoalSlot:
    """A surface that a goal leaves open, so that its rules can speak of it."""

    name: str = documented("snake_case, e.g. dish_place. What is called place says to which surface it is limited.")
    kind: str = documented("The class of surface that it can be, e.g. Surface.", default=Surface.__name__)
    typical: str | None = documented("The class of surface that it usually is, or null.", default=None)
    confidence: float = documented("0 to 1, how sure that is.", default=0.5)
    filled_by: str | None = documented(
        "A terminal of a situation. If that is going on, this is where the things are that fill it. Or null.",
        default=None,
    )


@dataclass(kw_only=True, eq=False)
class RuleCase(Frame):
    """A rule, held against one thing."""

    rule: Rule
    target: Entity
    home: Surface | None = None
    """Where such a thing is usually kept."""
    partner: Entity | None = None
    """The other thing, if the rule is about two."""
    slots: dataclasses.InitVar[dict[str, Surface | None] | None] = None
    """Those of the goal, which the rule can name like its own."""

    def __post_init__(self, slots: dict[str, Surface | None] | None) -> None:
        super().__post_init__()
        for name, value in (slots or {}).items():
            setattr(self, name, value)

    @property
    def applies(self) -> bool:
        """Whether the rule is about this thing at all."""
        try:
            return self.rule.given is None or bool(evaluate(self.rule.given, self))
        except UnknownValue:
            return self.rule.if_unknown

    @property
    def verdict(self) -> Verdict:
        return self.rule.expectation.check(self).verdict if self.applies else Verdict.SATISFIED


@dataclass(frozen=True, kw_only=True)
class StateDescription:
    """Everything needed to make a :class:`RoomState`."""

    word: str = documented("One word in lower case that stands for it, e.g. tidy.")
    parent: str | None = documented(
        "The word for a known state that it is a special case of, or null. Slots and rules are inherited, except "
        "what is given here under the same name.",
        default=None,
    )
    summary: str
    phrases: tuple[str, ...] = documented(
        "Other ways to ask for it, or to say that it is missing, in lower case and without punctuation, "
        "e.g. 'clean up' or 'the kitchen is messy'. Often none.",
        default=(),
    )
    new_slots: tuple[NewSlot, ...] = documented("Properties that a rule needs and no class has.", default=())
    slots: tuple[GoalSlot, ...] = documented("What the rules leave open. Often none.", default=())
    rules: tuple[Rule, ...] = documented("In the order in which they are best seen to.")
    traits: tuple[Trait, ...] = traits()
    origin: str = "handwritten"

    @property
    def class_name(self) -> str:
        return f"{self.word.capitalize()}Room"

    def completed_by(self, general: StateDescription) -> StateDescription:
        """The same with everything it inherits, except what it says itself under the same name."""
        slots = {slot.name: slot for slot in (*general.slots, *self.slots)}
        own = {rule.name: rule for rule in self.rules if rule.name}
        rules = [own.pop(rule.name, rule) if rule.name else rule for rule in general.rules]
        rules += [rule for rule in self.rules if rule.name is None or rule.name in own]
        new_slots = dict.fromkeys([*general.new_slots, *self.new_slots])
        return dataclasses.replace(self, slots=tuple(slots.values()), rules=tuple(rules), new_slots=tuple(new_slots))

    def rule_as_action(self, rule: Rule) -> ActionDescription:
        """In the form that the checks for actions understand."""
        given = GeneratedExpectation(condition=rule.given, sentence="it applies") if rule.given else None
        return ActionDescription(
            name=self.class_name,
            summary=self.summary,
            roles=(
                Role(name="target", kind=rule.kind, prepositions=("",)),
                Role(name="home", kind=Surface.__name__, prepositions=("at",)),
                *([Role(name="partner", kind=rule.partner, prepositions=())] if rule.partner else []),
                *(Role(name=slot.name, kind=slot.kind, prepositions=()) for slot in self.slots),
            ),
            parameters=(),
            new_slots=self.new_slots,
            expectations=(rule.expectation, *([given] if given else [])),
            steps=(),
            before=(),
            after=(),
        )

    def make_class(
        self, kinds: typing.Callable[[str], type[Entity]], parent: type[RoomState] | None = None
    ) -> type[RoomState]:
        """A class for it, given a way to look up entity classes."""
        fields = [
            (s.name, kinds(s.kind) | None, slot(kinds(s.typical) if s.typical else None, s.confidence))
            for s in self.slots
        ]
        whole = self.completed_by(parent.described_by) if parent else self
        return dataclasses.make_dataclass(
            self.class_name,
            fields,
            bases=(parent or RoomState,),
            namespace={"__doc__": self.summary, "described_by": whole},
            kw_only=True,
            eq=False,
        )


@dataclass(kw_only=True, eq=False)
class RoomState(Scenario):
    """How a room should be."""

    described_by: typing.ClassVar[StateDescription]
    """Including what is inherited."""

    place: Surface | None = slot()
    """The surface that it is limited to, or the whole room if there is none."""

    @property
    def wanted(self) -> list[Wanted]:
        """No certain things are needed.  The rules are about whatever is there."""
        return []


AT_HOME = GeneratedExpectation(
    condition="target.held == False and target.location == home",
    sentence="it is where such things are kept",
    otherwise=RepairBy(action="Placing", target="target", others=(Argument(name="destination", value="home"),)),
)
IS_WITH_DISHES = GeneratedExpectation(
    condition="target.held == False and target.location == dish_place",
    sentence="it is where used dishes go",
    otherwise=RepairBy(action="Placing", target="target", others=(Argument(name="destination", value="dish_place"),)),
)
IS_CLEAN = GeneratedExpectation(
    condition="target.clean == True", sentence="it is clean", otherwise=RepairBy(action="Wiping", target="target")
)

STATES: tuple[StateDescription, ...] = (
    StateDescription(
        word="tidy",
        summary="Everything is where it is usually kept, used dishes are with the other ones to be washed, nothing "
        "broken is lying about, and all surfaces are clean.",
        phrases=(
            "tidy up", "clean up", "tidy the kitchen", "clean the kitchen", "clean up the kitchen",
            "tidy up the kitchen", "the kitchen is messy", "the kitchen is a mess", "the kitchen is untidy",
        ),
        new_slots=(BROKEN, CLEAN, USED),
        slots=(GoalSlot(name="dish_place", typical="Sink", confidence=0.8),),
        rules=(
            Rule(name="broken", kind=Item.__name__, expectation=WHOLE),
            Rule(
                name="used", kind=Item.__name__, given="target.used == True",
                if_unknown=False, expectation=IS_WITH_DISHES,
            ),
            Rule(
                name="kept", kind=Item.__name__, given="target.used != True and target.broken == False",
                expectation=AT_HOME,
            ),
            Rule(name="surfaces", kind=Surface.__name__, expectation=IS_CLEAN),
        ),
    ),
    StateDescription(
        word="cleared",
        parent="tidy",
        summary="After a meal, everything on the table is back where it belongs, and the table is clean.",
        phrases=(
            "clean up", "clear up", "clear the table", "clear up the table", "clear away the dishes",
            "clean up after breakfast", "clear up after breakfast", "clean up after dinner", "clear up after dinner",
        ),
        slots=(GoalSlot(name="place", typical="DiningTable", confidence=0.9, filled_by="used_dishes"),),
        rules=(),
    ),
    StateDescription(
        word="swept",
        parent="tidy",
        summary="After something broke, the pieces are gone, and the place where they lay is clean.",
        phrases=(
            "clean up", "clear up", "sweep up", "clean up the mess", "clear up the mess", "clean up the pieces",
        ),
        slots=(GoalSlot(name="place", typical="Floor", confidence=0.7, filled_by="broken_things"),),
        rules=(),
    ),
)  # fmt: skip
