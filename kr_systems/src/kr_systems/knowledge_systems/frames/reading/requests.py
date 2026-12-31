"""
What an input can say, whoever or whatever wrote it down: things to do, end states, facts and events.
This is all that the interpreter and everything behind it know about an input.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.actions import Action, PickingUp
from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator, Having
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import UnknownActionError
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import Scenario
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value


@dataclass(frozen=True, kw_only=True)
class Request:
    """An action class with what fills its roles."""

    action: type[Action]
    roles: dict[str, Designator] = field(default_factory=dict)
    how: dict[str, Value] = field(default_factory=dict)
    """Further details of the action that are not things, such as the spot to place something at."""
    origin: str | None = None
    """Where the instruction says the target is."""
    origin_of: str = "target"
    """Another role, if it is not the target that comes from there: load the dishwasher with the plate from the table."""

    whereto: str = field(default="", compare=False)
    """The word before the destination, if one was said: a chair can be put at a table, and hardly on it."""
    supposed: dict[str, float] = field(default_factory=dict)
    """The roles that nobody filled and that hold only what is usual, with how sure that is."""

    def __str__(self) -> str:
        return f"{self.action.__name__}({', '.join(f'{k}={v}' for k, v in self.roles.items())})"


@dataclass(frozen=True, kw_only=True)
class Unread:
    """A clause with an unfamiliar verb, taken apart as far as grammar goes."""

    action: str
    """The name the action would have: Wiping for wipe."""
    nouns: dict[str, str]
    """What follows each preposition, with the direct object under an empty string."""
    clause: str
    definite: frozenset[str] = field(default=frozenset(), compare=False)
    """The prepositions whose noun means a certain one, as 'the cup' does."""
    having: dict[str, Having] = field(default_factory=dict)
    """What else is said of the noun behind a preposition: that the cup is red."""
    is_named: bool = False
    """Whether ``action`` is what the words mean together, as with *turn off*, and not made from the verb."""
    besides: tuple[str, ...] = field(default=(), compare=False)
    """What was said and fills no role, such as where the table stands that something is put on."""


@dataclass(frozen=True, kw_only=True)
class Fact:
    """Says how something is now."""

    kind: str
    slot: str
    value: Value
    """For a location, the name of the surface."""
    having: Having = ()
    """What else is said of it, to tell which one it is."""
    is_definite: bool = field(default=False, compare=False)


@dataclass(frozen=True, kw_only=True)
class Happened:
    """Says that something happened, taken apart as far as grammar goes."""

    event: str
    """The name of the event: Falling for fell."""
    nouns: dict[str, str]
    """What follows each preposition, with what it happened to under an empty string."""
    clause: str
    definite: frozenset[str] = field(default=frozenset(), compare=False)


OR = " or "
MOST_AT_ONCE = 50
"""How many things one input may ask for."""


@dataclass(frozen=True, kw_only=True)
class Wish:
    """Asks for an end state instead of an action."""

    scenario: type[Scenario]
    """The general one: a set table."""
    occasion: str | None = None
    """Which special one is meant: for breakfast.  Several, joined by :data:`OR`, if the words leave that open."""
    details: dict[str, str | float] = field(default_factory=dict)
    """Slots that the instruction fills.  A thing goes by the name of its kind."""
    room: str | None = None
    """Which sort of room it is about, if somebody said that."""
    with_guests: bool = False
    """Whether it is for people who come to visit."""


@dataclass(frozen=True, kw_only=True)
class NotRead:
    """A clause that could not be understood, although the rest of the input may be."""

    clause: str
    reason: str


Part = Request | Unread | Wish | Fact | Happened | NotRead


def refuse_impossible(parts: list[Part]) -> None:
    """
    :raises UnknownActionError: for what one hand cannot do, or not in a reasonable time.
    """
    if len(parts) > MOST_AT_ONCE:
        raise UnknownActionError(f"That is {len(parts)} things to do, and I take on {MOST_AT_ONCE} at most at a time.")
    for before, after in itertools.pairwise(parts):
        if isinstance(before, Request) and before.action is PickingUp and _is_other_pick(before, after):
            raise UnknownActionError("I have one hand, so I cannot hold several things. Say where to put them.")


def _is_other_pick(before: Request, after: Part) -> bool:
    """Whether two requests come from picking up several things at once."""
    if not isinstance(after, Request) or after.action is not PickingUp:
        return False
    return before.roles["target"].kind == after.roles["target"].kind and before.roles != after.roles
