"""
What some things are like at one moment.  An action or an event links two such views, before and after,
and what it changes is what differs between them.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.frame import Belief, Frame, Status
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value


@dataclass(frozen=True, kw_only=True)
class Held:
    """What a slot holds at that moment, and why."""

    value: Value | Frame | None
    belief: Belief


NOTHING = Held(value=None, belief=Belief(status=Status.UNKNOWN, confidence=0.0))


@dataclass(frozen=True, kw_only=True)
class Change:
    """One slot that is different afterwards."""

    thing: Frame
    slot: str
    before: Held
    after: Held

    @property
    def is_guess(self) -> bool:
        """Whether nobody can tell yet, and it is only likely."""
        return self.after.belief.status is Status.DEFAULT

    def in_words(self, word: typing.Callable[[Value | Frame | None], str]) -> str:
        """
        :param word: what to call a thing or a value.
        """
        return f"{word(self.thing)}.{self.slot}: {word(self.before.value)} becomes {word(self.after.value)}"


@dataclass(frozen=True, kw_only=True)
class View:
    held: dict[tuple[Frame, str], Held]

    @classmethod
    def of(cls, things: typing.Iterable[Frame]) -> View:
        return cls(
            held={
                (thing, slot): Held(value=getattr(thing, slot, None), belief=belief)
                for thing in things
                for slot, belief in thing.beliefs.items()
                if slot not in thing.shares  # the whole has it as well
            }
        )

    def restore(self) -> None:
        """Have the things believe again what they did at that moment."""
        for (thing, slot), held in self.held.items():
            setattr(thing, slot, held.value)
            thing.beliefs[slot] = held.belief

    def changes_to(self, later: View) -> tuple[Change, ...]:
        """What is different in a later view of the same things."""
        found = []
        for (thing, slot), after in later.held.items():
            before = self.held.get((thing, slot), NOTHING)
            if before.value is not after.value and before.value != after.value:
                found.append(Change(thing=thing, slot=slot, before=before, after=after))
        return tuple(found)
