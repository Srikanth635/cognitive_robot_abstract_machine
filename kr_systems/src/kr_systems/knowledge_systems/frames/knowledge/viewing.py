"""
The frames for what kinds of things look like from each side.  Nobody has to describe them: they follow from the frame
of the kind, a new one included, and what is seen of such things from there shifts them.
"""

from __future__ import annotations

import typing
from collections.abc import Iterable
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item
from kr_systems.knowledge_systems.frames.frame_classes.looks import outline
from kr_systems.knowledge_systems.frames.frame_classes.sides import OUTLINE, SIDE_VIEWS, SideView
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase


@dataclass(frozen=True, kw_only=True)
class Turn:
    """What it takes over, and what one would expect to see, if one went from one side of a thing to another."""

    side: str
    kept: dict[str, Value]
    """What was seen already.  The frames for both sides have these terminals in common."""
    expected: dict[str, Slot]
    """What cannot be told so far, with what is usual."""

    def in_words(self) -> str:
        return ", ".join(f"{name} {slot}" for name, slot in self.expected.items()) or "nothing new"

    def __str__(self) -> str:
        return f"{SIDE_VIEWS[self.side].words()}: {self.in_words()}"


class Viewing:
    def __init__(self, knowledge: KnowledgeBase):
        self._knowledge = knowledge
        self._views: dict[tuple[str, str], type[SideView]] = {}
        self._looks: dict[tuple[str, str | None, str | None], dict[str, Slot]] = {}
        self._state: tuple[int, int] | None = None

    def view(self, kind: str, side: str) -> type[SideView]:
        """The frame for one side of a kind of thing, a special case of the one for its parent."""
        self._forget_if_changed()
        if (kind, side) not in self._views:
            general = SIDE_VIEWS[side]
            if kind == Item.__name__:
                parent = general
            else:
                parent = self.view(self._knowledge.kind(kind).__base__.__name__, side)
            self._views[kind, side] = general.of(kind, parent, self._outline(kind, side))
        return self._views[kind, side]

    def looks(self, kind: str, side: str | None, context: str | None) -> dict[str, Slot]:
        """Every terminal that something of a kind has when it is seen from there, with what is usual."""
        self._forget_if_changed()
        if (kind, side, context) not in self._looks:
            of_kind = self._knowledge.slots(self._knowledge.kind(kind), context)
            if side is not None:
                view = self.view(kind, side)
                of_kind = {name: slot for name, slot in of_kind.items() if view.shows(name)}
                of_kind[OUTLINE] = self._knowledge.slots(view, context)[OUTLINE]
            self._looks[kind, side, context] = of_kind
        return self._looks[kind, side, context]

    def turn(self, kind: str, seen: dict[str, Value], side: str, context: str | None) -> Turn:
        """
        What going to another side would show.

        :param seen: what is known of its looks, without the outline.
        """
        there = self.looks(kind, side, context)
        kept = {name: value for name, value in seen.items() if name in there}
        elsewhere = {name for view in SIDE_VIEWS.values() if view.side != side for name in view.hides}
        names = [OUTLINE, *(name for name in there if name in elsewhere and name not in kept)]
        return Turn(side=side, kept=kept, expected={n: there[n] for n in names if there[n].typical is not None})

    def side_to_tell(self, one: str, other: str, sides: Iterable[str], context: str | None) -> tuple[Turn, Turn] | None:
        """
        Another side from which two kinds look different, although nothing told them apart so far.

        :param sides: those from which it was seen.
        """
        tolerance = self._knowledge.settings.learning.tolerance
        for side in SIDE_VIEWS:
            if side in sides:
                continue
            turns = [self.turn(kind, {}, side, context) for kind in (one, other)]
            mine, its = (turn.expected for turn in turns)
            if any(_differ(mine[name].typical, its[name].typical, tolerance) for name in mine.keys() & its.keys()):
                return turns[0], turns[1]
        return None

    def _outline(self, kind: str, side: str) -> Slot:
        """What the usual forms of such things look like from there."""
        known: type[Entity] = self._knowledge.kind(kind)
        form = self._knowledge.slots(known).get("form")
        found: dict[Value, float] = {}
        for usual, sure in (form.usual if form else {}).items():
            if shown := outline(usual, side):
                found[shown] = found.get(shown, 0.0) + sure
        if not found:
            return Slot(name=OUTLINE)
        (typical, sure), *others = found.items()
        return Slot(name=OUTLINE, typical=typical, confidence=sure, alternatives=tuple(others))

    def _forget_if_changed(self) -> None:
        state = (self._knowledge.version, self._knowledge.recorded)
        if state != self._state:
            self._views, self._looks, self._state = {}, {}, state


def _differ(one: Value, other: Value, tolerance: float) -> bool:
    if isinstance(one, float) and isinstance(other, float):
        return abs(one - other) > tolerance * max(abs(one), abs(other))
    return one != other
