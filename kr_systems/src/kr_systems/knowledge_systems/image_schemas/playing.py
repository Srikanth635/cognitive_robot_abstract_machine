"""
An answer as it was said, and what follows from it when it is played through from the first scene to the last.  It works on names only; ``building.py`` makes objects of it.
"""

from __future__ import annotations

import typing
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.image_schemas.schemas import (
    CONTAINMENT_IS_TRANSITIVE,
    CONTENTS_MOVE_ALONG,
    HELD_IS_SUPPORTED,
    LINKED_MOVE_ALONG,
    PARTS_MOVE_ALONG,
    RELATIONS,
    SUPPORTED_MOVE_ALONG,
    TOGETHER,
    Contact,
    Law,
)
from kr_systems.knowledge_systems.image_schemas.words import Kind, Way

NONE = "none"
RELEASE = "that nothing pushes it any more"
"""Such as a button that springs back.  Johnson calls it the removal of restraint."""


class Fact(typing.NamedTuple):
    """One relation that holds, by names."""

    schema: str
    first: str
    second: str | None

    def __str__(self) -> str:
        return f"{self.schema}({', '.join(filter(None, self[1:]))})"

    def isa(self, *kinds: type) -> bool:
        return issubclass(RELATIONS[self.schema], kinds)


class Move(typing.NamedTuple):
    mover: str
    start: str | None
    goal: str | None
    way: Way = Way.PATH


@dataclass(kw_only=True)
class SaidScene:
    words: str
    begins: list[Fact]
    ends: list[Fact]
    moves: list[Move]


@dataclass(kw_only=True)
class Said:
    """What a model said of an event."""

    found: str
    participants: dict[str, Kind]
    at_start: list[Fact]
    scenes: list[SaidScene]


@dataclass(kw_only=True)
class Played:
    """One scene with everything that holds in it."""

    facts: list[Fact]
    before: list[Fact]
    """What held in the scene before."""
    said: SaidScene
    moving: dict[str, tuple[Move, Law | None]] = field(default_factory=dict)
    """Everything that moves, with the movement that it goes along with and why.  None if it was said to move itself."""


def played(said: Said) -> list[Played]:
    facts, scenes = list(dict.fromkeys(said.at_start)), []
    for scene in said.scenes:
        before = facts
        facts = [each for each in facts if each not in scene.ends]
        facts += [each for each in dict.fromkeys(scene.begins) if each not in facts]
        scenes.append(Played(facts=facts, before=before, said=scene, moving=_moving(said, [*facts, *_put_down(scene)], scene.moves)))
    return scenes


def _put_down(scene: SaidScene) -> list[Fact]:
    """What is let go of in the same scene in which it gets somewhere.  It still went there with the hand."""
    arrives = {each.first for each in scene.begins if each.isa(*TOGETHER)}
    return [each for each in scene.ends if each.schema == "Link" and arrives & set(each[1:])]


def _moving(said: Said, facts: Collection[Fact], moves: Iterable[Move]) -> dict[str, tuple[Move, Law | None]]:
    found: dict[str, tuple[Move, Law | None]] = {each.mover: (each, None) for each in moves}
    places = {name for name, kind in said.participants.items() if kind is Kind.PLACE}  # a coat that hangs on a hook does not take the hook along
    for move in [each for each, _ in found.values()]:
        for name, law in along(facts, move.mover, but_not={move.goal, *places, *_held_fast(said, facts, move, found)}):
            found.setdefault(name, (move, law))
    return found


def _held_fast(said: Said, facts: Collection[Fact], move: Move, moving: Collection[str]) -> set[str]:
    """What another hand holds while something is turned against it, such as the jar when its lid is unscrewed, and that hand."""
    if move.way is not Way.TURN:
        return set()
    still = {name for name, kind in said.participants.items() if kind.moves_by_itself and name not in moving}
    return still | {name for each in facts if each.schema == "Link" and still & set(each[1:]) for name in each[1:]} - set(moving)


def along(facts: Collection[Fact], carrier: str, but_not: Collection[str | None] = ()) -> Iterator[tuple[str, Law]]:
    """
    Everything that goes where something goes, also by way of others, and by which law.

    :param but_not: what stays where it is, such as where it goes.  A hand that reaches for a cup and grips it does not move the cup yet.
    """
    seen, ahead = {carrier, *but_not}, [carrier]
    while ahead:
        now = ahead.pop(0)
        for other, law in _next_to(facts, now):
            if other not in seen:
                seen.add(other)
                ahead.append(other)
                yield other, law


def _next_to(facts: Collection[Fact], name: str) -> Iterator[tuple[str, Law]]:
    laws = {"Containment": CONTENTS_MOVE_ALONG, "Support": SUPPORTED_MOVE_ALONG, "PartWhole": PARTS_MOVE_ALONG, "Link": LINKED_MOVE_ALONG}
    for fact in facts:
        if fact.schema in laws and fact.second == name:
            yield fact.first, laws[fact.schema]
        elif fact.schema == "Link" and fact.first == name:
            yield fact.second, LINKED_MOVE_ALONG


def nested(facts: Collection[Fact]) -> list[Fact]:
    """Containments that follow from others, since what is in something that is in a container is in that too."""
    inside = [each for each in facts if each.schema == "Containment"]
    found: list[Fact] = []
    for fact in inside:
        ahead = [fact.second]
        while ahead:
            now = ahead.pop()
            for outer in inside:
                deeper = Fact("Containment", fact.first, outer.second)
                if outer.first == now and deeper not in found and outer.second != fact.first:
                    found.append(deeper)
                    ahead.append(outer.second)
    return found


def held_up(said: Said, facts: Collection[Fact]) -> list[Fact]:
    """What is supported by the hand that holds it, since nothing else carries it.  To lift something only changes what supports it."""
    carried = {each.first for each in facts if each.schema in ("Support", "PartWhole")}
    found = []
    for link in [each for each in facts if each.schema == "Link"]:
        for hand, thing in (link[1:], link[:0:-1]):
            if said.participants[hand].moves_by_itself and not said.participants[thing].moves_by_itself and thing not in carried:
                found.append(Fact("Support", thing, hand))
    return found


def implied(said: Said, facts: Collection[Fact]) -> dict[Fact, Law]:
    """Relations that nobody said, and the law by which each follows."""
    return {**dict.fromkeys(nested(facts), CONTAINMENT_IS_TRANSITIVE), **dict.fromkeys(held_up(said, facts), HELD_IS_SUPPORTED)}


def causes(said: Said, scene: Played, name: str) -> str | None:
    """What makes something move: ``itself``, the name of what carries or pushes it, ``its weight``, :data:`RELEASE`, or None if nothing does."""
    move, law = scene.moving[name]
    if said.participants[name].moves_by_itself:
        return "itself"
    driven = {each for each in scene.moving if said.participants[each].moves_by_itself}
    facts = [*scene.facts, *_put_down(scene.said)]
    by: dict[str, str] = {}
    ahead = list(driven)
    while ahead:
        now = ahead.pop(0)
        pushed = [
            other for fact in facts if fact.isa(Contact) and now in fact[1:] for other in fact[1:] if other != now and other in {each.mover for each in scene.said.moves}
        ]
        pushed += [each.goal for each in scene.said.moves if each.mover == now and any(each.goal == other.mover for other in scene.said.moves)]
        for other in [*(each for each, _ in _next_to(facts, now)), *pushed]:
            if other not in driven:
                driven.add(other)
                by[other] = now
                ahead.append(other)
    if name in by:
        return by[name]
    if law is not None:
        return move.mover
    if any(each.schema == "Compulsion" and each.first == name for each in scene.said.ends):
        return RELEASE
    came_off = any(each.schema == "PartWhole" and each.first == name for each in scene.said.ends)
    return "its weight" if came_off or above([*scene.facts, *scene.before], move) else None


def above(facts: Collection[Fact], move: Move) -> Fact | None:
    """What says that something falling would get to its goal."""
    over = {move.mover, move.start, *(each.second for each in facts if each.first == move.mover and each.schema in ("Containment", "Support"))}
    return next((each for each in facts if each.schema == "Above" and each.first in over and each.second == move.goal), None)
