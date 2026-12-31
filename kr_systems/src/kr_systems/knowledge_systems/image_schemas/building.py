"""Makes objects of what was said, with what follows from it by the laws."""

from __future__ import annotations

import typing
from collections.abc import Mapping

from kr_systems.knowledge_systems.image_schemas.events import Event, Scene
from kr_systems.knowledge_systems.image_schemas.playing import Fact, Move, Played, Said, above, causes, implied, played
from kr_systems.knowledge_systems.image_schemas.schemas import (
    RELATIONS,
    TOGETHER,
    ImageSchema,
    Law,
    SourcePathGoal,
)


def build(name: str, said: Said, things: Mapping[str, typing.Any], said_by: str | None) -> Event:
    """:param things: what the participants are, by the names that the model uses.  One that is left out is its name."""
    participants = {each: things.get(each, each) for each in said.participants}
    return _Builder(said, Event(name=name, participants=participants, kinds=dict(said.participants), said_by=said_by)).build()


class _Builder:
    def __init__(self, said: Said, event: Event):
        self.said, self.event, self.played = said, event, played(said)
        self.relations: list[dict[Fact, ImageSchema]] = []
        self.movements: list[dict[str, SourcePathGoal]] = []

    def build(self) -> Event:
        for number, scene in enumerate(self.played):
            self.relations.append(self._relations(number, scene))
            self.movements.append(self._movements(number, scene))
            self.event.scenes.append(
                Scene(
                    number=number,
                    words=scene.said.words,
                    schemas=[*self.relations[-1].values(), *self.movements[-1].values()],
                    said_by=self.event.said_by,
                )
            )
        for number, scene in enumerate(self.played):
            self._end(number)
            self._in_and_out(number)
            self._why_it_moves(number, scene)
            self._why_it_begins(number)
        return self.event

    # What holds -------------------------------------------------------------------------------------

    def _relations(self, number: int, scene: Played) -> dict[Fact, ImageSchema]:
        before = self.relations[-1] if self.relations else {}
        everything: dict[Fact, Law | None] = {**implied(self.said, scene.facts), **dict.fromkeys(scene.facts)}
        return {
            fact: before[fact] if fact in before and fact not in scene.said.begins else self._made(RELATIONS[fact.schema], number, fact.first, fact.second, law)
            for fact, law in everything.items()
        }

    def _movements(self, number: int, scene: Played) -> dict[str, SourcePathGoal]:
        found = {}
        for name, (move, law) in scene.moving.items():
            made = self._made(
                SourcePathGoal, number, name, move.goal, law, start=self._thing(move.start), way=move.way, falls=causes(self.said, scene, name) == "its weight"
            )
            made.ends = number + 1 if number + 1 < len(self.played) else None
            found[name] = made
        return found

    def _made(self, kind: type[ImageSchema], number: int, first: str, second: str | None, law: Law | None, **more: typing.Any) -> typing.Any:
        return kind(
            locatum=self._thing(first), relatum=self._thing(second), named=(first, second), begins=number, follows_from=law, said_by=self.event.said_by, **more
        )  # fmt: skip

    def _thing(self, name: str | None) -> typing.Any:
        return None if name is None else self.event.participants[name]

    def _end(self, number: int) -> None:
        if number:
            now = set(map(id, self.relations[number].values()))
            for each in self.relations[number - 1].values():
                if id(each) not in now:
                    each.ends = number

    # What needs what ----------------------------------------------------------------------------------

    def _in_and_out(self, number: int) -> None:
        """A movement goes into what the mover is in afterwards, and out of what it is not in any more."""
        if not number:
            return
        before, now = self.relations[number - 1], self.relations[number]
        for fact in [each for each in now if each.schema == "Containment" and before.get(each) is not now[each]]:
            self._goes(number, fact, "goal")
        for fact in [each for each in before if each.schema == "Containment" and now.get(each) is not before[each]]:
            self._goes(number, fact, "start")

    def _goes(self, number: int, fact: Fact, side: str) -> None:
        container, movement = self._thing(fact.second), self._brings_about(number, fact.first, fact.second, side)
        if movement is None:
            return
        (movement.into if side == "goal" else movement.out_of).append(container)
        opening = Fact("Opening", fact.second, None)
        if (open_ := self.relations[number].get(opening) or self.relations[number - 1].get(opening)) is not None:
            _needs(movement, open_)
        tilted = Fact("Tilted", fact.second, None)
        if side == "start" and movement.falls and (tipped := self.relations[number].get(tilted) or self.relations[number - 1].get(tilted)) is not None:
            _needs(movement, tipped)

    def _brings_about(self, number: int, name: str, other: str | None, side: str = "goal") -> SourcePathGoal | None:
        """
        The movement of something that led to a scene.  That is the one in the scene before, but models often say what a movement leads to together with the movement, and then it
        is the one in the scene itself.
        """
        earlier, now = self.movements[number - 1].get(name), self.movements[number].get(name)
        if now is not None and other is not None:
            aims_at = now.named[1] if side == "goal" else self.played[number].moving[name][0].start
            if aims_at == other:
                return now
        return earlier or now

    def _opened_by(self, number: int, container: str) -> SourcePathGoal | None:
        """The movement of its door or lid, and else that of any thing before that of a hand."""
        moving = {**self.movements[number], **self.movements[number - 1]}
        near = {name for each in (*self.relations[number], *self.relations[number - 1]) if container in each[1:] for name in each[1:]}
        by_nearness = sorted(moving, key=lambda name: (self.said.participants[name].moves_by_itself, name not in near))
        return moving[by_nearness[0]] if by_nearness else None

    def _why_it_moves(self, number: int, scene: Played) -> None:
        for name, movement in self.movements[number].items():
            why = causes(self.said, scene, name)
            if why == "its weight":
                over = above([*scene.facts, *scene.before], Move(name, scene.moving[name][0].start, movement.named[1]))
                if over is not None:
                    _needs(movement, self.relations[number].get(over) or self.relations[number - 1][over])
            elif why in scene.moving:
                _needs(movement, self.movements[number][why])
                for fact, relation in (*self.relations[number].items(), *self.relations[max(number - 1, 0)].items()):
                    if {fact.first, fact.second} == {name, why} and relation.follows_from is None:
                        _needs(movement, relation)
                        break

    def _why_it_begins(self, number: int) -> None:
        """Things come together because one of them has moved there, and are held because they touched."""
        for fact, relation in self.relations[number].items():
            if not number or relation.begins != number:
                continue
            pair = {fact.first, fact.second}
            touched = [each for other, each in self.relations[number - 1].items() if other.isa(*TOGETHER) and {other.first, other.second} == pair and other != fact]
            if fact.isa(*TOGETHER) and touched:
                _needs(relation, touched[0])
                continue
            if fact.schema == "Link":  # the hand goes to the thing before the thing goes with the hand
                moved = self.movements[number - 1].get(fact.second) or self.movements[number].get(fact.second)
            else:
                moved = None
            moved = moved or self._brings_about(number, fact.first, fact.second) or (fact.second and self._brings_about(number, fact.second, fact.first))
            if not moved and fact.schema == "Opening":
                moved = self._opened_by(number, fact.first)
            if moved:
                _needs(relation, moved)


def _needs(one: ImageSchema, needed: ImageSchema) -> None:
    """Nothing can be a condition of itself, also not by way of others."""
    if needed not in one.requires and not _leads_to(one, needed):
        one.requires.append(needed)
        needed.enables.append(one)


def _leads_to(one: ImageSchema, needed: ImageSchema) -> bool:
    return needed is one or any(_leads_to(one, each) for each in needed.requires)
