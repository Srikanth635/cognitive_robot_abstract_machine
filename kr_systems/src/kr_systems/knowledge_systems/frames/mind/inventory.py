"""
Everything that is known to be in the room, as frames.
"""

from __future__ import annotations

import contextlib
import typing
from collections.abc import Iterator
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item, Person, Surface
from kr_systems.knowledge_systems.frames.frame_classes.frame import Status
from kr_systems.knowledge_systems.frames.knowledge.imagination import Imagination

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.mind.mind import Mind


@dataclass(kw_only=True)
class Inventory:
    mind: Mind

    def surfaces(self, kind: type[Entity], imagination: Imagination) -> list[Surface]:
        mind = self.mind
        found = []
        for place in mind.world.surfaces:
            if issubclass(mind.knowledge.kind_or_new(place, Surface), kind):
                surface = imagination.the(place, Surface)
                mind.believer.update_thing(surface, imagination)
                found.append(surface)
        return found

    def items(self, kind: type[Entity], imagination: Imagination) -> list[Item]:
        mind, found = self.mind, []
        for name, where in mind.scene.things.items():
            if issubclass(mind.knowledge.kind_or_new(where.kind, Item), kind):
                designator = mind.grounder.designator(name) or Designator(kind=where.kind, tag=name, is_fixed=True)
                thing = imagination.thing(designator, Item)
                with self.meaning(designator, name):
                    mind.believer.update_thing(thing, imagination)
                if where.spot:
                    thing.observe("seat", where.spot.partition(",")[0])
                found.append(thing)
        return found

    def people(self, imagination: Imagination) -> list[Person]:
        found = []
        for someone in self.mind.world.people or ():
            person = imagination.thing(Designator(kind=Person.__name__, tag=someone.name, is_fixed=True), Person)
            person.individual = someone.name
            if someone.at:
                place = imagination.the(self.mind.world.name_of(someone.at), Surface)
                person.believe("location", place, Status.OBSERVED, someone.confidence)
            if someone.seat:
                person.believe("seat", someone.seat, Status.OBSERVED, someone.confidence)
            found.append(person)
        return found

    @contextlib.contextmanager
    def meaning(self, designator: Designator, name: str) -> Iterator[None]:
        """
        A designator stands for an individual for as long as this lasts.  Afterwards the individual
        is free to be used for something else, such as a sponge to wipe with.
        """
        grounder = self.mind.grounder
        is_new = grounder.designator(name) is None
        if is_new:
            grounder.bind(designator, name)
        try:
            yield
        finally:
            if is_new:
                grounder.release(name)
