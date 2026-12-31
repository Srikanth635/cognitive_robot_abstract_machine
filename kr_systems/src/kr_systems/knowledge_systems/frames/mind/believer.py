"""
Tells the things of a task what is believed of them: what was seen or said, and otherwise what is usual.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.boundary.beliefs import BelievedWorld
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item, Robot, Substance, Surface
from kr_systems.knowledge_systems.frames.frame_classes.frame import Status
from kr_systems.knowledge_systems.frames.frame_classes.parts import Part as PhysicalPart
from kr_systems.knowledge_systems.frames.frame_classes.scenes import Scene
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.evidence import agree
from kr_systems.knowledge_systems.frames.knowledge.imagination import Imagination
from kr_systems.knowledge_systems.frames.mind.grounding import Grounder
from kr_systems.knowledge_systems.frames.mind.memory import Memory

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.mind.news import NewsDesk


@dataclass(kw_only=True)
class Believer:
    knowledge: KnowledgeBase
    world: BelievedWorld
    scene: Scene
    memory: Memory
    grounder: Grounder
    news_desk: NewsDesk
    doubts: dict[tuple[str, str], str] = field(default_factory=dict)
    """Observations that were too uncertain to be believed, in words."""

    def update(self, imagination: Imagination) -> None:
        """Tell the imagined things what the robot currently sees and feels."""
        imagination.recognise()
        for thing in list(imagination.things.values()):
            self.update_thing(thing, imagination)

    def update_thing(self, thing: Entity, imagination: Imagination) -> None:
        if isinstance(thing, Robot):
            if self.world.robot_at:
                thing.observe("location", imagination.the(self.world.robot_at, Surface))
            elif thing.location is None:  # it is somewhere, and that is not where it is needed
                thing.believe("location", Surface(), Status.DEFAULT, 0.0)
            if self.world.held or not self.world.is_assumed:
                thing.observe("hand_empty", self.world.held is None)
        elif isinstance(thing, Surface):
            self.news_desk.pass_on(thing, imagination)
            self._pass_on(thing, imagination)
            if self.scene.has_seen(thing.kind):
                thing.observe("clear", self.scene.room[thing.kind])
        elif isinstance(thing, Item):
            self.update_item(thing, imagination)
        elif isinstance(thing, Substance):
            self.news_desk.pass_on(thing, imagination)
        elif isinstance(thing, PhysicalPart) and thing.whole:
            thing.individual = self.memory.parts.get((thing.whole.label, thing.name))
            self._pass_on(thing, imagination)

    def update_item(self, item: Item, imagination: Imagination) -> None:
        self.news_desk.pass_on(item, imagination)
        for slot, value in item.designator.having if item.designator else ():
            if slot in item.beliefs and item.is_assumed(slot):
                item.believe(slot, value, Status.STATED)
        item.individual = self.individual_for(item)
        held = self.world.held is not None and self.world.held.name == item.individual
        if held or not self.world.is_assumed:
            item.observe("held", held)
        place = self.scene.place_of(item.individual)
        if place and self._is_likelier_elsewhere(item):
            self._believe_default(item, "location", place, self.scene.things[item.individual].confidence, imagination)
            place = None
        elif place:
            where = self.scene.things[item.individual]
            status = Status.STATED if where.is_hearsay else Status.OBSERVED
            item.believe("location", imagination.the(place, Surface), status, where.confidence)
        if held or place:
            item.observe("present", True)
        elif (
            item.location is None
            or item.location.kind not in self.world.surfaces
            or self.scene.has_seen(item.location.kind)
        ):
            status = Status.DEFAULT if self.world.is_assumed else Status.OBSERVED
            item.believe(
                "present", False, status, self.knowledge.settings.believing.unseen if status is Status.DEFAULT else 1
            )
        self._pass_on(item, imagination)
        imagination.follow_material(item)

    def entity_name(self, thing: Entity) -> str:
        """What a thing is called in the believed world, or in the input if it is not known there."""
        if isinstance(thing, Surface):
            return self.world.entity_of(thing.kind)
        individual = self.grounder.grounding(thing.designator).entity if isinstance(thing, Item) else thing.individual
        return individual or str(thing.designator)

    def call(self, name: str) -> str:
        """An individual in words, with what it is taken for if its name does not say so."""
        kind = self.memory.kind_of(name)
        return name if name.startswith(kind) else f"{name} ({kind})"

    def individual_for(self, item: Item) -> str | None:
        """Which individual is meant, if one is known that can be."""
        stated = item.location.kind if item.beliefs["location"].status is Status.STATED else None
        return self.grounder.ground(item.designator, stated)

    def _is_likelier_elsewhere(self, item: Item) -> bool:
        """Whether it was hardly seen where it is believed to be, and nobody has looked where such things are kept."""
        where = self.scene.things[item.individual]
        usual = self.knowledge.slots(type(item), self.world.context)["location"]
        return (
            where.confidence < usual.confidence
            and usual.typical != where.place
            and usual.typical in self.world.surfaces
            and not self.scene.has_seen(usual.typical)
        )

    def _believe_default(
        self, thing: Entity, name: str, instead: Value, confidence: float, imagination: Imagination
    ) -> None:
        """What is usual is more certain than what was observed, so that stands."""
        slot = self.knowledge.slots(type(thing), self.world.context)[name]
        usual = imagination.the(slot.typical, Surface) if name == "location" else slot.typical
        thing.believe(name, usual, Status.DEFAULT, slot.confidence)
        seen, typical = (slot.describe(v if name != "location" else self.world.entity_of(v))
                         for v in (instead, slot.typical))  # fmt: skip
        self.doubts[thing.label, name] = (
            f"{self.world.entity_of(thing.label)}.{name} was seen as {seen}, but that is less certain "
            f"({confidence:.2f}) than what is usual: {typical} ({slot.confidence:.2f})."
        )

    def _pass_on(self, thing: Entity, imagination: Imagination) -> None:
        """The latest observations of slots that the thing has."""
        latest = self.memory.latest(thing.label)
        for (name, slot), (value, confidence) in self.memory.suspected.items():
            if name in (thing.label, thing.kind) and slot in thing.beliefs and slot not in latest:
                thing.believe(slot, value, Status.DEFAULT, confidence)
        for slot, value in latest.items():
            if slot in ("location", "clear"):
                continue
            if slot in thing.beliefs:
                self._pass_on_observation(thing, slot, value, imagination)
            else:
                self._tell_the_part(thing, slot, value)

    def _tell_the_part(self, whole: Entity, slot: str, value: Value) -> None:
        """A jar that was seen open has an open cap, although nothing has asked yet whether a jar is open."""
        key = (whole.label, slot)
        status = Status.STATED if key in self.memory.hearsay else Status.OBSERVED
        for part in whole.parts.values():
            if slot in part.shares and slot in part.beliefs:
                part.believe(slot, value, status, self.memory.confidence.get(key, 1.0))

    def _pass_on_observation(self, thing: Entity, slot: str, value: Value, imagination: Imagination) -> None:
        """A default gives way to whatever is seen, unless it is the more certain of the two."""
        key = (thing.label, slot)
        confidence = self.memory.confidence.get(key, 1.0)
        self.doubts.pop(key, None)
        if confidence < 1.0:
            usual = self.knowledge.slots(type(thing), self.world.context).get(slot)
            if usual and usual.typical is not None and usual.confidence > confidence:
                if not agree(usual.typical, value, self.knowledge.settings.learning.tolerance):
                    self._believe_default(thing, slot, value, confidence, imagination)
                    return
                confidence = usual.confidence
        thing.believe(slot, value, Status.STATED if key in self.memory.hearsay else Status.OBSERVED, confidence)
