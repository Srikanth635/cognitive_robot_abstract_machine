"""
Instances of frames, filled in with what is typical.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.applicable_states import NEEDED_FOR
from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame, Status
from kr_systems.knowledge_systems.frames.frame_classes.parts import Part
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value, accepted_kind
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase

Kind = typing.TypeVar("Kind", bound=Entity)
AnyFrame = typing.TypeVar("AnyFrame", bound=Frame)


@dataclass(kw_only=True)
class Imagination:
    """
    The things of one task, filled in with what is typical in this kitchen.  There is one
    instance per designator, so everything that refers to the shelf shares the same object.
    """

    knowledge: KnowledgeBase
    context: str
    things: dict[Designator, Entity] = field(default_factory=dict)
    version: int = field(init=False)
    """The state of the knowledge base that the things were last brought in line with."""

    def __post_init__(self) -> None:
        self.version = self.knowledge.version

    def the(self, kind: str, parent: type[Kind]) -> Kind:
        """The one thing of that kind."""
        return self.thing(Designator(kind=kind), parent)

    def thing(self, designator: Designator, parent: type[Kind]) -> Kind:
        """The designated thing, imagined now if nothing referred to it before."""
        if designator not in self.things:
            thing = self.knowledge.kind_or_new(designator.kind, parent)()
            thing.designator = designator
            self.things[designator] = thing
            self.fill_in(thing)
        return self.things[designator]

    def recognise(self) -> None:
        """
        Catch up with kinds that were described since.  A thing first taken for some item
        and now recognised as a vessel changes its class, and what was observed of it stays.
        Things also get the slots that were added to their classes.
        """
        if self.version == self.knowledge.version:
            return
        self.version = self.knowledge.version
        for designator, thing in list(self.things.items()):
            if self.things.get(designator) is not thing:  # a part that has just turned out to be something else
                continue
            thing.__class__ = self.knowledge.kind(designator.kind)
            self.fill_in(thing)

    def make(self, kind: type[AnyFrame], **roles: Entity | Value) -> AnyFrame:
        """An action or a scenario, with everything else filled with what is typical here."""
        named = {f.name for f in dataclasses.fields(kind)}
        made = kind(**{role: thing for role, thing in roles.items() if role in named})
        for role, thing in roles.items():
            if role in made.beliefs:  # not a default, although the class has one
                made.believe(role, thing, Status.STATED)
        self.fill_in(made)
        for role, whole in getattr(kind, "part_roles", {}).items():
            setattr(made, role, self.part_for(role, getattr(made, whole), accepted_kind(kind, role)))
        if isinstance(made, Action):
            self._make_able(made)
        return made

    def _make_able(self, action: Action) -> None:
        """
        What something is done to can be in the states that this is about, although nobody expects that of its kind.  Whether
        somebody can cut a cup is not for a frame to say.
        """
        transition = self.knowledge.transition(type(action))
        for aspect in (*transition.before.aspects, *transition.after.aspects):
            thing, state = getattr(action, aspect.terminal.role, None), aspect.terminal.slot
            if isinstance(thing, Entity) and state in NEEDED_FOR and state not in thing.beliefs:
                thing.believe(state, None, Status.UNKNOWN, 0.0)

    def part_for(self, role: str, whole: Entity, kind: type[Part]) -> Part:
        """What plays such a role.  If no such part of the thing is known, it is supposed that it has one."""
        known = next((part for part in whole.parts.values() if isinstance(part, kind)), None)
        return known or self._part(whole, role, kind)

    def _part(self, whole: Entity, name: str, kind: type[Part]) -> Part:
        part = self.thing(self._part_designator(whole, kind), kind)
        whole.take_part(name, part)
        for slot in part.shares:
            if slot in whole.beliefs and slot in part.beliefs:
                belief = whole.beliefs[slot]
                part.believe(slot, getattr(whole, slot), belief.status, belief.confidence)
        return part

    @staticmethod
    def _part_designator(whole: Entity, kind: type[Part]) -> Designator:
        return Designator(kind=kind.__name__, tag=f"of {whole.designator or whole.kind}", is_fixed=True)

    def _known_part(self, whole: Entity, slot: Slot) -> Part:
        """The part that fills a slot.  One that was only supposed before turns out to be this."""
        kind = self.knowledge.kind_or_new(slot.typical, Part)
        known = {name for name, own in self.knowledge.slots(type(whole)).items() if own.is_part}
        supposed = next((n for n, p in whole.parts.items() if n not in known and issubclass(kind, type(p))), None)
        part = whole.parts.get(slot.name) or whole.parts.pop(supposed, None)
        if part is None:
            return self._part(whole, slot.name, kind)
        whole.take_part(slot.name, part)
        if type(part) is not kind:
            self.things.pop(part.designator, None)
            part.__class__, part.designator = kind, self._part_designator(whole, kind)
            self.things[part.designator] = part
            self.fill_in(part)
        return part

    def _another(self, kind: str, thing: Frame, parent: type[Kind]) -> Kind:
        """The usual filler, but not one that has another role in the same frame: a plate is not stacked on itself."""
        usual = self.the(kind, parent)
        if not isinstance(usual, Item) or all(filler is not usual for filler in vars(thing).values()):
            return usual
        return self.thing(Designator(kind=kind, tag="another"), parent)

    def follow_material(self, thing: Entity) -> None:
        """What depends on the material goes by that of this very thing, once more is known of it than what is usual."""
        if "material" not in thing.beliefs or thing.is_assumed("material") or not isinstance(thing.material, str):
            return
        for name, slot in self.knowledge.if_made_of(type(thing), thing.material, self.context).items():
            if name in thing.beliefs and thing.is_assumed(name):
                thing.believe(name, slot.typical, Status.INFERRED, slot.confidence)

    def fill_in(self, thing: Frame) -> None:
        """Set every slot nothing better is known about to its default."""
        for slot in self.knowledge.slots(type(thing), self.context).values():
            if slot.name in thing.beliefs and not thing.is_assumed(slot.name):
                continue
            value = slot.typical
            if slot.is_part and value is not None:
                value = self._known_part(thing, slot)
            elif isinstance(value, str) and not slot.is_text:  # the name of a kind
                value = self._another(value, thing, accepted_kind(type(thing), slot.name))
            thing.assume(slot, value)
