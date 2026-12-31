"""
Everything in view as a system of frames, whether or not anybody asked about it: every thing with what is known and usual
of it, where it is and what it is made up of.  Nothing of that needs an instruction.  It follows from the believed world
and from the frames there are.
"""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import typing
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.boundary.representation import (
    PART_OF,
    ExpectationState,
    FilledSlot,
    FrameNode,
    Grounded,
    Similar,
    UsedIn,
)
from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Fixture, Item, Robot, Surface
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import FrameError
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.naming import snake_case
from kr_systems.knowledge_systems.frames.frame_classes.parts import Part
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, accepted_kind
from kr_systems.knowledge_systems.frames.knowledge.checks import role_kinds
from kr_systems.knowledge_systems.frames.knowledge.imagination import Imagination
from kr_systems.knowledge_systems.frames.knowledge.placing import branch_for
from kr_systems.knowledge_systems.frames.knowledge.similarity import Similarities
from kr_systems.knowledge_systems.frames.knowledge.usage import Employment
from kr_systems.knowledge_systems.frames.mind.gallery import Gallery
from kr_systems.knowledge_systems.frames.mind.inventory import Inventory

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.mind.mind import Mind

ON_MAP = "it is on the map"
OF_ROLES = ("thing", "surface", "part")
"""The frames of what is there, as against who is there and what is done."""
OF_LOOSE_THINGS = ("location", "present", "held", "seat", "clear")
"""Slots that say nothing of what is built in, and that nothing is put on."""
OPEN = "open"
"""What holds for an action that nobody is about to do: who takes part is open, and whether it would work as well."""


@dataclass(kw_only=True)
class Surroundings:
    mind: Mind
    gallery: Gallery
    """Has what was shown already, and gets the rest."""
    _shown: dict[type[Action], str] = field(default_factory=dict)
    """The id of the frame of every possible action."""
    _usual: dict[str, str] = field(default_factory=dict)
    """The id of the frame of every kind that something could be mistaken for."""

    def __post_init__(self) -> None:
        self.knowledge = self.mind.knowledge
        self.context = self.mind.world.context
        self.imagination = Imagination(knowledge=self.knowledge, context=self.context)
        """Of its own, so that what is in view is not mixed up with what the input is about."""
        self.similarities = Similarities(knowledge=self.knowledge, context=self.context)

    def show_places(self) -> None:
        """Every surface, before anything that is to be done changes it."""
        for surface in Inventory(mind=self.mind).surfaces(Surface, self.gallery.imagination):
            place = self.mind.world.entity_of(surface.kind)
            is_chosen = surface.kind in self.mind.grounder.places or self.mind.world.is_assumed
            self.gallery.show(surface, None if is_chosen else Grounded(entity=place, certainty="given", reason=ON_MAP))

    def show_things(self) -> None:
        """Every thing and person that is not shown yet."""
        inventory, things = Inventory(mind=self.mind), self.mind.scene.things
        for person in inventory.people(self.imagination):
            if not self.gallery.showing(person.individual):
                self.gallery.show(person)
        items = {item.individual: item for item in inventory.items(Item, self.imagination)}
        self._see_parts()
        places = inventory.surfaces(Surface, self.imagination)
        for name in sorted(items):
            why = "somebody said that it is there" if things[name].is_hearsay else "it is in view"
            grounding = Grounded(entity=name, certainty="found", reason=why)
            node = self.gallery.showing(name)
            shown = node.id if node else self.gallery.show(items[name], grounding)
            slots = self.gallery.nodes[shown].slots
            also_seen = self._also_seen(items[name], {slot.name for slot in slots})
            self.gallery.change(shown, slots=(*slots, *also_seen), similar=self._similar(items[name]))
        for place in places:
            self.gallery.show(self.gallery.imagination.the(place.kind, Surface))

    def show_components(self) -> None:
        """What is built in, such as doors, handles and walls, and what of all this is a part of what."""
        world = self.mind.world
        for name, component in world.components.items():
            otherwise = Part if component.part_of else Fixture
            thing = self.imagination.thing(
                Designator(kind=component.kind, tag=name, is_fixed=True),
                branch_for(self.knowledge, component.kind, otherwise),
            )
            thing.individual = name
            for slot, value in component.state.items():
                if slot in thing.beliefs:
                    thing.observe(slot, value)
            shown = self.gallery.show(thing, Grounded(entity=name, certainty="given", reason=ON_MAP))
            slots = tuple(slot for slot in self.gallery.nodes[shown].slots if slot.name not in OF_LOOSE_THINGS)
            self.gallery.change(shown, slots=slots, to_find_out=())
            if component.part_of is None:
                self._add_slot("scene", FilledSlot(name=name, value=component.kind, status="observed"))
        for name in (*map(world.entity_of, world.surfaces), *world.components):
            if whole := world.whole_of(name):
                self._link_part(name, whole)

    def _link_part(self, name: str, whole: str) -> None:
        """Both know of each other: a door has a slot for what it belongs to, and the fridge one for its door."""
        part, owner = self.gallery.showing(name), self.gallery.showing(whole)
        if part is None:
            return
        if owner is None:  # only its kind is known
            self._add_slot(part.id, FilledSlot(name=PART_OF, value=whole, status="observed"))
            return
        self._add_slot(part.id, FilledSlot(name=PART_OF, frame=owner.id, status="observed"))
        self._add_slot(
            owner.id,
            FilledSlot(
                name=snake_case(self.mind.world.kinds.get(part.kind, part.kind)), frame=part.id, status="observed"
            ),
        )

    def _add_slot(self, node: str, slot: FilledSlot) -> None:
        """Of several with the same name, the others are numbered."""
        if node == "scene":
            node = next(each.id for each in self.gallery.nodes.values() if each.role == "scene")
        slots = self.gallery.nodes[node].slots
        taken = {each.name for each in slots}
        names = itertools.chain([slot.name], (f"{slot.name} #{number}" for number in itertools.count(2)))
        slot = dataclasses.replace(slot, name=next(name for name in names if name not in taken))
        self.gallery.change(node, slots=(*slots, slot))

    def say_uses(self) -> None:
        """What everything that is there is good for, and which actions such things are usually used in."""
        employment = Employment(knowledge=self.knowledge, context=self.context)
        for node in list(self.gallery.nodes.values()):
            if node.role in OF_ROLES:
                used = tuple(
                    UsedIn(action=action, role=role, confidence=None if sure is None else round(sure, 2))
                    for (action, role), sure in employment.of(node.kind).items()
                )
                purposes = self.knowledge.purposes(self.knowledge.kind(node.kind))
                self.gallery.change(node.id, good_for=purposes, used_in=used)

    def _see_parts(self) -> None:
        for thing in list(self.imagination.things.values()):
            if not isinstance(thing, Item):
                self.mind.believer.update_thing(thing, self.imagination)

    def _also_seen(self, thing: Entity, shown: set[str]) -> tuple[FilledSlot, ...]:
        """What was observed of it although its frame has no slot for that, such as whether it is empty."""
        name, memory = thing.label, self.mind.memory
        return tuple(
            FilledSlot(
                name=slot,
                value=value,
                status="stated" if (name, slot) in memory.hearsay else "observed",
                confidence=memory.confidence.get((name, slot), 1.0),
            )
            for slot, value in memory.latest(name).items()
            if slot not in shown | {"location"}
        )

    def _similar(self, thing: Entity) -> tuple[Similar, ...]:
        """What it may be if it is not what it is taken for."""
        return tuple(
            Similar(frame=self._show_kind(near.kind), if_it_is=tuple(map(str, near.differences)), basis=near.basis)
            for near in self.similarities.of(thing.kind)
        )

    def _show_kind(self, name: str) -> str:
        """The frame of a kind, with what is usual and without any single thing."""
        if name not in self._usual:
            thing = self.knowledge.kind(name)()
            self._usual[name] = shown = self.gallery.new_id(thing, f"usual {name}")
            slots = [slot for slot in self.knowledge.slots(type(thing), self.context).values() if not slot.transient]
            self.gallery.add(thing, shown, "similar kind", [_as_default(slot) for slot in slots if slot.usual])
        return self._usual[name]

    def show_action(self, kind: type[Action]) -> str:
        """The frame of an action that is possible, with the ones that make it possible."""
        if kind in self._shown:
            return self._shown[kind]
        action = kind(**{f.name: None for f in dataclasses.fields(kind) if f.init and _is_required(f)})
        name = self._shown[kind] = self.gallery.new_id(action, f"any {kind.__name__}")
        usual = self.knowledge.slots(kind, self.context)
        slots, roles = [], {n: accepts for n, accepts in role_kinds(kind).items() if n != "robot"}
        roles |= {part: accepted_kind(kind, part) for part in kind.part_roles}
        for role, accepts in roles.items():
            typical = usual[role].typical if role in usual else None
            sure = usual[role].confidence if typical else 1.0
            shown = FilledSlot(name=role, value=typical or accepts.__name__, status=OPEN, confidence=sure)
            slots.append(shown)
        slots += [
            _as_default(slot)
            for slot in usual.values()
            if slot.typical is not None and slot.name not in roles and not slot.is_background
        ]
        repairs = self._repairs(kind)
        states = tuple(
            ExpectationState(
                sentence=str(expectation),
                verdict=OPEN,
                repair=self.show_action(repairs[str(expectation)]) if str(expectation) in repairs else None,
            )
            for expectation in self.knowledge.expectations(kind)
        )
        effects = tuple(str(change) for change in self.knowledge.transition(kind).changes)
        self.gallery.add(action, name, "possible action", slots, expectations=states, changes=effects)
        return name

    def _repairs(self, action: type[Action]) -> dict[str, type[Action]]:
        """For what the action expects, which action brings it about, as far as one is known or can be described."""
        imagination = Imagination(knowledge=self.knowledge, context=self.context)
        roles = {n: imagination.the(_anything(k), k) for n, k in role_kinds(action).items() if n != "robot"}
        made, found = imagination.make(action, robot=imagination.the("Robot", Robot), **roles), {}
        for expectation in self.knowledge.expectations(action):
            if expectation.is_repairable:
                with contextlib.suppress(FrameError):  # then nobody knows how to bring it about
                    found[str(expectation)] = type(expectation.repair(made, imagination))
        return found

    def link_scene(self) -> None:
        """The room is filled by the frames of what is in it, and not only by their names."""
        scene = next(node for node in self.gallery.nodes.values() if node.role == "scene")
        slots = tuple(self._linked(slot, self.gallery.showing(slot.name)) for slot in scene.slots)
        self.gallery.change(scene.id, slots=slots)

    @staticmethod
    def _linked(slot: FilledSlot, node: FrameNode | None) -> FilledSlot:
        return dataclasses.replace(slot, value=None, frame=node.id) if node else slot


def _anything(accepts: type[Frame]) -> str:
    """Something that can play a role, of which nothing more is asked."""
    return Surface.__name__ if issubclass(accepts, Surface) else accepts.__name__


def _is_required(declared: dataclasses.Field) -> bool:
    return declared.default is dataclasses.MISSING and declared.default_factory is dataclasses.MISSING


def _as_default(slot: Slot) -> FilledSlot:
    return FilledSlot(
        name=slot.name,
        value=slot.typical,
        status="default",
        confidence=slot.confidence,
        unit=slot.unit,
        aspect=slot.aspect,
        others=slot.alternatives,
        span=slot.usual_range,
    )
