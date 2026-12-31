"""
Takes in what somebody says about the world: facts, and events with what they change.  What is said
counts until it is seen to be otherwise.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator
from kr_systems.knowledge_systems.frames.frame_classes.entities import ENTITIES, Entity, Item, Substance, Surface
from kr_systems.knowledge_systems.frames.frame_classes.events import BROKEN, Event, Possibility
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import UnknownActionError
from kr_systems.knowledge_systems.frames.frame_classes.expressions import evaluate
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame, Status, UnknownValue
from kr_systems.knowledge_systems.frames.frame_classes.parts import PARTS
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value, own_slots
from kr_systems.knowledge_systems.frames.frame_classes.views import Change, View
from kr_systems.knowledge_systems.frames.knowledge.imagination import Imagination
from kr_systems.knowledge_systems.frames.knowledge.likelihood import likelihood
from kr_systems.knowledge_systems.frames.reading.interpreter import WHERE
from kr_systems.knowledge_systems.frames.reading.requests import Fact, Happened, Request

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.mind.mind import Mind


@dataclass(frozen=True, kw_only=True)
class Suspicion:
    """Something that an event may have done to one of the things in it."""

    possibility: Possibility
    thing: Entity
    slot: str
    likelihood: float


@dataclass(frozen=True, kw_only=True)
class Occurrence:
    """An event frame, and what it changed."""

    event: Event
    imagination: Imagination
    """Where the things in the frame are kept up to date."""
    before: View
    after: View
    """The things in the frame, as they were and as they are now."""
    entities: dict[Entity, str]
    """What each of them is called in the believed world."""
    suspicions: list[Suspicion]
    """What it may have changed as well, as long as nobody has looked."""
    responses: dict[str, Request] = field(default_factory=dict)
    """What is to be done about it, for every expectation that does not hold any more."""

    @property
    def changes(self) -> tuple[Change, ...]:
        """What it did, worked out from how things were and how they are."""
        return self.before.changes_to(self.after)


@dataclass(kw_only=True)
class NewsDesk:
    mind: Mind
    occurrences: list[Occurrence] = field(default_factory=list)
    """What the input said has happened."""
    subjects: dict[Designator, type[Entity]] = field(default_factory=dict)
    """Everything the input said something about."""
    _told: dict[str, dict[str, Value]] = field(default_factory=dict)
    """What was said about things that are not known to be anywhere yet, by kind."""

    def start_over(self) -> None:
        """For a new input.  What was said before still counts."""
        self.occurrences, self.subjects = [], {}

    # Facts -----------------------------------------------------------------------------

    def accept(self, fact: Fact) -> None:
        """
        :raises FrameError: if it cannot be true, such as a surface that is not there.
        """
        self.mind.perception.look()
        value = self.mind.places.named(fact.value) if fact.slot == "location" else fact.value
        if self.mind.world.meant_by(fact.kind) or self.mind.knowledge.is_kind_of(fact.kind, Surface.__name__):
            self._believe_of_surface(self.mind.places.named(fact.kind), fact.slot, value)
        else:
            self._believe_of_item(
                Designator(kind=fact.kind, having=fact.having, is_definite=fact.is_definite), fact.slot, value
            )

    def _believe_of_surface(self, name: str, slot: str, value: Value) -> None:
        mind = self.mind
        kind = mind.knowledge.kind_or_new(name, Surface)
        self._ensure_slot(kind, slot, value)
        self.subjects[Designator(kind=name)] = kind
        mind.world.outdate(name)
        if slot != "clear":
            mind.memory.tell(name, slot, value)
        elif mind.scene.has_seen(name):
            mind.scene.room[name] = value
        else:
            self._told.setdefault(name, {})[slot] = value

    def _believe_of_item(self, what: Designator, slot: str, value: Value, origin: str | None = None) -> None:
        mind = self.mind
        kind = mind.knowledge.kind_or_new(what.kind, Item)
        if issubclass(kind, Surface):
            raise UnknownActionError(f"There is no {what.kind} here.")
        self._ensure_slot(kind, slot, value)
        self.subjects[what] = kind
        name = mind.grounder.ground(what, origin)
        if name is None:
            self._told.setdefault(what.kind, {})[slot] = value
            return
        if slot not in ("location", "present"):
            mind.memory.tell(name, slot, value)
            if slot == BROKEN.name:
                mind.scene.set_broken(name, bool(value))
            return
        if before := mind.scene.place_of(name):
            mind.world.outdate(before)
            mind.scene.room[before] = True
        if slot == "location":
            mind.world.outdate(value)
            mind.scene.put_down(name, value, None, is_hearsay=True)
        elif not value:
            mind.scene.lose(name)
            mind.grounder.release(name)

    def _ensure_slot(self, kind: type[Entity], slot: str, value: Value) -> None:
        """Make room for a property that no class has yet."""
        knowledge = self.mind.knowledge
        if slot in knowledge.slots(kind):
            if not isinstance(value, knowledge.value_type(kind, slot)):
                raise UnknownActionError(f"{value} cannot be the {slot} of a {kind.__name__}.")
            return
        if knowledge.is_declared(slot, kind):  # nobody thought that it could be
            knowledge.learn_applicable_state(slot, kind.__name__)
            return
        elsewhere = ENTITIES if issubclass(kind, Surface) else (*ENTITIES, *PARTS)  # a fridge opens without a cap
        if any(slot in own_slots(written) for written in elsewhere):
            raise UnknownActionError(f"A {kind.__name__} has no {slot}.")
        general = next(k for k in (Surface, Substance, Item, Entity) if issubclass(kind, k))
        knowledge.learn_slot(general, Slot(name=slot, transient=True, yes_or_no=isinstance(value, bool)))
        self.mind.report.learned.append(f"{general.__name__} gets a new slot: {slot}.")

    def pass_on(self, thing: Entity, imagination: Imagination) -> None:
        """Tell an imagined thing what was said about its kind, as long as it stands for nothing in the world."""
        told = self._told.get(thing.kind)
        if not told:
            return
        is_known = (
            self.mind.scene.has_seen(thing.kind)
            if isinstance(thing, Surface)
            else self.mind.grounder.grounding(thing.designator).entity
        )
        if is_known:
            del self._told[thing.kind]
            return
        for slot, value in told.items():
            if slot in thing.beliefs:
                stated = imagination.the(value, Surface) if slot == "location" else value
                thing.believe(slot, stated, Status.STATED)

    # Events ----------------------------------------------------------------------------

    def take_in(self, happened: Happened) -> Occurrence:
        """
        Make the frame of an event and believe in what it changes.  What it may have changed as
        well is taken for a default.

        :raises FrameError: if it is no known event, or not about things it can happen to.
        """
        self.mind.perception.look()
        event, imagination = self._make(happened)
        suspicions = self._possible(event)  # depends on how things were before
        things = list(imagination.things.values())
        before = View.of(things)
        entities = {thing: self.mind.believer.entity_name(thing) for thing in things}
        for thing, slot, value in event.changes():
            new = value.kind if isinstance(value, Frame) else value
            if isinstance(thing, Surface):
                self._believe_of_surface(thing.kind, slot, new)
            else:
                self._believe_of_item(thing.designator, slot, new, event.origin.kind if event.origin else None)
            thing.infer(slot, value)
        for suspicion in suspicions:
            self._suspect(suspicion)
        occurrence = Occurrence(
            event=event,
            imagination=imagination,
            before=before,
            after=View.of(things),
            entities=entities,
            suspicions=suspicions,
        )
        self.occurrences.append(occurrence)
        return occurrence

    def _possible(self, event: Event) -> list[Suspicion]:
        found = []
        for possibility in event.described_by.possible:
            role, _, slot = possibility.slot.partition(".")
            chance = likelihood(self.mind.knowledge, possibility, event.target.kind, _seen_material(event.target))
            if (thing := getattr(event, role)) is None or chance is None:
                continue
            try:
                if possibility.given and not evaluate(possibility.given, event):
                    continue
            except UnknownValue:
                chance *= self.mind.knowledge.settings.believing.if_unknown
            found.append(Suspicion(possibility=possibility, thing=thing, slot=slot, likelihood=round(chance, 2)))
        return found

    def _suspect(self, suspicion: Suspicion) -> None:
        """Believe the likelier value, but no more than one believes a default."""
        value, chance = suspicion.possibility.becomes, suspicion.likelihood
        if chance <= 0.5:
            value, chance = not value, 1 - chance
        if isinstance(suspicion.thing, Surface):
            self.mind.world.outdate(suspicion.thing.kind)
        self.mind.memory.suspect(suspicion.thing.label, suspicion.slot, value, round(chance, 2))
        suspicion.thing.believe(suspicion.slot, value, Status.DEFAULT, round(chance, 2))

    def _make(self, happened: Happened) -> tuple[Event, Imagination]:
        mind = self.mind
        kind = mind.knowledge.event_or_new(happened.event, happened.clause)
        described = kind.described_by
        imagination = Imagination(knowledge=mind.knowledge, context=mind.world.context)
        accepted = {role.name: mind.knowledge.kind(role.kind) for role in described.roles} | {"origin": Surface}
        roles: dict[str, Entity] = {}
        nouns = {
            role.typical: role.name
            for role in described.roles
            if role.typical and issubclass(accepted[role.name], Surface)
        }
        for noun, role in nouns.items():
            roles[role] = imagination.the(mind.places.named(noun), Surface)
        for word, noun in happened.nouns.items():
            role = described.role_for(word)
            if role is None and word in WHERE and accepted.get("origin") is Surface and "origin" not in happened.nouns:
                role = "origin" if described.role_for("from") == "origin" or "origin" in described.role_names else None
            if role is None:
                mind.report.excuses.append(f"I left out {word!r} {noun}, since {happened.event} has no role for that.")
                continue
            if issubclass(accepted[role], Surface):
                holding = happened.nouns.get("") if role == "origin" else None
                roles[role] = imagination.the(mind.places.named(noun, holding), Surface)
                continue
            if mind.world.meant_by(noun):
                raise UnknownActionError(
                    f"{noun} is no {accepted[role].__name__}, so {happened.event} does not fit it."
                )
            designator = Designator(kind=noun, is_definite=word in happened.definite)
            roles[role] = imagination.thing(designator, accepted[role])
        target, origin = roles.get("target"), roles.get("origin")
        if isinstance(target, Item):
            if origin:
                target.believe("location", origin, Status.STATED)
            mind.believer.update_item(target, imagination)
            roles["origin"] = origin or target.location
        mind.believer.update(imagination)
        return kind(**{role: thing for role, thing in roles.items() if thing is not None}), imagination


def _seen_material(thing: Entity) -> str | None:
    """What it is made of, if that is more than what is usual for its kind."""
    if "material" not in thing.beliefs or thing.is_assumed("material"):
        return None
    return getattr(thing, "material", None)
