"""
Holds a room against the state it should be in: which rules are broken, by what, and which action usually puts that
right.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import typing
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item, Person, Surface
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import UnknownActionError
from kr_systems.knowledge_systems.frames.frame_classes.expectations import Verdict
from kr_systems.knowledge_systems.frames.frame_classes.states import RoomState, RuleCase
from kr_systems.knowledge_systems.frames.knowledge.imagination import Imagination
from kr_systems.knowledge_systems.frames.reading.requests import Request
from kr_systems.knowledge_systems.frames.mind.inventory import Inventory

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.mind.mind import Mind


GRAVITY = (Verdict.VIOLATED, Verdict.UNKNOWN, Verdict.SATISFIED)


@dataclass(frozen=True, kw_only=True)
class Fault:
    """A thing that breaks a rule."""

    name: str
    sentence: str
    individual: str | None = None
    """The thing itself, unless it is a surface."""
    request: Request | None
    """What puts it right, if anything is known to."""

    def __str__(self) -> str:
        return f"{self.name}: {self.sentence}"


@dataclass(kw_only=True)
class Caretaker:
    mind: Mind
    goal: RoomState
    _impossible: dict[str, str] = field(default_factory=dict)

    @property
    def unseen(self) -> list[str]:
        """Surfaces that matter and that nobody has looked at, the one in front of the robot first."""
        mind = self.mind
        if self.goal.place:
            return [place for place in [self.goal.place.kind] if not mind.scene.has_seen(place)]
        kinds = {place: mind.knowledge.kind_or_new(place, Surface) for place in mind.world.surfaces}
        unseen = [place for place, kind in kinds.items() if kind.keeps_things and not mind.scene.has_seen(place)]
        return sorted(unseen, key=lambda place: place != mind.world.robot_at)

    def cases(self) -> list[RuleCase]:
        """Every rule, held against everything that it is about, in the room or at the place that matters."""
        imagination = Imagination(knowledge=self.mind.knowledge, context=self.mind.world.context)
        slots = {}
        for slot in self.goal.described_by.slots:
            surface = getattr(self.goal, slot.name)
            is_here = surface is not None and surface.kind in self.mind.world.surfaces
            slots[slot.name] = imagination.the(surface.kind, Surface) if is_here else None
        found = []
        for rule in self.goal.described_by.rules:
            kind = self.mind.knowledge.kind(rule.kind)
            for thing in self._things(kind, imagination):
                if not self._is_in_scope(thing):
                    continue
                home = imagination.the(self._home(thing.label), Surface) if isinstance(thing, Item) else None
                case = functools.partial(RuleCase, rule=rule, target=thing, home=home, slots=slots)
                if rule.partner is None:
                    found.append(case())
                    continue
                partners = self._things(self.mind.knowledge.kind(rule.partner), imagination)
                pairs = [case(partner=other) for other in partners if other.label != thing.label]
                if pairs:  # one that breaks the rule stands for all of them
                    found.append(min(pairs, key=lambda pair: (GRAVITY.index(pair.verdict), not pair.applies)))
        return found

    def _is_in_scope(self, thing: Entity) -> bool:
        if self.goal.place is None:
            return True
        place = thing.kind if isinstance(thing, Surface) else self.mind.scene.place_of(thing.label)
        return place == self.goal.place.kind

    def faults(self) -> list[Fault]:
        """What breaks a rule."""
        faults = [self._fault(case) for case in self.cases() if case.verdict is Verdict.VIOLATED]
        return [fault for fault in faults if str(fault) not in self._impossible]

    @property
    def impossible(self) -> list[str]:
        """What nothing can be done about, as far as is known."""
        return list(self._impossible.values())

    def unknown(self) -> list[str]:
        """What cannot be told, by rule."""
        open_: dict[str, list[str]] = collections.defaultdict(list)
        for case in self.cases():
            is_seen = not isinstance(case.target, Surface) or self.mind.scene.has_seen(case.target.kind)
            if case.verdict is Verdict.UNKNOWN and is_seen:
                open_[str(case.rule.expectation)].append(self.mind.world.entity_of(case.target.label))
        return [f"Does this hold for {', '.join(names)}: {sentence}?" for sentence, names in open_.items()]

    def _things(self, kind: type[Entity], imagination: Imagination) -> list[Entity]:
        inventory = Inventory(mind=self.mind)
        if issubclass(kind, Person):
            return inventory.people(imagination)
        return (inventory.surfaces if issubclass(kind, Surface) else inventory.items)(kind, imagination)

    def about(self, fault: Fault) -> contextlib.AbstractContextManager[None]:
        """While what puts a fault right is being imagined."""
        target = fault.request.roles["target"]
        return (
            contextlib.nullcontext()
            if fault.individual is None
            else Inventory(mind=self.mind).meaning(target, fault.individual)
        )

    def _home(self, name: str) -> str:
        """Where it belongs, going by what is usual."""
        mind = self.mind
        here, usual = mind.scene.place_of(name), mind.places.usual_place(name)
        has_room = usual is not None and (usual == here or mind.scene.room.get(usual, True))
        return usual if has_room else self._stay(here)

    def _stay(self, here: str | None) -> str:
        """Nobody knows a better place, so it is fine where it is, unless nothing is kept there."""
        if here and self.mind.knowledge.kind_or_new(here, Surface).keeps_things:
            return here
        return self.mind.places.free_surface()

    def _fault(self, case: RuleCase) -> Fault:
        expectation, mind = case.rule.expectation, self.mind
        name, sentence = mind.world.entity_of(case.target.label), str(expectation)
        if expectation.is_repairable:
            try:
                action = mind.knowledge.action_or_new(expectation.otherwise.action, expectation.goal(case))
            except UnknownActionError as problem:
                self._impossible.setdefault(
                    f"{name}: {sentence}", f"{name}: I cannot see to it that {sentence}. {problem}"
                )
            else:
                roles = {
                    role: Designator(kind=thing.kind, is_fixed=True) if isinstance(thing, Surface) else thing.designator
                    for role, thing in expectation.repair_roles(case).items()
                }
                individual = case.target.label if isinstance(case.target, Item) else None
                request = Request(action=action, roles=roles)
                return Fault(name=name, sentence=sentence, individual=individual, request=request)
        else:
            self._impossible.setdefault(
                f"{name}: {sentence}", f"{name}: nothing is known that sees to it that {sentence}."
            )
        return Fault(name=name, sentence=sentence, request=None)
