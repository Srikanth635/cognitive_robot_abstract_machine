"""
The believed world, as whoever uses the generator describes it.  The generator has no senses of
its own: all it knows about the present is in here, and what is not in here it fills with defaults.
"""

from __future__ import annotations

import itertools
import re
import typing
from collections.abc import Iterator
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.entities import Floor
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import ContractError
from kr_systems.knowledge_systems.frames.frame_classes.naming import class_name
from kr_systems.knowledge_systems.frames.frame_classes.records import unpack
from kr_systems.knowledge_systems.frames.frame_classes.sides import OUTLINE, SIDES, tells
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value


@dataclass(frozen=True, kw_only=True)
class Sighting:
    """What the camera gives for one thing.  Weight cannot be seen."""

    name: str
    """Tells this individual apart, for as long as it is tracked.  The frames refer to it by this name."""
    category: str | None = None
    """What it is, as a CamelCase class name, if that is known.  Another spelling, such as milk_carton, is put right."""
    features: dict[str, Value] = field(default_factory=dict)
    """What it looks like."""
    state: dict[str, Value] = field(default_factory=dict)
    """What it is like at the moment."""
    spot: str | None = None
    """Where exactly on the surface it is, such as 'seat 1, right', if that has a name."""
    confidence: dict[str, float] = field(default_factory=dict)
    """How sure each slot is, and its category and location, from 0 to 1.  What is not listed is certain."""
    seen_from: str | None = None
    """The side it was seen from, above or side, if that is known.  What cannot be told from there is not relied on."""
    also_seen: dict[str, dict[str, Value]] = field(default_factory=dict)
    """What it looks like from other sides, by side, if it was seen from more than one."""
    parts: dict[str, Sighting] = field(default_factory=dict)
    """What was seen of its parts, by what they are to it, such as cap.  Only needed if they matter."""

    def __post_init__(self) -> None:
        _check_confidence(self.name, self.confidence)
        object.__setattr__(self, "category", class_name(self.category or "") or None)
        for side in (self.seen_from, *self.also_seen):
            if side not in (None, *SIDES):
                raise ContractError(f"{self.name} can be seen from {' or '.join(SIDES)}, but not from {side}.")

    def visible_features(self) -> dict[str, Value]:
        """What it looks like, without what cannot be told from where it was seen."""
        elsewhere = {
            slot: value
            for side, features in self.also_seen.items()
            for slot, value in features.items()
            if slot != OUTLINE and tells(slot, value, side)
        }
        return elsewhere | {s: v for s, v in self.features.items() if tells(s, v, self.seen_from)}

    @property
    def by_side(self) -> dict[str, dict[str, Value]]:
        """What it looks like from every side that it was seen from, as far as these are known."""
        return ({self.seen_from: self.features} if self.seen_from else {}) | self.also_seen

    def sure_of(self, slot: str) -> float:
        return self.confidence.get(slot, 1.0)


@dataclass(frozen=True, kw_only=True)
class Look:
    """What the camera shows of the surface in front of the robot."""

    things: list[Sighting] = field(default_factory=list)
    has_room: bool = True
    surface_state: dict[str, Value] = field(default_factory=dict)
    confidence: dict[str, float] = field(default_factory=dict)
    """How sure each part of the state of the surface is.  What is not listed is certain."""

    def __post_init__(self) -> None:
        _check_confidence("a surface", self.confidence)


@dataclass(frozen=True, kw_only=True)
class Someone:
    """A person in the room.  Nothing is known of them but where they are."""

    name: str
    """Tells them apart, such as 'person 1'."""
    at: str | None = None
    """The surface they sit or stand at, if any."""
    seat: str | None = None
    """Which place at it, such as 'seat 1', if that is known.  The spots of things at it begin with that."""
    confidence: float = 1.0
    """How sure it is that they are there."""

    def __post_init__(self) -> None:
        _check_confidence(self.name, {"being there": self.confidence})


@dataclass(frozen=True, kw_only=True)
class Component:
    """
    Something that is built into a room or a piece of furniture, and that nothing is put on: a door, a handle, a wall, or a
    cabinet of which only the drawers are surfaces.
    """

    kind: str
    """What it is, as a CamelCase class name.  Another spelling is put right."""
    part_of: str | None = None
    """What it belongs to: a surface or another component, by its name.  None if it belongs to the room itself."""
    state: dict[str, Value] = field(default_factory=dict)
    """What it is like at the moment, such as whether a door is open."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", class_name(self.kind))


@dataclass(frozen=True, kw_only=True)
class Beliefs:
    """
    What is believed about the world.  Given with an input it is the whole of it.  Given with
    feedback it says what is new: only the surfaces that were seen again need a view.
    """

    context: str
    """Which room this is.  What is learned about places is kept apart by this name."""
    room: str | None = None
    """What sort of room it is: the name of a scene frame.  If it is left out, it is recognised by its surfaces."""
    surfaces: dict[str, str]
    """The map: every surface the robot can drive to, and what kind of surface it is."""
    inside: dict[str, str] = field(default_factory=dict)
    """
    The piece of furniture that a surface is a part of, for a shelf or a drawer: another surface of the map, one of the
    components, or the kind of furniture if it is neither.
    """
    components: dict[str, Component] = field(default_factory=dict)
    """What else there is in the room, by name.  An instruction needs none of it, but whoever asks for everything gets it."""
    robot: str | None = None
    """What the robot is called, if there is one and it has a name."""
    robot_at: str | None = None
    """The surface in front of the robot, if that is known."""
    held: Sighting | None = None
    """What is in the hand."""
    views: dict[str, Look] = field(default_factory=dict)
    """What is on each surface, as far as it is known."""
    people: list[Someone] | None = None
    """Who is in the room.  An empty list says that nobody is, and None that nobody has looked."""
    visit: str | None = None
    """
    Which visit to the room this belongs to, such as a date.  Where a thing is found counts once per visit, so that
    habits can be learned.  Without it, a thing only counts again after it was moved.  What a thing is like by nature
    counts once in any case, however often it is sent.
    """
    is_assumed: bool = False
    """Whether nobody has seen any of it, so that it is only what such a room usually has."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "room", class_name(self.room or "") or None)
        object.__setattr__(self, "surfaces", {entity: class_name(kind) for entity, kind in self.surfaces.items()})
        named = {*self.surfaces, *self.components}
        whole = {part: w if w in named else class_name(w) for part, w in self.inside.items()}
        object.__setattr__(self, "inside", whole)
        if unknown := sorted(set(whole) - set(self.surfaces)):
            raise ContractError(f"There is no surface {', '.join(unknown)} that could be a part of something.")
        if twice := sorted(set(self.surfaces) & set(self.components)):
            raise ContractError(f"{', '.join(twice)} cannot be a surface and a component at once.")
        for name, component in self.components.items():
            if component.part_of is not None and component.part_of not in named:
                raise ContractError(f"{name} is a part of {component.part_of}, which is not there.")

    @classmethod
    def from_data(cls, data: dict[str, typing.Any]) -> typing.Self:
        """
        From JSON, for callers that are other programs.

        :raises ContractError: if it does not have the agreed form.
        """
        try:
            return unpack(cls, data)
        except (TypeError, KeyError, AttributeError) as error:
            raise ContractError(f"This is no description of a believed world: {error}.") from error


@dataclass(kw_only=True)
class BelievedWorld:
    """
    The believed world while something is being done in it, brought up to date by feedback.

    Frames refer to a surface by its kind.  Where there are several of a kind, the others get a
    kind of their own in here, such as Shelf2.  The caller's names are used for everything outside.
    """

    context: str
    room: str | None = None
    visit: str | None = None
    robot_at: str | None = None
    held: Sighting | None = None
    people: list[Someone] | None = None
    robot: str | None = None
    """What the caller calls the robot."""
    components: dict[str, Component] = field(default_factory=dict)
    is_assumed: bool = False
    """Whether nobody has seen any of it."""
    kinds: dict[str, str] = field(default_factory=dict)
    """What kind of surface each one in here is."""
    _inside: dict[str, str] = field(default_factory=dict)
    """What each surface is a part of, in the terms of the caller."""
    _entities: dict[str, str] = field(default_factory=dict)
    """What the caller calls each surface."""
    _views: dict[str, Look] = field(default_factory=dict)
    _unseen: list[str] = field(default_factory=list)
    """Surfaces with a view that has not been taken in yet."""

    @classmethod
    def of(cls, beliefs: Beliefs) -> typing.Self:
        world = cls(context=beliefs.context, room=beliefs.room, visit=beliefs.visit)
        world.update(beliefs)
        return world

    @property
    def surfaces(self) -> tuple[str, ...]:
        """The map, in the terms used in here."""
        return tuple(self._entities)

    def update(self, beliefs: Beliefs) -> None:
        self.is_assumed = beliefs.is_assumed
        self._add(beliefs.surfaces)
        self._inside |= beliefs.inside
        self.components |= beliefs.components
        self.robot = beliefs.robot or self.robot
        for name in [n for n, e in self._entities.items() if e not in beliefs.surfaces and n != Floor.__name__]:
            del self._entities[name]
        self.robot_at = self.name_of(beliefs.robot_at) if beliefs.robot_at else None
        self.held = beliefs.held
        if beliefs.people is not None:
            self.people = beliefs.people
        views = {self.name_of(entity): look for entity, look in beliefs.views.items()}
        self._views |= views
        self._unseen = list(dict.fromkeys([*self._unseen, *views]))

    def _add(self, surfaces: dict[str, str]) -> None:
        """
        Give every new surface a name of its own.  Which of several shelves is the first one goes by what the caller
        calls them, so that the order in which they are listed makes no difference.
        """
        new = {entity: kind for entity, kind in surfaces.items() if entity not in self._entities.values()}
        names: dict[str, str] = {}
        for entity in sorted(new, key=_in_order):
            kind, taken = new[entity], {*self._entities, *names.values()}
            options = itertools.chain([kind], (f"{kind}{number}" for number in itertools.count(2)))
            names[entity] = next(name for name in options if name not in taken)
        for entity, kind in new.items():
            self.kinds[names[entity]], self._entities[names[entity]] = kind, entity

    def add_floor(self) -> None:
        """Something is down there, so it is a place to go to."""
        self._add({Floor.__name__: Floor.__name__})

    def entity_of(self, name: str) -> str:
        """What the caller calls something in here.  Only surfaces go by other names."""
        return self._entities.get(name, name)

    def name_of(self, entity: str) -> str:
        """The reverse of :meth:`entity_of`."""
        return next((name for name, known in self._entities.items() if known == entity), entity)

    def furniture_of(self, entity: str) -> str | None:
        """The kind of furniture that a surface is a part of, if it is one."""
        whole = self._inside.get(entity)
        if whole in self.components:
            return self.components[whole].kind
        return self.kinds.get(self.name_of(whole), whole) if whole else None

    def whole_of(self, entity: str) -> str | None:
        """What a surface or component is a part of, in the terms of the caller, or its kind if nothing more is known."""
        component = self.components.get(entity)
        return component.part_of if component else self._inside.get(entity)

    def is_part_of(self, entity: str, other: str) -> bool:
        return self._inside.get(entity) == other

    def built_with(self, entity: str) -> list[str]:
        """The kinds of surfaces that are parts of a surface, or of the same piece of furniture as it is."""
        whole = self._inside.get(entity, entity)
        if whole not in self._entities.values():  # only its kind is known, and there may be several
            whole = entity
        return [self.kinds[self.name_of(part)] for part, other in self._inside.items() if other == whole]

    def meant_by(self, name: str) -> list[str]:
        """The surfaces that a name in an input can mean: 'table' the dining table, if there is no other table."""
        if same := [n for n in self._entities if self.kinds[n] == name]:
            return same
        words = _words(name)
        if named := [n for n, entity in self._entities.items() if _words(entity) == words]:
            return named
        return [n for n in self._entities if self.kinds[n].endswith(name)]

    @property
    def categories(self) -> list[str]:
        """What the things in it are called, each once."""
        seen = (thing for look in self._views.values() for thing in look.things)
        named = (thing.category for thing in (*seen, *([self.held] if self.held else [])))
        return list(dict.fromkeys(category for category in named if category))

    def has(self, category: str) -> bool:
        """Whether somebody calls a thing in it by that name."""
        return category in self.categories

    def called(self, name: str) -> str | None:
        """What the camera calls one of the things in it, which may say more than its frame does."""
        seen = (thing for look in self._views.values() for thing in look.things)
        return next((t.category for t in (*seen, *([self.held] if self.held else [])) if t.name == name), None)

    def looks(self) -> Iterator[tuple[str, Look]]:
        """What there is to see: every new view, and what is in front of the robot in any case."""
        new, self._unseen = [place for place in self._unseen if place != self.robot_at], []
        for place in [*new, self.robot_at]:
            if place in self._views:
                yield place, self._views[place]

    def outdate(self, place: str) -> None:
        """Something is said to have changed there, so an earlier view does not count any more."""
        self._views.pop(place, None)


def _check_confidence(name: str, confidence: dict[str, float]) -> None:
    if wrong := [slot for slot, value in confidence.items() if not 0 <= value <= 1]:
        raise ContractError(f"The confidence of {name} in {', '.join(wrong)} must be between 0 and 1.")


def _in_order(name: str) -> list[tuple[bool, int, str]]:
    """``shelf_2`` comes before ``shelf_10``."""
    parts = re.findall(r"\d+|\D+", name)
    return [(part.isdecimal(), int(part) if part.isdecimal() else 0, part) for part in parts]


def _words(name: str) -> set[str]:
    """LeftShelf and shelf_left are the same words.  What is before a / or after a # only tells equal names apart."""
    own = name.rpartition("/")[2].partition("#")[0]
    return {word.lower() for word in re.findall(r"[A-Z]?[a-z]+|\d+", own)}
