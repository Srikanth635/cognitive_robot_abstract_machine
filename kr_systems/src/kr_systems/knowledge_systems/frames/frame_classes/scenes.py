"""
Frames for whole rooms.  The class says what to expect of such a room before having seen
anything.  An instance is the robot's picture of the room it is in, which fills up as it looks.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.background import Trait, traits
from kr_systems.knowledge_systems.frames.frame_classes.entities import CutleryTray, Entity, Floor
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.records import documented


@dataclass(frozen=True, kw_only=True)
class Whereabouts:
    """What the robot believes about where one individual is."""

    kind: str
    place: str | None
    """None while it is in the hand."""
    spot: str | None = None
    is_doubtful: bool = False
    """Whether it was only taken for this kind with an excuse."""
    is_hearsay: bool = False
    """Whether somebody said that it is there, and nobody has seen it yet."""
    is_broken: bool = False
    """Then it is of no use, although it is one of its kind."""
    confidence: float = 1.0
    """How sure it is that it is there."""


@dataclass(kw_only=True, eq=False)
class Scene(Frame):
    """A room."""

    usual_surfaces: typing.ClassVar[dict[str, float]] = {}
    """Surfaces such a room has, with how sure one can be of finding them."""
    storage: typing.ClassVar[dict[str, str]] = {}
    """Where whole classes of things are kept, for kinds that do not know it themselves."""

    surfaces: tuple[str, ...]
    """What kinds of surface this room has."""
    things: dict[str, Whereabouts] = field(default_factory=dict)
    """Every individual that was seen."""
    room: dict[str, bool] = field(default_factory=dict)
    """For every surface that was looked at, whether there is room on it."""

    # What to expect ------------------------------------------------------------------

    def storage_for(self, kind: type[Entity]) -> str | None:
        """Where something of a kind is kept, going by the most specific class that is listed."""
        return next((self.storage[k.__name__] for k in kind.lineage() if k.__name__ in self.storage), None)

    def oddities(self) -> list[str]:
        """How this room differs from what is usual."""
        kind = type(self).__name__
        likely = [surface for surface, confidence in self.usual_surfaces.items() if confidence > 0.5]
        extra = [
            f"This {kind} also has a {s}."
            for s in self.surfaces
            if s not in self.usual_surfaces and s != Floor.__name__
        ]
        lacking = [f"This {kind} has no {s}." for s in likely if s not in self.surfaces]
        return extra + lacking

    # What was seen -------------------------------------------------------------------

    @property
    def held(self) -> str | None:
        return next((name for name, where in self.things.items() if where.place is None), None)

    def has_seen(self, surface: str) -> bool:
        return surface in self.room

    def place_of(self, name: str) -> str | None:
        return self.things[name].place if name in self.things else None

    def on(self, surface: str) -> dict[str, Whereabouts]:
        return {name: where for name, where in self.things.items() if where.place == surface}

    def see(self, surface: str, has_room: bool, things: dict[str, Whereabouts]) -> None:
        """Take in everything that is on one surface, forgetting what is there no longer."""
        self.room[surface] = has_room
        self.things = {n: w for n, w in self.things.items() if w.place != surface} | things

    def put_down(self, name: str, surface: str, spot: str | None, is_hearsay: bool = False) -> None:
        before = self.things[name]
        self.things[name] = Whereabouts(
            kind=before.kind, place=surface, spot=spot, is_hearsay=is_hearsay, is_broken=before.is_broken
        )

    def reconsider(self, name: str, kind: str, is_doubtful: bool) -> None:
        """An individual is taken for something else than before."""
        self.things[name] = dataclasses.replace(self.things[name], kind=kind, is_doubtful=is_doubtful)

    def set_broken(self, name: str, is_broken: bool) -> None:
        self.things[name] = dataclasses.replace(self.things[name], is_broken=is_broken)

    def lose(self, name: str) -> None:
        self.things.pop(name, None)


@dataclass(kw_only=True, eq=False)
class Kitchen(Scene):
    """A room where food is prepared and often eaten."""

    usual_surfaces: typing.ClassVar[dict[str, float]] = {
        "Countertop": 0.95,
        "Sink": 0.95,
        "Shelf": 0.8,
        "DiningTable": 0.7,
        "CutleryTray": 0.4,
    }
    storage: typing.ClassVar[dict[str, str]] = {"Cutlery": CutleryTray.__name__}


@dataclass(kw_only=True, eq=False)
class DiningRoom(Scene):
    """A room where people eat, and nobody cooks."""

    usual_surfaces: typing.ClassVar[dict[str, float]] = {"DiningTable": 0.95, "Sideboard": 0.6, "Shelf": 0.4}


@dataclass(kw_only=True, eq=False)
class LivingRoom(Scene):
    """A room where people sit together."""

    usual_surfaces: typing.ClassVar[dict[str, float]] = {"CoffeeTable": 0.85, "Sofa": 0.9, "Shelf": 0.7}


@dataclass(kw_only=True, eq=False)
class Bathroom(Scene):
    """A room where people wash."""

    usual_surfaces: typing.ClassVar[dict[str, float]] = {"Washbasin": 0.95, "Shelf": 0.5}


@dataclass(frozen=True, kw_only=True)
class UsualSurface:
    kind: str = documented("CamelCase class name, a known one where it fits.")
    confidence: float = documented("0 to 1, how many rooms of this sort have one.")


@dataclass(frozen=True, kw_only=True)
class Storage:
    kind: str = documented("A known class of things.")
    surface: str = documented("Which of the usual surfaces they are kept on.")


@dataclass(frozen=True, kw_only=True)
class SceneDescription:
    """Everything needed to make a class for a sort of room."""

    name: str = documented("CamelCase, e.g. LaundryRoom.")
    summary: str
    surfaces: tuple[UsualSurface, ...] = documented(
        "What such a room has that things are put on, those that tell it from other rooms first."
    )
    storage: tuple[Storage, ...] = documented(
        "Where whole classes of things are kept in it, if that is special. Often none.", default=()
    )
    traits: tuple[Trait, ...] = traits()
    origin: str = "handwritten"

    def make_class(self) -> type[Scene]:
        namespace = {
            "__doc__": self.summary,
            "described_by": self,
            "usual_surfaces": {surface.kind: surface.confidence for surface in self.surfaces},
            "storage": {kept.kind: kept.surface for kept in self.storage},
        }
        return dataclasses.make_dataclass(self.name, [], bases=(Scene,), namespace=namespace, kw_only=True, eq=False)


SCENES: tuple[type[Scene], ...] = (Kitchen, DiningRoom, LivingRoom, Bathroom)
