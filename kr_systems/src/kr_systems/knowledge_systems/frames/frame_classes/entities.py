"""
Things and places.  The numbers are hand-written estimates.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.applicable_states import (
    HasCookedState,
    HasCutState,
    HasGratedState,
    HasPeeledState,
    HasSortedState,
    HasStackedState,
    HasWashedState,
)
from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator
from kr_systems.knowledge_systems.frames.frame_classes.frame import Belief, Frame, Status
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value, slot, word
from kr_systems.knowledge_systems.frames.frame_classes.values import (
    Care,
    Colour,
    Finish,
    Form,
    Length,
    Mass,
    MaterialWord,
    OpenAt,
    Temperature,
    Texture,
    VesselWord,
    Volume,
)

SHAPE, APPEARANCE = "shape", "appearance"
"""What slots of a thing belong to that say what it looks like."""


@dataclass(kw_only=True, eq=False)
class Entity(Frame):
    """A physical thing."""

    designator: Designator | None = field(default=None, init=False, repr=False)
    """How the task refers to it."""
    individual: str | None = field(default=None, init=False)
    """Which one it is, once one has been chosen."""
    parts: dict[str, Entity] = field(default_factory=dict, init=False, repr=False)
    """What it is made of, by the names of the slots that they fill."""

    def believe(self, name: str, value: Value | Frame | None, status: Status, confidence: float = 1.0) -> None:
        """What is shared with a part changes there as well."""
        super().believe(name, value, status, confidence)
        whole = getattr(self, "whole", None) if name in self.shares else None
        for other in (whole, *(part for part in self.parts.values() if name in part.shares)):
            if other is not None and name in other.beliefs and not other.agrees_on(name, value, self.beliefs[name]):
                other.believe(name, value, status, confidence)

    def agrees_on(self, name: str, value: Value | Frame | None, belief: Belief) -> bool:
        return self.beliefs[name] == belief and getattr(self, name) == value

    def take_part(self, name: str, part: Entity) -> None:
        """Something is found to be a part of it."""
        self.parts[name], part.whole, part.name = part, self, name

    @property
    def label(self) -> str:
        """The name of the individual, or of the kind as long as any would do."""
        return self.individual or self.kind


@dataclass(kw_only=True, eq=False)
class Substance(Entity):
    """What fills a vessel, such as milk.  It cannot be picked up by itself."""

    kept_in: VesselWord | None = word()
    """The kind of vessel that it usually comes in."""
    texture: Texture | None = word()
    """How it feels and moves: thin, thick, powdery and so on."""
    temperature: Temperature | None = slot(unit="°C", is_background=True, varies=True)
    """At which it is usually kept."""
    colour: Colour | None = word(aspect=APPEARANCE)


@dataclass(kw_only=True, eq=False)
class Liquid(Substance):
    """A substance that flows, such as water."""

    texture: Texture | None = word("thin", 0.7, thick=0.25)


@dataclass(kw_only=True, eq=False)
class Surface(Entity):
    """Something things are put down on, which a robot can drive up to."""

    keeps_things: typing.ClassVar[bool] = True
    """Whether things are put there on purpose."""

    clear: bool | None = slot(True, 0.7, varies=True)
    hard: bool | None = slot(True, 0.9, is_background=True)
    """Whether something fragile that lands there breaks."""


@dataclass(kw_only=True, eq=False)
class Furniture(Surface):
    """Something that stands in a room and could stand elsewhere, for things to be put in or on, or for people to sit or lie on."""


@dataclass(kw_only=True, eq=False)
class Fixture(Surface):
    """A part of the room itself, or something that is built into it."""


@dataclass(kw_only=True, eq=False)
class Floor(Fixture):
    """What everything stands on, and where things end up that fall."""

    keeps_things: typing.ClassVar[bool] = False


@dataclass(kw_only=True, eq=False)
class Countertop(Furniture):
    """A work surface along the wall."""


@dataclass(kw_only=True, eq=False)
class Table(Furniture):
    """A board on legs that things are put on."""


@dataclass(kw_only=True, eq=False)
class DiningTable(Table):
    """A table people eat at."""


@dataclass(kw_only=True, eq=False)
class Shelf(Furniture):
    """An open board on the wall."""


@dataclass(kw_only=True, eq=False)
class Sink(Fixture):
    """A basin with a draining board."""


@dataclass(kw_only=True, eq=False)
class CutleryTray(Surface):
    """An open tray with compartments for knives, forks and spoons."""


@dataclass(kw_only=True, eq=False)
class Robot(Entity):
    """A mobile robot with one hand."""

    location: Surface | None = slot(transient=True)
    hand_empty: bool | None = slot(True, 0.9, transient=True)
    payload: Mass | None = slot(3, 1.0, unit="kg")


@dataclass(kw_only=True, eq=False)
class Person(Entity):
    """Somebody who is in the room."""

    location: Surface | None = slot(transient=True)
    """What they sit or stand at."""
    seat: str | None = slot(transient=True, is_text=True, is_background=True)
    """Which place at the table, if it has a name such as seat 1."""


@dataclass(kw_only=True, eq=False)
class Item(Entity):
    """Something a robot can pick up."""

    serves: typing.ClassVar[tuple[str, ...]] = ()
    """What it is good for.  Things that serve the same purpose can stand in for each other."""

    location: Surface | None = slot(varies=True)
    present: bool | None = slot(True, 0.9, transient=True)
    """Whether it is where it is believed to be."""
    held: bool | None = slot(False, 0.95, transient=True)
    seat: str | None = slot(transient=True, is_text=True, is_background=True)
    """The place at a table that it is laid for."""
    width: Length | None = slot(unit="mm")
    """How wide it is: its shorter extent across, without a handle."""
    height: Length | None = slot(unit="mm")
    has_handle: bool | None = slot()
    weight: Mass | None = slot(0.3, 0.2, unit="kg", critical=True, varies=True)
    """With whatever is in it."""
    material: MaterialWord | None = word()
    """What it is made of, for the most part: ceramic, glass, plastic and so on.  See ``materials.py``."""
    form: Form | None = word(aspect=SHAPE)
    """What it roughly is as a solid: a cylinder, a box, a disc and so on.  See ``looks.py``."""
    length: Length | None = slot(unit="mm", is_background=True, aspect=SHAPE)
    """Its longest extent across, with a handle if it has one."""
    open_at: OpenAt | None = word(aspect=SHAPE)
    """The side on which one can get at its inside: top, or none."""
    colour: Colour | None = word(aspect=APPEARANCE)
    finish: Finish | None = word(aspect=APPEARANCE)
    """How its surface looks: shiny, matt or transparent."""
    washing_care: Care | None = word()
    """How careful one has to be when washing it.  If nobody says so of the thing itself, that depends on its material."""


@dataclass(kw_only=True, eq=False)
class Vessel(Item, HasWashedState):
    """An item that holds food or drink."""

    capacity: Volume | None = slot(unit="ml")
    """How much usually fits in."""


@dataclass(kw_only=True, eq=False)
class Cup(Vessel, HasStackedState):
    """A small vessel with a handle, for hot drinks."""

    serves: typing.ClassVar[tuple[str, ...]] = ("drinking",)

    location: Surface | None = slot(Shelf, 0.6, varies=True)
    width: Length | None = slot(80, 0.6, unit="mm", span=(65, 100))
    height: Length | None = slot(95, 0.6, unit="mm", span=(75, 120))
    has_handle: bool | None = slot(True, 0.9)
    weight: Mass | None = slot(0.3, 0.5, unit="kg", span=(0.15, 0.7), critical=True, varies=True)
    capacity: Volume | None = slot(250, 0.5, unit="ml", span=(150, 350))
    material: MaterialWord | None = word("ceramic", 0.75, plastic=0.1, steel=0.05)
    form: Form | None = word("cylinder", 0.85, cone=0.1, aspect=SHAPE)
    length: Length | None = slot(115, 0.5, unit="mm", span=(95, 140), is_background=True, aspect=SHAPE)
    open_at: OpenAt | None = word("top", 0.98, aspect=SHAPE)
    colour: Colour | None = word("white", 0.45, blue=0.1, aspect=APPEARANCE)
    finish: Finish | None = word("shiny", 0.7, matt=0.25, aspect=APPEARANCE)


@dataclass(kw_only=True, eq=False)
class Glass(Vessel, HasStackedState):
    """A drinking vessel without a handle."""

    serves: typing.ClassVar[tuple[str, ...]] = ("drinking",)

    location: Surface | None = slot(Shelf, 0.6, varies=True)
    width: Length | None = slot(70, 0.6, unit="mm", span=(55, 90))
    height: Length | None = slot(120, 0.5, unit="mm", span=(100, 170))
    has_handle: bool | None = slot(False, 0.95)
    weight: Mass | None = slot(0.3, 0.5, unit="kg", span=(0.12, 0.6), critical=True, varies=True)
    capacity: Volume | None = slot(300, 0.5, unit="ml", span=(200, 500))
    material: MaterialWord | None = word("glass", 0.93, plastic=0.05)
    form: Form | None = word("cylinder", 0.7, cone=0.25, aspect=SHAPE)
    length: Length | None = slot(70, 0.5, unit="mm", span=(55, 90), is_background=True, aspect=SHAPE)
    open_at: OpenAt | None = word("top", 0.98, aspect=SHAPE)
    colour: Colour | None = word("clear", 0.9, aspect=APPEARANCE)
    finish: Finish | None = word("transparent", 0.95, aspect=APPEARANCE)


@dataclass(kw_only=True, eq=False)
class Bowl(Vessel, HasStackedState):
    """A round, open dish."""

    serves: typing.ClassVar[tuple[str, ...]] = ("eating from",)

    location: Surface | None = slot(Shelf, 0.7, varies=True)
    width: Length | None = slot(160, 0.5, unit="mm", span=(120, 220))
    height: Length | None = slot(70, 0.6, unit="mm", span=(45, 100))
    has_handle: bool | None = slot(False, 0.95)
    weight: Mass | None = slot(0.4, 0.5, unit="kg", span=(0.2, 0.9), critical=True, varies=True)
    capacity: Volume | None = slot(500, 0.4, unit="ml", span=(300, 900))
    material: MaterialWord | None = word("ceramic", 0.65, plastic=0.12, glass=0.1, steel=0.05)
    form: Form | None = word("bowl", 0.95, aspect=SHAPE)
    length: Length | None = slot(160, 0.5, unit="mm", span=(120, 220), is_background=True, aspect=SHAPE)
    open_at: OpenAt | None = word("top", 1.0, aspect=SHAPE)
    colour: Colour | None = word("white", 0.45, aspect=APPEARANCE)
    finish: Finish | None = word("shiny", 0.7, matt=0.2, aspect=APPEARANCE)


@dataclass(kw_only=True, eq=False)
class Jug(Vessel):
    """A vessel with a handle, for pouring."""

    serves: typing.ClassVar[tuple[str, ...]] = ("pouring",)

    location: Surface | None = slot(Countertop, 0.5, varies=True)
    width: Length | None = slot(110, 0.4, unit="mm", span=(85, 140))
    height: Length | None = slot(230, 0.6, unit="mm", span=(170, 290))
    has_handle: bool | None = slot(True, 0.9)
    weight: Mass | None = slot(0.9, 0.4, unit="kg", span=(0.4, 2.2), critical=True, varies=True)
    capacity: Volume | None = slot(1500, 0.5, unit="ml", span=(800, 2000))
    material: MaterialWord | None = word("glass", 0.45, ceramic=0.25, plastic=0.25)
    form: Form | None = word("cylinder", 0.7, cone=0.2, aspect=SHAPE)
    length: Length | None = slot(160, 0.5, unit="mm", span=(120, 200), is_background=True, aspect=SHAPE)
    open_at: OpenAt | None = word("top", 0.98, aspect=SHAPE)
    colour: Colour | None = word("clear", 0.45, white=0.3, aspect=APPEARANCE)
    finish: Finish | None = word("transparent", 0.5, shiny=0.4, aspect=APPEARANCE)


@dataclass(kw_only=True, eq=False)
class Plate(Item, HasWashedState, HasStackedState):
    """A flat dish."""

    serves: typing.ClassVar[tuple[str, ...]] = ("eating from",)

    location: Surface | None = slot(Shelf, 0.7, varies=True)
    width: Length | None = slot(250, 0.6, unit="mm", span=(190, 300))
    height: Length | None = slot(25, 0.7, unit="mm", span=(15, 35))
    has_handle: bool | None = slot(False, 1.0)
    weight: Mass | None = slot(0.5, 0.5, unit="kg", span=(0.3, 0.8), critical=True, varies=True)
    material: MaterialWord | None = word("ceramic", 0.85, glass=0.05, plastic=0.05)
    form: Form | None = word("disc", 0.95, aspect=SHAPE)
    length: Length | None = slot(250, 0.6, unit="mm", span=(190, 300), is_background=True, aspect=SHAPE)
    open_at: OpenAt | None = word("top", 1.0, aspect=SHAPE)
    colour: Colour | None = word("white", 0.6, aspect=APPEARANCE)
    finish: Finish | None = word("shiny", 0.75, matt=0.2, aspect=APPEARANCE)


@dataclass(kw_only=True, eq=False)
class Food(Item, HasCutState):
    """Something to eat that can be picked up."""

    serves: typing.ClassVar[tuple[str, ...]] = ("eating",)

    location: Surface | None = slot(Countertop, 0.3, varies=True)
    has_handle: bool | None = slot(False, 0.95)


@dataclass(kw_only=True, eq=False)
class Fruit(Food, HasWashedState):
    """A sweet part of a plant that is mostly eaten raw."""


@dataclass(kw_only=True, eq=False)
class Apple(Fruit, HasPeeledState, HasGratedState, HasCookedState):
    """A round fruit."""

    location: Surface | None = slot(Countertop, 0.5, varies=True)
    width: Length | None = slot(75, 0.7, unit="mm", span=(60, 90))
    height: Length | None = slot(75, 0.7, unit="mm", span=(60, 90))
    has_handle: bool | None = slot(False, 1.0)
    weight: Mass | None = slot(0.18, 0.8, unit="kg", span=(0.1, 0.28), critical=True, varies=True)
    form: Form | None = word("ball", 0.95, aspect=SHAPE)
    length: Length | None = slot(75, 0.7, unit="mm", span=(60, 90), is_background=True, aspect=SHAPE)
    open_at: OpenAt | None = word("none", 1.0, aspect=SHAPE)
    colour: Colour | None = word("red", 0.5, green=0.35, yellow=0.1, aspect=APPEARANCE)
    finish: Finish | None = word("shiny", 0.6, matt=0.4, aspect=APPEARANCE)


@dataclass(kw_only=True, eq=False)
class Cutlery(Item, HasWashedState, HasSortedState):
    """What food is cut and eaten with, with a handle."""

    location: Surface | None = slot(CutleryTray, 0.8, alternatives=(("Drawer", 0.2),), varies=True)
    material: MaterialWord | None = word("steel", 0.9, plastic=0.05)
    form: Form | None = word("bar", 0.9, aspect=SHAPE)
    length: Length | None = slot(200, 0.6, unit="mm", span=(140, 230), is_background=True, aspect=SHAPE)
    open_at: OpenAt | None = word("none", 1.0, aspect=SHAPE)
    colour: Colour | None = word("silver", 0.9, aspect=APPEARANCE)
    finish: Finish | None = word("shiny", 0.8, matt=0.2, aspect=APPEARANCE)


@dataclass(kw_only=True, eq=False)
class Knife(Cutlery):
    """A table knife."""

    serves: typing.ClassVar[tuple[str, ...]] = ("cutting",)

    width: Length | None = slot(20, 0.6, unit="mm", span=(16, 26))
    height: Length | None = slot(8, 0.5, unit="mm", span=(4, 14))
    has_handle: bool | None = slot(True, 0.9)
    weight: Mass | None = slot(0.07, 0.6, unit="kg", span=(0.04, 0.12), critical=True, varies=True)


@dataclass(kw_only=True, eq=False)
class Spoon(Cutlery):
    """A spoon for eating."""

    serves: typing.ClassVar[tuple[str, ...]] = ("scooping",)

    width: Length | None = slot(42, 0.6, unit="mm", span=(28, 48))
    height: Length | None = slot(20, 0.5, unit="mm", span=(12, 28))
    has_handle: bool | None = slot(True, 0.9)
    weight: Mass | None = slot(0.05, 0.6, unit="kg", span=(0.02, 0.08), critical=True, varies=True)
    length: Length | None = slot(180, 0.6, unit="mm", span=(130, 220), is_background=True, aspect=SHAPE)


ENTITIES: tuple[type[Entity], ...] = (
    Item, Vessel, Surface, Robot, Person, Substance, Liquid,
    Countertop, Table, DiningTable, Shelf, Sink, Cup, Glass, Bowl, Jug, Plate, Food, Fruit, Apple,
    CutleryTray, Cutlery, Knife, Spoon, Floor, Furniture, Fixture,
)  # fmt: skip
"""Every hand-written kind.  Kinds learned later are kept by the knowledge base instead."""
