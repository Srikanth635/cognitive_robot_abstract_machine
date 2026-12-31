"""
Frames for how things should be in the end, such as a table set for breakfast.  They say
nothing about how to get there.
"""

from __future__ import annotations

import abc
import dataclasses
import typing
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.background import Trait, traits
from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator
from kr_systems.knowledge_systems.frames.frame_classes.entities import DiningTable, Surface
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.records import documented
from kr_systems.knowledge_systems.frames.frame_classes.scenes import Whereabouts
from kr_systems.knowledge_systems.frames.frame_classes.slots import slot


@dataclass(frozen=True, kw_only=True)
class Wanted:
    """One thing that has to be somewhere in the end."""

    what: Designator
    place: str
    spot: str

    def is_met_by(self, where: Whereabouts, fits: typing.Callable[[str, str], bool]) -> bool:
        """
        :param fits: whether the first kind will do where the second is wanted.
        """
        return (where.place, where.spot) == (self.place, self.spot) and fits(where.kind, self.what.kind)

    def __str__(self) -> str:
        return f"{self.what.kind} at {self.spot}"


@dataclass(kw_only=True, eq=False)
class Scenario(Frame, abc.ABC):
    """An end state."""

    @property
    @abc.abstractmethod
    def wanted(self) -> list[Wanted]:
        """Everything that has to be somewhere, in the order in which a person would name it."""


@dataclass(kw_only=True, eq=False)
class PlaceSetting(Frame):
    """What one person needs at the table."""

    layout: typing.ClassVar[dict[str, str]] = {}
    """What belongs where, seen from the chair."""

    table: Surface
    seat: int

    @property
    def wanted(self) -> list[Wanted]:
        return [
            Wanted(
                what=Designator(kind=kind, tag=f"seat {self.seat}, {position}"),
                place=self.table.label,
                spot=f"seat {self.seat}, {position}",
            )
            for position, kind in self.layout.items()
        ]


@dataclass(kw_only=True, eq=False)
class SetTable(Scenario):
    """A table laid for a meal: a place setting for everyone, and what is shared in the middle."""

    occasion: typing.ClassVar[str] = ""
    """The word for the meal in an instruction."""
    setting: typing.ClassVar[type[PlaceSetting]] = PlaceSetting
    shared: typing.ClassVar[tuple[str, ...]] = ()

    people: float | None = slot(2, 0.3)
    table: Surface | None = slot(DiningTable, 0.8)

    @property
    def settings(self) -> list[PlaceSetting]:
        return [self.setting(table=self.table, seat=number) for number in range(1, int(self.people) + 1)]

    @property
    def wanted(self) -> list[Wanted]:
        in_the_middle = [
            Wanted(
                what=Designator(kind=kind, tag=f"shared {number}"),
                place=self.table.label,
                spot=f"middle of the table, {number}",
            )
            for number, kind in enumerate(self.shared, start=1)
        ]
        return [want for setting in self.settings for want in setting.wanted] + in_the_middle


@dataclass(kw_only=True, eq=False)
class BreakfastSetting(PlaceSetting):
    """A plate with a knife and a spoon on its right, and a cup behind them."""

    layout: typing.ClassVar[dict[str, str]] = {
        "middle": "Plate",
        "right": "Knife",
        "far right": "Spoon",
        "back right": "Cup",
    }


@dataclass(kw_only=True, eq=False)
class BreakfastTable(SetTable):
    """A table laid for breakfast."""

    occasion: typing.ClassVar[str] = "breakfast"
    setting: typing.ClassVar[type[PlaceSetting]] = BreakfastSetting
    shared: typing.ClassVar[tuple[str, ...]] = ("MilkCarton", "BreadBasket", "JamJar")


@dataclass(frozen=True, kw_only=True)
class Position:
    where: str = documented("Seen from the chair, in a few words, e.g. right, far left, back right.")
    kind: str = documented("CamelCase class name of the one thing there, known or new.")


@dataclass(frozen=True, kw_only=True)
class ScenarioDescription:
    """Everything needed to make a :class:`SetTable` for an occasion nobody wrote one for."""

    occasion: str = documented("The word for the meal, in lower case.")
    summary: str
    setting: tuple[Position, ...] = documented("What one person needs, in the order in which it is put down.")
    shared: tuple[str, ...] = documented("Class names of what stands in the middle for everyone, one of each.")
    traits: tuple[Trait, ...] = traits()
    origin: str = "handwritten"

    def make_class(self) -> type[SetTable]:
        name = f"{self.occasion.capitalize()}Table"
        layout = {position.where: position.kind for position in self.setting}
        setting = type(
            f"{self.occasion.capitalize()}Setting", (PlaceSetting,), {"__doc__": self.summary, "layout": layout}
        )
        return dataclasses.make_dataclass(
            name,
            [],
            bases=(SetTable,),
            namespace={
                "__doc__": self.summary,
                "occasion": self.occasion,
                "setting": setting,
                "shared": self.shared,
                "described_by": self,
            },
            kw_only=True,
            eq=False,
        )


SCENARIOS: tuple[type[Scenario], ...] = (BreakfastTable,)
