"""
What the frames say about a table that is set, in the classes of the digital twin.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum, StrEnum

from kr_systems import Model
from krrood.entity_query_language.factories import entity, variable
from kr_systems.knowledge_systems.frames.frame_classes import scenarios
from kr_systems.knowledge_systems.frames.digital_twin import Correspondence, Frames, KnownSlot
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    DrinkingContainer,
)
from typing_extensions import Self

from kr_systems.planner.exceptions import PositionNotKnown
from kr_systems.planner.goals.goals_from_frames import GoalsFromFrames

# %% where something is, seen from a chair


class Column(IntEnum):
    """
    How far to the side something is, seen from the chair.
    """

    FAR_LEFT = -2
    LEFT = -1
    MIDDLE = 0
    RIGHT = 1
    FAR_RIGHT = 2


class Row(IntEnum):
    """
    How far from the chair something is.
    """

    FRONT = 0
    BACK = 1


@dataclass(frozen=True)
class PositionInWords:
    """
    A position at a seat, and how the frames describe it.
    """

    words: str
    """
    The description in the frames.
    """

    column: Column
    """
    How far to the side it is.
    """

    row: Row
    """
    How far from the chair it is.
    """


class Position(PositionInWords, Enum):
    """
    The positions at a seat that have an area on the table.
    """

    FAR_LEFT = ("far left", Column.FAR_LEFT, Row.FRONT)
    LEFT = ("left", Column.LEFT, Row.FRONT)
    MIDDLE = ("middle", Column.MIDDLE, Row.FRONT)
    RIGHT = ("right", Column.RIGHT, Row.FRONT)
    FAR_RIGHT = ("far right", Column.FAR_RIGHT, Row.FRONT)
    BACK_FAR_LEFT = ("back far left", Column.FAR_LEFT, Row.BACK)
    BACK_LEFT = ("back left", Column.LEFT, Row.BACK)
    BACK_MIDDLE = ("back middle", Column.MIDDLE, Row.BACK)
    BACK_RIGHT = ("back right", Column.RIGHT, Row.BACK)
    BACK_FAR_RIGHT = ("back far right", Column.FAR_RIGHT, Row.BACK)

    @classmethod
    def from_words(cls, *, words: str) -> Self:
        """
        :param words: How a frame describes a position.
        :raises PositionNotKnown: If there is no area for it.
        """
        said = {SAME_WORD.get(word, word) for word in words.lower().split()}
        found = next((each for each in cls if set(each.words.split()) == said), None)
        if found is None:
            raise PositionNotKnown(
                words=words, known_words=tuple(each.words for each in cls)
            )
        return found


SAME_WORD = {"centre": "middle", "center": "middle", "behind": "back"}
"""
Other words for the same part of a seat, by which a language model may call it.
"""


# %% what belongs to a meal


class SizeSlot(StrEnum):
    """
    The slots of a frame that say how much room a thing takes on a table.
    """

    WIDTH = "width"
    LENGTH = "length"


@dataclass(frozen=True, kw_only=True)
class SettingItem:
    """
    One thing that belongs to a meal, with what the frames say about its size.
    """

    frame_name: str
    """
    The frame for such things.
    """

    annotation_type: type[HasRootBody] | None
    """
    What the digital twin calls such things.

    None if it has no class for them.
    """

    width: float | None
    """
    How wide it usually is, in metres.

    None if nobody can tell.
    """

    length: float | None
    """
    How long it usually is, in metres.

    None if nobody can tell.
    """

    position: Position | None = None
    """
    Where at a seat it belongs.

    None if everybody shares it.
    """

    @property
    def accepted_type(self) -> type[HasRootBody] | None:
        """
        What will do as well: one can drink from a mug where a cup is usual.
        """
        if self.annotation_type is not None and issubclass(
            self.annotation_type, DrinkingContainer
        ):
            return DrinkingContainer
        return self.annotation_type


@dataclass(frozen=True, kw_only=True)
class TableSetting:
    """
    What belongs on a table for a meal.
    """

    at_each_seat: tuple[SettingItem, ...]
    """
    What everybody needs, in the order in which it is put down.
    """

    shared: tuple[SettingItem, ...]
    """
    What is there once for everybody.
    """

    without_place: tuple[tuple[SettingItem, str], ...] = ()
    """
    What everybody needs and what nobody can tell the place or the size of, with how the
    frames describe its place.
    """


@dataclass(kw_only=True)
class SettingsFromFrames:
    """
    Reads table settings out of the frame system.
    """

    frames: Frames
    """
    The frames that are asked.
    """

    correspondence: Correspondence = field(default_factory=Correspondence)
    """
    What the digital twin calls the things that the frames are about.
    """

    model: Model | None = None
    """
    The language model that is asked what belongs to a meal that no frame is about.

    If there is none, nobody is asked.
    """

    def setting_for_meal(self, *, meal: str) -> TableSetting:
        """
        :param meal: The word for the meal, which can be one that no frame is about yet.
        :return: What belongs on the table for a meal.
        """
        asked = GoalsFromFrames(frames=self.frames, model=self.model)
        scenario = asked.scenario(general=scenarios.SetTable, word=meal)
        at_each_seat, without_place, taken = [], [], set()
        for words, kind in scenario.setting.layout.items():
            try:
                position = Position.from_words(words=words)
            except PositionNotKnown:
                position = None
            item = self._item(frame_name=kind, position=position)
            is_clear = position is not None and position not in taken
            if not is_clear or None in (item.width, item.length):
                without_place.append((item, words))
                continue
            taken.add(position)
            at_each_seat.append(item)
        return TableSetting(
            at_each_seat=tuple(at_each_seat),
            shared=tuple(self._item(frame_name=kind) for kind in scenario.shared),
            without_place=tuple(without_place),
        )

    def _item(
        self, *, frame_name: str, position: Position | None = None
    ) -> SettingItem:
        """
        :return: One thing of a setting, with its class and its usual size.
        """
        asked = GoalsFromFrames(frames=self.frames, model=self.model)
        self.frames = asked.get_to_know(frame_name=frame_name)
        return SettingItem(
            frame_name=frame_name,
            annotation_type=self.correspondence.annotation(frame_name),
            width=self._usual_size(frame_name=frame_name, slot_name=SizeSlot.WIDTH),
            length=self._usual_size(frame_name=frame_name, slot_name=SizeSlot.LENGTH),
            position=position,
        )

    def _usual_size(self, *, frame_name: str, slot_name: SizeSlot) -> float | None:
        """
        :return: What a frame says is usual for one of its sizes, in metres, or None if
            it says nothing.
        """
        frame = self.frames.catalogue.frame(frame_name)
        slot = variable(KnownSlot, domain=frame.slots)
        found = entity(slot).where(slot.name == slot_name.value).tolist()
        if not found or found[0].typical is None:
            return None
        return found[0].typical.si
