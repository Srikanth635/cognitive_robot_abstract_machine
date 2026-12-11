"""
What checking how far an activity is done in a home finds: how each slot of a frame
stands, and how each frame stands.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from llm_reasoner.ontology.vocabulary.generated.perspectives.frame_perspective import (
    SlotDefinition,
)
from llm_reasoner.planner.exceptions import (
    SlotKeyNotInFrame,
)


# %% what a check finds
class SlotState(StrEnum):
    """
    How a slot stands in a home.
    """

    LAID = "laid"
    """
    A thing of the home fills the slot and every condition locating it holds.
    """

    OPEN = "open"
    """
    Nothing fills the slot yet.
    """

    LEFT_OUT = "left_out"
    """
    The home fills the slot with nothing, so it is not to be filled.
    """


class OpenReason(StrEnum):
    """
    Why a slot is open.
    """

    NO_KIND_STATED = "no_kind_stated"
    """
    Nothing says which kind of thing of the home fills the slot.
    """

    NOTHING_OF_ITS_KIND = "nothing_of_its_kind"
    """
    The home holds no thing of the slot's kinds that is not laid elsewhere.
    """

    LOCATED_BY_SOMETHING_NOT_LAID = "located_by_something_not_laid"
    """
    The thing is located by another thing that is not laid yet.
    """

    CANNOT_BE_JUDGED = "cannot_be_judged"
    """
    The home cannot tell whether a thing of the slot's kinds lies as stated.
    """

    NOTHING_IN_PLACE = "nothing_in_place"
    """
    No thing of the slot's kinds lies as stated.
    """


@dataclass(frozen=True, kw_only=True)
class SlotCheck:
    """
    How one slot stands in a home.
    """

    slot: SlotDefinition
    """
    The slot.
    """

    kinds: tuple[str, ...]
    """
    The kinds of thing of the home that fill the slot.
    """

    located_by: tuple[str, ...]
    """
    The keys of the slots of the same frame whose things the slot's thing is located
    by, which have to be laid before it.
    """

    is_needed: bool
    """
    Whether the frame is not done without the slot filled.
    """

    state: SlotState
    """
    How the slot stands.
    """

    filled_by: str | None
    """
    The name of the thing filling a laid slot.
    """

    open_reason: OpenReason | None
    """
    Why an open slot is open.
    """

    @property
    def slot_key(self) -> str:
        """
        The key of the slot.
        """
        return self.slot.slot_key


@dataclass(frozen=True, kw_only=True)
class FrameCheck:
    """
    How the slots of one frame stand in a home.
    """

    frame_label: str
    """
    What the frame stands for, in words.
    """

    slots: list[SlotCheck]
    """
    The slots a thing fills, in the order the frame lists them.
    """

    @property
    def is_done(self) -> bool:
        """
        Whether every needed slot is laid.
        """
        return all(
            slot.state is SlotState.LAID for slot in self.slots if slot.is_needed
        )

    def slot_check(self, *, slot_key: str) -> SlotCheck:
        """
        :param slot_key: The key of a slot of the frame.
        :return: How that slot stands.
        :raises SlotKeyNotInFrame: When the frame has no slot of that key.
        """
        for slot in self.slots:
            if slot.slot_key == slot_key:
                return slot
        raise SlotKeyNotInFrame(
            slot_key=slot_key,
            frame_label=self.frame_label,
            slot_keys=[slot.slot_key for slot in self.slots],
        )


@dataclass(frozen=True, kw_only=True)
class GoalCheck:
    """
    How far an activity is done in a home.
    """

    activity: FrameCheck
    """
    How what the activity needs once stands.
    """

    sets: list[FrameCheck]
    """
    How each set of things the activity gives a person or a place stands.
    """

    @property
    def is_done(self) -> bool:
        """
        Whether what the activity needs once and every set is done.
        """
        return self.activity.is_done and all(each.is_done for each in self.sets)

    def frame_check(self, *, set_number: int | None) -> FrameCheck:
        """
        :param set_number: Which set, counted from zero; ``None`` for what the activity
            needs once.
        :return: How the slots of that frame stand.
        """
        if set_number is None:
            return self.activity
        return self.sets[set_number]
