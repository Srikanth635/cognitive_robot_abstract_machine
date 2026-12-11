"""
The frames of an activity as one home fills them: the frame of the activity as a whole,
and the slots of a frame that a kind of thing of the home fills.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    EntitySpecification,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.frame_perspective import (
    FrameDefinition,
    SlotDefinition,
)
from llm_reasoner.ontology.vocabulary.terms import ConceptReference
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.exceptions import (
    ActivityWithoutOneFrame,
)
from llm_reasoner.planner.home_kinds import HomeKinds


# %% the frames as one home fills them
@dataclass(frozen=True, kw_only=True)
class SlotInHome:
    """
    A slot of a frame with what the home fills it with.
    """

    slot: SlotDefinition
    """
    The slot.
    """

    kinds: tuple[str, ...]
    """
    The kinds of thing of the home that fill it.
    """

    is_left_out: bool
    """
    Whether the home fills it with nothing.
    """

    @property
    def entity(self) -> EntitySpecification:
        """
        What conditions name the filler of the slot by.
        """
        return self.slot.stands_for_role.has_entity_specification

    @property
    def is_needed(self) -> bool:
        """
        Whether the frame is not done without the slot filled.
        """
        return not self.is_left_out and (self.slot.minimum_count or 0) >= 1


@dataclass(frozen=True, kw_only=True)
class HomeFrames:
    """
    The frames of an activity's description with what one home changes of them.
    """

    stereotype: ActivityStereotype
    """
    The description of the activity as written for the home.
    """

    def frame_of_the_activity(self) -> FrameDefinition:
        """
        :return: The frame of the activity as a whole: the one that specialises no
            frame and fills no slot of another.
        :raises ActivityWithoutOneFrame: When the description holds no such frame or
            several.
        """
        general = [frame for frame in self._frames() if frame.parent_frame is None]
        filling_a_slot = {
            id(slot.filler_frame) for frame in general for slot in frame.has_slot
        }
        whole = [frame for frame in general if id(frame) not in filling_a_slot]
        if len(whole) != 1:
            raise ActivityWithoutOneFrame(
                activity=self.stereotype.activity, frame_count=len(whole)
            )
        return whole[0]

    def slots_filled_by_things(self, *, frame: FrameDefinition) -> list[SlotInHome]:
        """
        :param frame: A frame of the activity in general.
        :return: Its slots that stand for a kind of thing, each with what the home
            fills it with.
        """
        overrides = {
            id(slot): override
            for home_frame in self._frames()
            if home_frame.parent_frame is frame
            for override in home_frame.has_override
            for slot in override.overrides_slot
        }
        return [
            SlotInHome(
                slot=slot,
                kinds=tuple(
                    HomeKinds.kind_name(concept=replacement)
                    for replacement in overrides[id(slot)].replacement_entity
                    if isinstance(replacement, ConceptReference)
                )
                if id(slot) in overrides
                else (),
                is_left_out=id(slot) in overrides
                and bool(overrides[id(slot)].suppress_default),
            )
            for slot in frame.has_slot
            if slot.stands_for_role is not None
        ]

    def _frames(self) -> list[FrameDefinition]:
        """
        :return: Every frame the description holds, in the order it holds them.
        """
        return [
            perspective
            for perspective in self.stereotype.description.has_perspective
            if isinstance(perspective, FrameDefinition)
        ]
