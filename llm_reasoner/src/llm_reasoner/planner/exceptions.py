"""
The errors of the planner.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.exceptions import LLMReasonerError


# %% views of an activity
@dataclass(kw_only=True)
class InstructionsOfAnotherActivity(LLMReasonerError):
    """
    A view of an activity was to be written from instructions for another task.
    """

    activity: str
    """
    The activity whose view was to be written.
    """

    instructed_task: str
    """
    The task the instructions were written for.
    """

    def error_message(self) -> str:
        return (
            f"a view of the activity '{self.activity}' was to be written from "
            f"instructions for '{self.instructed_task}'"
        )

    def suggest_correction(self) -> str:
        return "write the view from the instructions written for the same activity"


# %% the goal check
@dataclass(kw_only=True)
class ActivityWithoutOneFrame(LLMReasonerError):
    """
    How far an activity is done was asked of a description that does not hold exactly
    one frame for the activity as a whole.
    """

    activity: str
    """
    The activity asked about.
    """

    frame_count: int
    """
    How many frames of the description are no set of another frame.
    """

    def error_message(self) -> str:
        return (
            f"the description of '{self.activity}' holds {self.frame_count} frames "
            "for the activity as a whole, where the check needs exactly one"
        )

    def suggest_correction(self) -> str:
        return "write the view of what the activity needs before checking how far it is done"


@dataclass(kw_only=True)
class SlotKeyNotInFrame(LLMReasonerError):
    """
    How a slot stands was asked of a frame that has no slot of its key.
    """

    slot_key: str
    """
    The key asked about.
    """

    frame_label: str
    """
    What the frame stands for, in words.
    """

    slot_keys: list[str]
    """
    The keys of the slots the frame has.
    """

    def error_message(self) -> str:
        return (
            f"the frame '{self.frame_label}' has no slot '{self.slot_key}'; its slots "
            f"are {self.slot_keys}"
        )

    def suggest_correction(self) -> str:
        return "ask about a slot the frame lists"
