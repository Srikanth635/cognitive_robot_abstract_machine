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
