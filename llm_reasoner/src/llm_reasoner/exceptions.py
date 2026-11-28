"""
The root of every error this package raises, and the errors of the orchestrator, of the
tools offered to a model and of the agents asking one.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass

from krrood.exceptions import DataclassException
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from llm_reasoner.rejection import Rejection
    from llm_reasoner.subagents import SubAgentName


# %% the root
@dataclass(kw_only=True)
class LLMReasonerError(DataclassException, ABC):
    """
    The base of every error this package raises, which tells them apart from the errors
    of the packages it builds on.
    """


# %% the orchestrator
@dataclass(kw_only=True)
class OpenSlotsUnresolved(LLMReasonerError):
    """
    A query leaves slots open that the orchestrator's sub-agents give no value for.
    """

    slot_paths: list[str]
    """
    The access paths of the slots left open.
    """

    explanation: str
    """
    What the orchestrator answered about the slots it left open, in words.
    """

    subagent_names: list[SubAgentName]
    """
    The sub-agents the orchestrator could ask.
    """

    def error_message(self) -> str:
        asked = ", ".join(self.subagent_names) if self.subagent_names else "none"
        return (
            f"no value was found for the open slots {', '.join(self.slot_paths)}; the "
            f"orchestrator could ask these sub-agents: {asked}; it answered: "
            f"{self.explanation}"
        )

    def suggest_correction(self) -> str:
        return (
            "give every slot left open a value in the query, or give the orchestrator "
            "a sub-agent that can tell it"
        )


# %% tools
@dataclass(kw_only=True)
class ToolNameTaken(LLMReasonerError):
    """
    Two of the tools offered to a model have the same name.
    """

    tool_name: str
    """
    The name two tools share.
    """

    def error_message(self) -> str:
        return f"two tools offered together are both named {self.tool_name}"

    def suggest_correction(self) -> str:
        return "offer each tool once, or give one of the two a name of its own"


# %% agents
@dataclass(kw_only=True)
class ToolTurnsExhausted(LLMReasonerError):
    """
    An agent's model was still calling tools when the turns allowed for one question
    were used up.
    """

    turns: int
    """
    How many turns the agent allowed.
    """

    def error_message(self) -> str:
        return f"the model gave no accepted answer within {self.turns} turns"

    def suggest_correction(self) -> str:
        return "allow more turns, or ask a question that needs fewer tool calls"


@dataclass(kw_only=True)
class AnswerRepairsExhausted(LLMReasonerError):
    """
    An agent's model gave another refused answer after the repairs allowed were used up.
    """

    repairs: int
    """
    How many refused answers the agent sent back before giving up.
    """

    last_rejection: Rejection
    """
    Why the last answer was refused.
    """

    def error_message(self) -> str:
        return (
            f"the model's answer was refused after {self.repairs} repairs, the last "
            f"time as {type(self.last_rejection).__name__}: "
            f"{self.last_rejection.details()}"
        )

    def suggest_correction(self) -> str:
        return "allow more repairs, or give the agent a tool that answers the question"
