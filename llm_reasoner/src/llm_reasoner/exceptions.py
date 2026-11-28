"""
The root of every error this package raises, and the errors of the orchestrator.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass

from krrood.exceptions import DataclassException
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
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
    A query leaves slots open that no sub-agent of the orchestrator resolves.
    """

    slot_paths: list[str]
    """
    The access paths of the open slots.
    """

    subagent_names: list[SubAgentName]
    """
    The sub-agents the orchestrator holds, none of which resolves the slots.
    """

    def error_message(self) -> str:
        return (
            f"no sub-agent resolves the open slots {', '.join(self.slot_paths)}; the "
            f"orchestrator holds {', '.join(self.subagent_names)}"
        )

    def suggest_correction(self) -> str:
        return (
            "give every slot a value in the query, or give the orchestrator a "
            "sub-agent that resolves slots"
        )
