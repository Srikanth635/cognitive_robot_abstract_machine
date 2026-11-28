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
    A query leaves slots open for which the orchestrator's sub-agents find no single
    value.
    """

    remaining_candidates: dict[str, list[str]]
    """
    The handles of the candidates left for each unresolved slot, by the slot's access
    path; none for a slot no sub-agent found a candidate for.
    """

    subagent_names: list[SubAgentName]
    """
    The sub-agents the orchestrator holds.
    """

    @property
    def slot_paths(self) -> list[str]:
        """
        The access paths of the unresolved slots.
        """
        return list(self.remaining_candidates)

    def error_message(self) -> str:
        unresolved = "; ".join(
            f"{path} ({', '.join(handles) if handles else 'no candidate found'})"
            for path, handles in self.remaining_candidates.items()
        )
        return (
            f"no single value was found for the open slots: {unresolved}; the "
            f"orchestrator holds {', '.join(self.subagent_names)}"
        )

    def suggest_correction(self) -> str:
        return (
            "give every unresolved slot a value in the query, or narrow its candidates "
            "to one, until a sub-agent resolves such slots"
        )
