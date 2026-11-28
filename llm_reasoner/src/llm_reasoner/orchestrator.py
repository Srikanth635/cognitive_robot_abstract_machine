"""
The orchestrator: the one agent a resolution asks, which decides what to ask of which
sub-agent and gathers what they find.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING, Any

from llm_reasoner.exceptions import OpenSlotsUnresolved
from llm_reasoner.subagents import (
    BeliefStateSubAgent,
    DocumentsSubAgent,
    EpisodicMemorySubAgent,
    GeneralKnowledgeSubAgent,
    InnerWorldSubAgent,
    SubAgent,
)

if TYPE_CHECKING:
    from llm_reasoner.resolver.reflection import Slot


# %% the orchestrator
@dataclass(kw_only=True)
class Orchestrator:
    """
    Resolves what a query leaves open by asking the sub-agents below it, so that every
    value rests on a subsystem rather than on a model's guess.

    .. note:: The orchestrator resolves nothing yet: its sub-agents are empty, so a query
        with an open slot is refused.
    """

    subagents: list[SubAgent] = field(
        default_factory=lambda: [
            GeneralKnowledgeSubAgent(),
            BeliefStateSubAgent(),
            InnerWorldSubAgent(),
            EpisodicMemorySubAgent(),
            DocumentsSubAgent(),
        ]
    )
    """
    The sub-agents the orchestrator may ask, one per subsystem.
    """

    def slot_assignments(self, *, slots: list[Slot]) -> list[dict[str, Any]]:
        """
        :param slots: Every reflected slot of the query, given and open.
        :return: The values of the open slots by access path, one mapping per resolved
            designator, best first.
        :raises OpenSlotsUnresolved: Always, until a sub-agent resolves slots.
        """
        raise OpenSlotsUnresolved(
            slot_paths=[slot.path for slot in slots if slot.is_open],
            subagent_names=[subagent.name for subagent in self.subagents],
        )
