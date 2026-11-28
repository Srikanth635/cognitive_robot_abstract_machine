"""
Orchestrators the tests give a backend, each named for how it answers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from typing_extensions import Any

from llm_reasoner.orchestrator import Orchestrator
from llm_reasoner.resolver.reflection import Slot


# %% an orchestrator whose findings are fixed
@dataclass(kw_only=True)
class OrchestratorAnsweringAsScripted(Orchestrator):
    """
    An orchestrator that resolves every query with the assignments it was given, and
    keeps the slots it was asked about.
    """

    assignments: list[dict[str, Any]]
    """
    The values of the open slots by access path, one mapping per resolved designator.
    """

    slots_asked_about: list[list[Slot]] = field(default_factory=list, init=False)
    """
    The slots of each query it was asked to resolve, in order.
    """

    def slot_assignments(self, *, slots: list[Slot]) -> list[dict[str, Any]]:
        """
        Unlike :meth:`Orchestrator.slot_assignments`, answers with the given
        assignments.
        """
        self.slots_asked_about.append(slots)
        return self.assignments
