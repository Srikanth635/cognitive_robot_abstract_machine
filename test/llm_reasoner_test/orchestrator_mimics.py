"""
Orchestrators the tests give a backend, each named for how it answers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from typing_extensions import Any

from krrood.patterns.classproperty import classproperty

from llm_reasoner.orchestrator import Orchestrator
from llm_reasoner.questions import (
    FindsIndividuals,
    IndividualsFound,
    IndividualsOfKind,
    NamedIndividual,
)
from llm_reasoner.resolver.reflection import Slot
from llm_reasoner.subagents import SubAgent, SubAgentName
from llm_reasoner.world.naming import HandleRegistry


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


# %% a sub-agent finding the individuals it was given
@dataclass(kw_only=True)
class SubAgentFindingGivenIndividuals(SubAgent, FindsIndividuals):
    """
    A sub-agent whose world is the individuals it was given, found by kind and named by
    handle.
    """

    individuals: list[Any]
    """
    The individuals of the sub-agent's world.
    """

    handles: HandleRegistry = field(default_factory=HandleRegistry)
    """
    Names the individuals found.
    """

    @classproperty
    def name(cls) -> SubAgentName:
        return SubAgentName.BELIEF_STATE

    def find_individuals(self, *, question: IndividualsOfKind) -> IndividualsFound:
        return IndividualsFound(
            individuals=[
                NamedIndividual(
                    individual=individual,
                    handle=self.handles.handle_of(individual=individual),
                )
                for individual in self.individuals
                if isinstance(individual, question.kind)
            ]
        )
