"""
The belief state's sub-agent: what an orchestrator asks about the world as the robot
believes it now.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.patterns.classproperty import classproperty

from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.questions import (
    FindsIndividuals,
    IndividualsFound,
    IndividualsOfKind,
    NamedIndividual,
)
from llm_reasoner.subagents import SubAgent, SubAgentName


# %% the sub-agent
@dataclass(kw_only=True)
class BeliefStateSubAgent(SubAgent, FindsIndividuals):
    """
    Reasons by lookups and algorithms on the believed world: which individuals exist
    now, what they are and how they relate.
    """

    belief_state: BeliefState
    """
    The world as the robot believes it now.
    """

    @classproperty
    def name(cls) -> SubAgentName:
        return SubAgentName.BELIEF_STATE

    def find_individuals(self, *, question: IndividualsOfKind) -> IndividualsFound:
        return IndividualsFound(
            individuals=[
                NamedIndividual(
                    individual=individual,
                    handle=self.belief_state.handles.handle_of(individual=individual),
                )
                for individual in self.belief_state.source.individuals_of(
                    kind=question.kind
                )
            ]
        )
