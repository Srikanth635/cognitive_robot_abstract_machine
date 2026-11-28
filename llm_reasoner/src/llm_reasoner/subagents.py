"""
The sub-agents an orchestrator asks: one per subsystem, each reasoning by a method of its
own.

.. note:: The sub-agents are empty: each is named and described, and answers nothing yet.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

from krrood.patterns.classproperty import classproperty


# %% names
class SubAgentName(StrEnum):
    """
    The sub-agents, each named for the subsystem it speaks for.
    """

    GENERAL_KNOWLEDGE = "general_knowledge"
    """
    What an action of a kind needs, whatever the scene.
    """

    BELIEF_STATE = "belief_state"
    """
    The world as the robot believes it now.
    """

    INNER_WORLD = "inner_world"
    """
    What a simulation of the believed world shows.
    """

    EPISODIC_MEMORY = "episodic_memory"
    """
    What recorded runs show.
    """

    DOCUMENTS = "documents"
    """
    What published sources state.
    """


# %% the interface
@dataclass(kw_only=True)
class SubAgent(ABC):
    """
    One subsystem an orchestrator asks. Sub-agents differ in how they reason, so that no
    question about the same thing is answered by two of them.
    """

    @classproperty
    @abstractmethod
    def name(cls) -> SubAgentName:
        """
        The name the orchestrator knows the sub-agent by.
        """


# %% the sub-agents
@dataclass(kw_only=True)
class GeneralKnowledgeSubAgent(SubAgent):
    """
    Reasons with a language model held to the ontologies: the roles, quantities, phases
    and conditions of a kind of action. It never reads a world.
    """

    @classproperty
    def name(cls) -> SubAgentName:
        return SubAgentName.GENERAL_KNOWLEDGE


@dataclass(kw_only=True)
class BeliefStateSubAgent(SubAgent):
    """
    Reasons by lookups and algorithms on the believed world: which individuals exist
    now, what they are and how they relate.
    """

    @classproperty
    def name(cls) -> SubAgentName:
        return SubAgentName.BELIEF_STATE


@dataclass(kw_only=True)
class InnerWorldSubAgent(SubAgent):
    """
    Reasons with a simulator: what needs physics or rendering to tell, such as how a
    candidate action turns out.
    """

    @classproperty
    def name(cls) -> SubAgentName:
        return SubAgentName.INNER_WORLD


@dataclass(kw_only=True)
class EpisodicMemorySubAgent(SubAgent):
    """
    Reasons from recorded runs: what was done before, how it went and what follows from
    it.
    """

    @classproperty
    def name(cls) -> SubAgentName:
        return SubAgentName.EPISODIC_MEMORY


@dataclass(kw_only=True)
class DocumentsSubAgent(SubAgent):
    """
    Reasons from published sources: the values they state, each with where it is stated.
    """

    @classproperty
    def name(cls) -> SubAgentName:
        return SubAgentName.DOCUMENTS
