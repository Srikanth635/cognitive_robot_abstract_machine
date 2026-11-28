"""
The sub-agents an orchestrator asks: one per subsystem, each an agent of its own that
reasons by a method of its own and is offered to the orchestrator's model as a tool.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from typing_extensions import Any

from llm_reasoner.agent import Agent
from llm_reasoner.tools import Tool, ToolDefinition, ToolOutcome
from llm_reasoner.world.naming import HandleRegistry


# %% names
class SubAgentName(StrEnum):
    """
    The sub-agents, each named for the subsystem it speaks for.
    """

    BELIEF_STATE = "belief_state"
    """
    The world as the robot believes it now.
    """


class SubAgentInputKey(StrEnum):
    """
    The keys of what a sub-agent takes when it is asked as a tool.
    """

    QUESTION = "question"
    """
    What the sub-agent is asked, in words.
    """


# %% the interface
@dataclass(kw_only=True)
class SubAgent(Agent, Tool, ABC):
    """
    One subsystem an orchestrator asks: an agent with a role, tools and a conversation
    of its own, which the orchestrator's model calls as a tool taking a question in
    words. Sub-agents differ in how they reason, so that no question about the same
    thing is answered by two of them.
    """

    @classproperty
    @abstractmethod
    def name(cls) -> SubAgentName:
        """
        The name the orchestrator knows the sub-agent by.
        """

    @classproperty
    @abstractmethod
    def definition_file(cls) -> Path:
        """
        The file defining the tool the sub-agent is asked by.
        """

    @property
    @abstractmethod
    def handles(self) -> HandleRegistry:
        """
        Names the individuals the sub-agent answers about.
        """

    @abstractmethod
    def answers_about(self, *, individual: Any) -> bool:
        """
        :param individual: An individual.
        :return: Whether the sub-agent's subsystem holds the individual.
        """

    @cached_property
    def definition(self) -> ToolDefinition:
        return ToolDefinition.from_file(path=self.definition_file)

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        answer = self.ask(question=arguments[SubAgentInputKey.QUESTION])
        return ToolOutcome(content=answer.to_statement())
