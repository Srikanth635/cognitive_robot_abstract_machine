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

from llm_reasoner.agent import Agent, CitedResult
from llm_reasoner.tools import Tool, ToolCall, ToolDefinition, ToolOutcome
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

    GENERAL_KNOWLEDGE = "general_knowledge"
    """
    What an action of a kind needs, whatever the scene.
    """

    INNER_WORLD = "inner_world"
    """
    What would happen if the robot acted, found by trying it in hypothetical worlds.
    """


class SubAgentInputKey(StrEnum):
    """
    The keys of what a sub-agent takes when it is asked as a tool.
    """

    QUESTION = "question"
    """
    What the sub-agent is asked, in words.
    """


# %% the result a sub-agent's finding cites
@dataclass(frozen=True, kw_only=True)
class CitedLookup(CitedResult):
    """
    The result of a tool call of a sub-agent, as a finding citing it is checked
    against. Beyond what the call returned, it states the handles the call was asked
    about, so that a finding can say what a call found of an individual when it
    returned nothing to point at.
    """

    handles: HandleRegistry
    """
    Names the individuals the sub-agent answers about.
    """

    def states(self, *, value: Any) -> bool:
        """
        Beyond :meth:`CitedResult.states`, holds for the handle of an individual the
        call was asked about. Anything else the call was asked with is not stated.
        """
        return super().states(value=value) or (
            isinstance(value, str)
            and self.handles.naming_error(handle=value) is None
            and value in self.call.request.arguments.values()
        )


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

    def state_value(self, *, value: Any) -> Any:
        """
        :param value: A value that is neither plain nor an individual, such as a pose.
        :return: The value in the form the sub-agent's model states it, or ``None``
            when the sub-agent has no form for it; none unless a sub-agent says
            otherwise.
        """
        return None

    def carried_knowledge(self) -> list[Any]:
        """
        :return: What the sub-agent worked out in its conversation that a resolution
            carries along beside the values of its slots, such as a designator; none
            unless a sub-agent says otherwise.
        """
        return []

    @cached_property
    def definition(self) -> ToolDefinition:
        return ToolDefinition.from_file(path=self.definition_file)

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        answer = self.ask(question=arguments[SubAgentInputKey.QUESTION])
        return ToolOutcome(content=answer.to_statement())

    def _cited_result(self, *, call: ToolCall) -> CitedResult:
        """
        Unlike :meth:`Agent._cited_result`, lets a finding also rest on a handle the
        call was asked about.
        """
        return CitedLookup(call=call, handles=self.handles)
