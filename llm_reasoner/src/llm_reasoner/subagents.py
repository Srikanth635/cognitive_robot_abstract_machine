"""
The sub-agents an orchestrator asks: one per subsystem, each an agent of its own that
reasons by a method of its own and is offered to the orchestrator's model as a tool.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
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


# %% how a sub-agent states values that are neither plain nor individuals
@dataclass(kw_only=True)
class StatementForm(ABC):
    """
    How a sub-agent's model states values of some types that are neither plain nor
    individuals, such as poses, and how such a statement is read back.
    """

    @property
    @abstractmethod
    def stated_types(self) -> tuple[type, ...]:
        """
        The types whose values are stated in this form.
        """

    @abstractmethod
    def state_value(self, *, value: Any) -> Any:
        """
        :param value: Any value.
        :return: The value as a model states it, or ``None`` when it is of none of
            :attr:`stated_types`.
        """

    @abstractmethod
    def statement_problem(self, *, value_type: type, statement: Any) -> str | None:
        """
        :param value_type: One of :attr:`stated_types`.
        :param statement: A value of that type as a model states it.
        :return: Why the statement cannot be read, as the model is told, or ``None``
            when it can.
        """

    @abstractmethod
    def read_statement(self, *, value_type: type, statement: Any) -> Any:
        """
        :param value_type: One of :attr:`stated_types`.
        :param statement: A value of that type as a model states it, which has no
            problem.
        :return: The value the statement states.
        """


@dataclass(kw_only=True)
class NoStatementForm(StatementForm):
    """
    The form of a sub-agent whose model states no value beyond plain ones and
    individuals.
    """

    @property
    def stated_types(self) -> tuple[type, ...]:
        return ()

    def state_value(self, *, value: Any) -> Any:
        return None

    def statement_problem(self, *, value_type: type, statement: Any) -> str | None:
        return None

    def read_statement(self, *, value_type: type, statement: Any) -> Any:
        return statement


# %% how a sub-agent checks the values of one nested description together
@dataclass(kw_only=True)
class DescriptionCheck(ABC):
    """
    What a sub-agent's subsystem knows of how the values of one nested description have
    to fit together, such as a grasp pose and the thing it grasps.
    """

    @abstractmethod
    def description_problem(
        self, *, described_type: type, field_values: Mapping[str, Any]
    ) -> str | None:
        """
        :param described_type: The type of the nested description.
        :param field_values: Values of some of its fields, by field name.
        :return: Why the values do not fit together, as the model is told, or ``None``
            when nothing the subsystem knows speaks against them.
        """


@dataclass(kw_only=True)
class NoDescriptionCheck(DescriptionCheck):
    """
    The check of a sub-agent that knows nothing against any values.
    """

    def description_problem(
        self, *, described_type: type, field_values: Mapping[str, Any]
    ) -> str | None:
        return None


# %% what a sub-agent tried
@dataclass(frozen=True, kw_only=True)
class TriedValues:
    """
    Values a sub-agent tried together for the fields of one description, with how it
    judged the trial.
    """

    described_type: type
    """
    The type whose fields the values were tried for.
    """

    values_by_attribute: dict[str, Any]
    """
    The values tried, in their own types where they name individuals, by field name.
    """

    trial_number: int
    """
    The number the sub-agent knows the trial by.
    """

    did_what_was_asked: bool
    """
    Whether the sub-agent judged the trial to have done what it was asked about.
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

    handles_request_fixes: list[str] | None = field(default=None, init=False)
    """
    The handles of the individuals the request being resolved gives or names in its
    conditions; ``None`` while the sub-agent is asked outside the resolving of a
    request.
    """

    trials_worth_of_request: int | None = field(default=None, init=False)
    """
    How many trials the request being resolved is worth to whoever made it; ``None``
    when no number was stated.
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

    @property
    def statement_form(self) -> StatementForm:
        """
        How the sub-agent's model states values that are neither plain nor
        individuals; none unless a sub-agent says otherwise.
        """
        return NoStatementForm()

    @property
    def description_check(self) -> DescriptionCheck:
        """
        How the sub-agent's subsystem checks the values of one nested description
        together; it finds nothing wrong unless a sub-agent says otherwise.
        """
        return NoDescriptionCheck()

    def carried_knowledge(self) -> list[Any]:
        """
        :return: What the sub-agent worked out in its conversation that a resolution
            carries along beside the values of its slots, such as a designator; none
            unless a sub-agent says otherwise.
        """
        return []

    def tried_values(self) -> list[TriedValues]:
        """
        :return: The values the sub-agent tried for the request being resolved, each
            with how it judged the trial; none unless a sub-agent says otherwise.
        """
        return []

    def candidates_added(self, *, candidates: list[Any]) -> list[Any]:
        """
        :param candidates: The individuals a slot chooses from, as they were when the
            query was read.
        :return: The individuals the sub-agent's subsystem came to hold since that
            belong with them, such as a grasp proposed for the thing they are grasps
            of; none unless a sub-agent says otherwise.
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
