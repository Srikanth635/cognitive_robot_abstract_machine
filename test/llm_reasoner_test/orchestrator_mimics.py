"""
Orchestrators and sub-agents the tests resolve queries with, each named for how it
answers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from typing_extensions import Any

from llm_reasoner.orchestrator import Orchestrator, QueryResolution
from llm_reasoner.resolver.context import Task
from llm_reasoner.resolver.reflection import Slot
from llm_reasoner.subagents import (
    DescriptionCheck,
    StatementForm,
    SubAgent,
    SubAgentName,
    TriedValues,
)
from llm_reasoner.tools import Tool, ToolDefinition, ToolOutcome
from llm_reasoner.world.naming import HandleRegistry

from .resolver_mimics import HoldOnABody, Place
from .scripted_client import ScriptedToolClient
from .tool_mimics import (
    PlaceKey,
    ToolDefinitionFile,
    ToolLocatingAPlace,
    ToolWeighingACup,
)


# %% an orchestrator whose findings are fixed
@dataclass(kw_only=True)
class OrchestratorAnsweringAsScripted(Orchestrator):
    """
    An orchestrator that asks no model: it resolves every query with the assignments it
    was given, and keeps what it was asked.
    """

    assignments: list[dict[str, Any]]
    """
    The values of the open slots by access path, one mapping per resolved designator.
    """

    subagents: list[SubAgent] = field(default_factory=list)
    """
    The sub-agents, none of which is asked.
    """

    client: ScriptedToolClient = field(default_factory=ScriptedToolClient)
    """
    A model that is never asked.
    """

    slots_asked_about: list[list[Slot]] = field(default_factory=list, init=False)
    """
    The slots of each query it was asked to resolve, in order.
    """

    requests_asked: list[str] = field(default_factory=list, init=False)
    """
    Each query it was asked to resolve, in words, in order.
    """

    tasks_asked: list[Task | None] = field(default_factory=list, init=False)
    """
    The task each query was asked with, in order; ``None`` where none was given.
    """

    individuals_named_asked: list[list[Any]] = field(default_factory=list, init=False)
    """
    The individuals the conditions of each query name, in order.
    """

    def resolve(
        self,
        *,
        request: str,
        slots: list[Slot],
        task: Task | None = None,
        individuals_named_in_conditions: Sequence[Any] = (),
    ) -> QueryResolution:
        """
        Unlike :meth:`Orchestrator.resolve`, answers with the given assignments.
        """
        self.individuals_named_asked.append(list(individuals_named_in_conditions))
        self.requests_asked.append(request)
        self.tasks_asked.append(task)
        self.slots_asked_about.append(slots)
        return QueryResolution(
            request=request,
            assignments=self.assignments,
            explanation="",
            carried_knowledge=[],
        )


@dataclass(kw_only=True)
class OrchestratorAnsweringFromTheSlots(Orchestrator):
    """
    An orchestrator that asks no model: it resolves each query in turn with what the
    answer scripted for it makes of the query's slots, and keeps what it was asked.
    """

    answers: list[Callable[[list[Slot]], list[dict[str, Any]]]]
    """
    For each query in the order asked, what gives the values of its open slots by
    access path, one mapping per resolved designator, from every slot of the query.
    """

    subagents: list[SubAgent] = field(default_factory=list)
    """
    The sub-agents, none of which is asked.
    """

    client: ScriptedToolClient = field(default_factory=ScriptedToolClient)
    """
    A model that is never asked.
    """

    slots_asked_about: list[list[Slot]] = field(default_factory=list, init=False)
    """
    The slots of each query it was asked to resolve, in order.
    """

    tasks_asked: list[Task | None] = field(default_factory=list, init=False)
    """
    The task each query was asked with, in order; ``None`` where none was given.
    """

    def resolve(
        self,
        *,
        request: str,
        slots: list[Slot],
        task: Task | None = None,
        individuals_named_in_conditions: Sequence[Any] = (),
    ) -> QueryResolution:
        """
        Unlike :meth:`Orchestrator.resolve`, answers with what the answer scripted for
        this query makes of its slots; an answer of no values leaves every open slot
        open.
        """
        answer = self.answers[len(self.slots_asked_about)]
        self.slots_asked_about.append(slots)
        self.tasks_asked.append(task)
        assignments = answer(slots)
        return QueryResolution(
            request=request,
            assignments=assignments,
            explanation="",
            carried_knowledge=[],
            slots_left_open=(
                [] if assignments else [slot.path for slot in slots if slot.is_open]
            ),
        )


# %% a sub-agent over the bodies it was given
class ListBodiesKey(StrEnum):
    """
    The keys of the answer of the tool listing bodies.
    """

    INDIVIDUALS = "individuals"
    HANDLE = "handle"


@dataclass(kw_only=True)
class ToolListingGivenBodies(Tool):
    """
    A tool taking nothing and answering the bodies it was given, each by its handle.
    """

    bodies: list[Any]
    """
    The bodies listed.
    """

    registry: HandleRegistry
    """
    Names the bodies listed.
    """

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition.from_file(path=ToolDefinitionFile.LIST_BODIES.path)

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        return ToolOutcome(
            content={
                ListBodiesKey.INDIVIDUALS: [
                    {ListBodiesKey.HANDLE: self.registry.handle_of(individual=body)}
                    for body in self.bodies
                ]
            }
        )


@dataclass(kw_only=True)
class SubAgentOverGivenBodies(SubAgent):
    """
    A sub-agent whose world is the bodies it was given, with a tool listing them by
    handle and a tool weighing a cup.
    """

    bodies: list[Any]
    """
    The bodies of the sub-agent's world.
    """

    registry: HandleRegistry = field(default_factory=HandleRegistry)
    """
    Names the bodies.
    """

    client: ScriptedToolClient = field(default_factory=ScriptedToolClient)
    """
    The scripted model of the sub-agent.
    """

    role: str = "You know which bodies there are and what a cup weighs."
    """
    What the sub-agent's model is told it is.
    """

    tools: list[Tool] = field(init=False)
    """
    The listing tool over the given bodies, and the weighing tool.
    """

    def __post_init__(self) -> None:
        """
        Builds the sub-agent's tools over its bodies, then starts its conversation.
        """
        self.tools = [
            ToolListingGivenBodies(bodies=self.bodies, registry=self.registry),
            ToolWeighingACup(),
        ]
        super().__post_init__()

    @classproperty
    def name(cls) -> SubAgentName:
        return SubAgentName.BELIEF_STATE

    @classproperty
    def definition_file(cls) -> Path:
        return ToolDefinitionFile.ASK_ABOUT_BODIES.path

    @property
    def handles(self) -> HandleRegistry:
        return self.registry

    def answers_about(self, *, individual: Any) -> bool:
        return any(individual is body for body in self.bodies)


@dataclass(kw_only=True)
class SubAgentCarryingKnowledge(SubAgentOverGivenBodies):
    """
    A sub-agent over given bodies that worked out something a resolution carries along.
    """

    worked_out: list[Any] = field(default_factory=list)
    """
    What the sub-agent worked out in its conversation.
    """

    def carried_knowledge(self) -> list[Any]:
        return list(self.worked_out)


@dataclass(kw_only=True)
class SubAgentAddingCandidates(SubAgentOverGivenBodies):
    """
    A sub-agent over given bodies some of which came to belong with a slot's candidates
    only after the query was read.
    """

    added_bodies: list[Any] = field(default_factory=list)
    """
    The bodies that belong with any candidates since the query was read.
    """

    def candidates_added(self, *, candidates: list[Any]) -> list[Any]:
        return list(self.added_bodies)


@dataclass(kw_only=True)
class SubAgentHavingTriedValues(SubAgentOverGivenBodies):
    """
    A sub-agent over given bodies that tried values for a request and judged each
    trial.
    """

    values_it_tried: list[TriedValues] = field(default_factory=list)
    """
    The values tried, each with how the trial was judged.
    """

    def tried_values(self) -> list[TriedValues]:
        return list(self.values_it_tried)


class PlaceProblem(StrEnum):
    """
    Why a place a model states cannot be read.
    """

    NOT_A_PLACE = "Expected an object of the numbers x and y."
    """
    Something other than a place is given where a place is taken.
    """


@dataclass(kw_only=True)
class PlaceStatementForm(StatementForm):
    """
    States a place by its coordinates, as the tool locating a place answers it.
    """

    @property
    def stated_types(self) -> tuple[type, ...]:
        return (Place,)

    def state_value(self, *, value: Any) -> Any:
        if not isinstance(value, Place):
            return None
        return {PlaceKey.X: value.x, PlaceKey.Y: value.y}

    def statement_problem(self, *, value_type: type, statement: Any) -> str | None:
        if not isinstance(statement, Mapping) or set(statement) != set(PlaceKey):
            return PlaceProblem.NOT_A_PLACE
        return None

    def read_statement(self, *, value_type: type, statement: Any) -> Any:
        return Place(x=statement[PlaceKey.X], y=statement[PlaceKey.Y])


@dataclass(kw_only=True)
class SubAgentStatingPlaces(SubAgentOverGivenBodies):
    """
    A sub-agent over given bodies that also locates a place, and whose model states a
    place by its coordinates.
    """

    def __post_init__(self) -> None:
        """
        Adds the tool locating a place to those over the given bodies.
        """
        super().__post_init__()
        self.tools.append(ToolLocatingAPlace())

    @property
    def statement_form(self) -> StatementForm:
        return PlaceStatementForm()


# %% a sub-agent checking the values of a nested description together
class HoldProblem(StrEnum):
    """
    Why a hold on a body cannot be taken.
    """

    TOO_FIRM = "The body cannot be held that firmly."
    """
    The force exceeds what the body bears.
    """


@dataclass(kw_only=True)
class HoldForceCheck(DescriptionCheck):
    """
    Refuses a hold on the fragile body firmer than it bears.
    """

    fragile_body_name: str
    """
    The name of the body that bears only a limited force.
    """

    force_limit: float
    """
    The largest force the fragile body bears, in newtons.
    """

    def description_problem(
        self, *, described_type: type, field_values: Mapping[str, Any]
    ) -> str | None:
        if not issubclass(described_type, HoldOnABody):
            return None
        if field_values[HoldField.BODY].name != self.fragile_body_name:
            return None
        if field_values[HoldField.FORCE] <= self.force_limit:
            return None
        return HoldProblem.TOO_FIRM


class HoldField(StrEnum):
    """
    The fields of a hold on a body.
    """

    BODY = "body"
    FORCE = "force"


@dataclass(kw_only=True)
class SubAgentCheckingHolds(SubAgentOverGivenBodies):
    """
    A sub-agent over given bodies that knows how firmly a body may be held.
    """

    check: HoldForceCheck
    """
    The check of a hold on a body.
    """

    @property
    def description_check(self) -> DescriptionCheck:
        return self.check
