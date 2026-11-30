"""
The tools a language model asks the inner world by: what the actions of a plan are, and
how plans go when tried in hypothetical worlds, round by round.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from functools import cached_property
from pathlib import Path

from coraplex.robot_plans.actions.base import Action
from krrood.patterns.path_enumeration import PathEnumeration
from krrood_compute_resources.memory import DeviceMemory, HostMemory
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Any

from llm_reasoner.inner_world.action_trials import TriedPlan
from llm_reasoner.inner_world.failure_evidence import FailureEvidence
from llm_reasoner.inner_world.mirror import PhysicsMirror
from llm_reasoner.inner_world.monitors import WatchedBodies
from llm_reasoner.neems.query_neems import TrialNeem
from llm_reasoner.inner_world.phase_reading import PhaseReading, ProfiledPhaseReader
from llm_reasoner.inner_world.plan_batches import PlanBatch
from llm_reasoner.inner_world.plan_reading import PlanReader, SlotFieldReader
from llm_reasoner.inner_world.tilt_watches import FlowOnsetWatch, UprightWatch
from llm_reasoner.rejection import Rejection
from llm_reasoner.resolver.reflection import Slot, SlotKind
from llm_reasoner.tools import Tool, ToolDefinition, ToolOutcome


# %% names
class InnerWorldToolFile(PathEnumeration):
    """
    The files defining the inner world's tools, each named for the tool it defines.
    """

    DESCRIBE_ACTIONS = (
        Path(__file__).parent / "tool_definitions" / "describe_actions.json"
    )
    """
    The actions a plan may use.
    """

    TRY_PLANS = Path(__file__).parent / "tool_definitions" / "try_plans.json"
    """
    How plans go when tried.
    """


class InnerWorldInputKey(StrEnum):
    """
    The keys of the inputs the inner world's tools take.
    """

    PLANS = "plans"
    """
    The plans tried in a round.
    """

    REASON = "reason"
    """
    Why a plan is tried with its values.
    """

    ACTIONS = "actions"
    """
    The actions of a plan.
    """

    FLOW_ONSET_TILTS = "flow_onset_tilts"
    """
    The tilts from which containers let their contents flow out.
    """

    HANDLE = "handle"
    """
    The handle of a container.
    """

    TILT = "tilt"
    """
    A tilt from upright, in radians.
    """


class InnerWorldResultKey(StrEnum):
    """
    The keys of what the inner world's tools answer beyond a statement's fields.
    """

    ACTIONS = "actions"
    """
    The actions a plan may use.
    """


# %% why a call is refused
@dataclass(frozen=True, kw_only=True)
class TrialRoundsUsedUp(Rejection):
    """
    Every round of trials a query may use was used.
    """

    max_rounds: int
    """
    How many rounds a query may use.
    """


@dataclass(frozen=True, kw_only=True)
class TooManyPlans(Rejection):
    """
    A round gives more plans than a round may try.
    """

    plan_count: int
    """
    How many plans the round gives.
    """

    max_plans_per_round: int
    """
    How many plans a round may try.
    """


@dataclass(frozen=True, kw_only=True)
class PlanCannotBeRead(Rejection):
    """
    A plan of the round cannot be read into actions.
    """

    plan_index: int
    """
    The position of the plan in the round, counted from zero.
    """

    refusal_kind: str
    """
    Why the plan cannot be read, named.
    """

    refusal: dict[str, Any]
    """
    What the refusal found.
    """


# %% how a round went
@dataclass(frozen=True, kw_only=True)
class PhaseStatement:
    """
    A phase an action went through, as a model is told.
    """

    phase: str
    """
    The name of the kind of phase.
    """

    start: float
    """
    The second of the action's run the phase began at.
    """

    end: float
    """
    The second of the action's run the phase ended at.
    """


@dataclass(frozen=True, kw_only=True)
class MissingEventStatement:
    """
    The event a phase that was not reached begins or ends at, as a model is told.
    """

    phase: str
    """
    The name of the kind of phase not reached.
    """

    event: str
    """
    The name of the kind of event that did not happen.
    """


@dataclass(frozen=True, kw_only=True)
class ActionPhasesStatement:
    """
    The phases an action of a plan went through, as a model is told.
    """

    action_index: int
    """
    The position of the action in its plan, counted from zero.
    """

    phases: list[PhaseStatement]
    """
    The phases reached, in their order.
    """

    missing_event: MissingEventStatement | None
    """
    The event the next phase missed; ``None`` when every phase was reached.
    """

    @classmethod
    def from_phase_reading(
        cls, *, action_index: int, reading: PhaseReading
    ) -> ActionPhasesStatement:
        """
        :return: The statement of a reading of the phases of the action at the index.
        """
        missing = reading.missing_event
        return cls(
            action_index=action_index,
            phases=[
                PhaseStatement(
                    phase=phase.kind.name, start=phase.span.start, end=phase.span.end
                )
                for phase in reading.phases
            ],
            missing_event=(
                None
                if missing is None
                else MissingEventStatement(
                    phase=missing.phase.name, event=missing.event.name
                )
            ),
        )


@dataclass(frozen=True, kw_only=True)
class TriedPlanStatement:
    """
    How a plan went when tried, as a model is told.
    """

    plan_index: int
    """
    The position of the plan in its round, counted from zero.
    """

    reason: str
    """
    Why the plan was tried with its values.
    """

    actions: list[Any]
    """
    The actions of the plan, as the model stated them.
    """

    succeeded: bool
    """
    Whether every action of the plan succeeded.
    """

    tried_action_count: int
    """
    How many actions of the plan were tried, up to the first that failed.
    """

    failed_action_index: int | None
    """
    The position of the action that failed, ``None`` when none did.
    """

    evidence: FailureEvidence | None
    """
    What tells why the plan failed, ``None`` when it succeeded.
    """

    phases: list[ActionPhasesStatement]
    """
    The phases of the actions tried whose kind of action has phases.
    """


@dataclass(frozen=True, kw_only=True)
class TrialRoundStatement:
    """
    How the plans of a round went, as a model is told.
    """

    trial_round: int
    """
    The round, counted from one.
    """

    rounds_left: int
    """
    How many rounds the query may still use.
    """

    plans: list[TriedPlanStatement]
    """
    How each plan went, in the order of the round.
    """


# %% a round as read
@dataclass(frozen=True, kw_only=True)
class ReadPlan:
    """
    A plan of a round, read into actions.
    """

    reason: str
    """
    Why the plan is tried with its values.
    """

    stated_actions: list[Any]
    """
    The actions as the model stated them.
    """

    actions: list[Action]
    """
    The actions read, of the believed world.
    """

    named_bodies: list[list[Body]]
    """
    The bodies other than the robot's each action names, in the plan's order.
    """


@dataclass(frozen=True, kw_only=True)
class ReadRound:
    """
    A round of trials, read: its plans and the containers watched for the flow of their
    contents.
    """

    plans: list[ReadPlan]
    """
    The plans of the round, in its order.
    """

    flow_onset_watches: list[FlowOnsetWatch]
    """
    The containers watched for when their contents flow out.
    """

    def watched_bodies(self) -> WatchedBodies:
        """
        :return: Every body the plans name and every container watched for its flow,
            each watched for leaning out of upright.
        """
        bodies = []
        named = [
            body
            for plan in self.plans
            for action_bodies in plan.named_bodies
            for body in action_bodies
        ]
        for body in [*named, *(watch.body for watch in self.flow_onset_watches)]:
            if not any(body is watched for watched in bodies):
                bodies.append(body)
        return WatchedBodies(
            bodies=bodies,
            tilt_watches=[
                *(UprightWatch(body=body) for body in bodies),
                *self.flow_onset_watches,
            ],
        )


# %% the tools
@dataclass(kw_only=True)
class DescribeActions(Tool):
    """
    Tells a model the actions a plan may use and how a plan gives their fields values.
    """

    plan_reader: PlanReader
    """
    Reads the plans, and with them knows the actions a plan may use.
    """

    @cached_property
    def definition(self) -> ToolDefinition:
        return ToolDefinition.from_file(path=InnerWorldToolFile.DESCRIBE_ACTIONS)

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        return ToolOutcome(
            content={
                InnerWorldResultKey.ACTIONS: [
                    asdict(description)
                    for description in self.plan_reader.describe_actions()
                ]
            }
        )


@dataclass(kw_only=True)
class TryPlans(Tool):
    """
    Tries the plans a model states, a round per call, each in a hypothetical world of
    its own, and keeps the NEEM of every plan tried.
    """

    plan_reader: PlanReader
    """
    Reads the plans into actions of the believed world.
    """

    mirror: PhysicsMirror
    """
    The mirror of the believed world the hypothetical worlds are taken from.
    """

    robot: AbstractRobot
    """
    The robot performing the plans, of the believed world.
    """

    phase_reader: ProfiledPhaseReader
    """
    Reads the phases of the actions whose kind of action has phases.
    """

    max_rounds: int = 3
    """
    How many rounds a query may use.
    """

    max_plans_per_round: int = 4
    """
    How many plans a round may try, each by a worker of its own.
    """

    memory: DeviceMemory = field(default_factory=HostMemory)
    """
    The memory the workers trying the plans share.
    """

    trials: list[TrialNeem] = field(default_factory=list, init=False)
    """
    The NEEMs of the plans tried so far, in the order they were tried.
    """

    @property
    def rounds_tried(self) -> int:
        """
        How many rounds were tried so far.
        """
        if not self.trials:
            return 0
        return self.trials[-1].trial_round

    def take_trials(self) -> list[TrialNeem]:
        """
        Starts a new query, with every round of it left to try.

        :return: The NEEMs of the plans tried for the query before.
        """
        taken = self.trials
        self.trials = []
        return taken

    @cached_property
    def definition(self) -> ToolDefinition:
        return ToolDefinition.from_file(path=InnerWorldToolFile.TRY_PLANS)

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        refusal = self._budget_refusal(
            plan_count=len(arguments[InnerWorldInputKey.PLANS])
        )
        if refusal is not None:
            return ToolOutcome.from_rejection(rejection=refusal)
        read = self._read_round(arguments=arguments)
        if isinstance(read, Rejection):
            return ToolOutcome.from_rejection(rejection=read)
        tried_plans = PlanBatch(
            mirror=self.mirror,
            robot=self.robot,
            watched=read.watched_bodies(),
            max_workers=self.max_plans_per_round,
            memory=self.memory,
        ).try_plans(plans=[plan.actions for plan in read.plans])
        return ToolOutcome(
            content=asdict(self._record_round(read=read, tried_plans=tried_plans))
        )

    def _budget_refusal(self, *, plan_count: int) -> Rejection | None:
        """
        :return: Why a round of that many plans may not be tried, ``None`` when it may.
        """
        if self.rounds_tried >= self.max_rounds:
            return TrialRoundsUsedUp(max_rounds=self.max_rounds)
        if plan_count > self.max_plans_per_round:
            return TooManyPlans(
                plan_count=plan_count, max_plans_per_round=self.max_plans_per_round
            )
        return None

    def _read_round(self, *, arguments: Mapping[str, Any]) -> ReadRound | Rejection:
        """
        :return: The plans of the call and its containers watched for their flow, or
            why the first that cannot be read is refused.
        """
        plans = self._read_plans(stated_plans=arguments[InnerWorldInputKey.PLANS])
        if isinstance(plans, Rejection):
            return plans
        watches = self._read_flow_onset_watches(
            stated_tilts=arguments.get(InnerWorldInputKey.FLOW_ONSET_TILTS, [])
        )
        if isinstance(watches, Rejection):
            return watches
        return ReadRound(plans=plans, flow_onset_watches=watches)

    def _read_plans(self, *, stated_plans: list[Any]) -> list[ReadPlan] | Rejection:
        """
        :return: The plans as read, or why the first that cannot be read is refused.
        """
        plans = []
        for plan_index, stated in enumerate(stated_plans):
            stated_actions = stated[InnerWorldInputKey.ACTIONS]
            actions = self.plan_reader.read_actions(stated_actions=stated_actions)
            if isinstance(actions, Rejection):
                return PlanCannotBeRead(
                    plan_index=plan_index,
                    refusal_kind=type(actions).__name__,
                    refusal=actions.details(),
                )
            plans.append(
                ReadPlan(
                    reason=stated[InnerWorldInputKey.REASON],
                    stated_actions=stated_actions,
                    actions=actions,
                    named_bodies=[
                        self._bodies(individuals=individuals)
                        for individuals in self.plan_reader.named_individuals(
                            stated_actions=stated_actions
                        )
                    ],
                )
            )
        return plans

    def _read_flow_onset_watches(
        self, *, stated_tilts: list[Any]
    ) -> list[FlowOnsetWatch] | Rejection:
        """
        :return: The containers watched for the flow of their contents, each from the
            tilt stated, or why the first that cannot be read is refused.
        """
        watches = []
        for index, stated in enumerate(stated_tilts):
            container_reader = self._container_reader(
                field_path=f"{InnerWorldInputKey.FLOW_ONSET_TILTS}[{index}]."
                f"{InnerWorldInputKey.HANDLE}"
            )
            handle = stated[InnerWorldInputKey.HANDLE]
            rejection = container_reader.rejection(stated=handle)
            if rejection is not None:
                return rejection
            (body,) = self._bodies(individuals=[container_reader.read(stated=handle)])
            watches.append(
                FlowOnsetWatch(
                    body=body, flow_onset_tilt=stated[InnerWorldInputKey.TILT]
                )
            )
        return watches

    def _container_reader(self, *, field_path: str) -> SlotFieldReader:
        """
        :return: The reader of the handle of a container watched for its flow: a body
            or a thing with a root body, not of the robot.
        """
        belief_state = self.plan_reader.belief_state
        candidates = [
            individual
            for individual in [
                *belief_state.source.individuals_of(kind=Body),
                *belief_state.source.individuals_of(kind=HasRootBody),
            ]
            if self._bodies(individuals=[individual])
        ]
        return SlotFieldReader(
            field_path=field_path,
            slot=Slot(
                path=field_path,
                declared_type=HasRootBody,
                kind=SlotKind.REFERENT,
                owner=FlowOnsetWatch,
                attribute_name=InnerWorldInputKey.HANDLE,
                candidates=candidates,
            ),
            belief_state=belief_state,
        )

    def _bodies(self, *, individuals: list[Any]) -> list[Body]:
        """
        :return: The bodies the individuals stand for, a thing with a root body by that
            body, leaving out the robot's own bodies and individuals that are no
            bodies; what the robot holds is not its own.
        """
        own_bodies = self._robot_own_bodies()
        bodies = [
            individual.root if isinstance(individual, HasRootBody) else individual
            for individual in individuals
            if isinstance(individual, (Body, HasRootBody))
        ]
        return [
            body
            for body in bodies
            if not any(body is own_body for own_body in own_bodies)
        ]

    def _robot_own_bodies(self) -> list[Body]:
        """
        :return: The bodies of the robot but those of the things it holds.
        """
        held_bodies = [
            body
            for held in self.plan_reader.belief_state.relations.things_held_by_robot(
                robot=self.robot
            )
            for body in held.bodies
        ]
        return [
            body
            for body in self.robot.bodies
            if not any(body is held_body for held_body in held_bodies)
        ]

    def _record_round(
        self, *, read: ReadRound, tried_plans: list[TriedPlan]
    ) -> TrialRoundStatement:
        """
        Keeps the NEEM of every plan of the round.

        :return: How the plans of the round went.
        """
        trial_round = self.rounds_tried + 1
        self.trials.extend(
            TrialNeem(
                trial_round=trial_round,
                actions=plan.actions,
                reason=plan.reason,
                tried_plan=tried_plan,
            )
            for plan, tried_plan in zip(read.plans, tried_plans, strict=True)
        )
        return TrialRoundStatement(
            trial_round=trial_round,
            rounds_left=self.max_rounds - trial_round,
            plans=[
                self._tried_plan_statement(
                    plan_index=plan_index, plan=plan, tried_plan=tried_plan
                )
                for plan_index, (plan, tried_plan) in enumerate(
                    zip(read.plans, tried_plans, strict=True)
                )
            ],
        )

    def _tried_plan_statement(
        self, *, plan_index: int, plan: ReadPlan, tried_plan: TriedPlan
    ) -> TriedPlanStatement:
        """
        :return: How the plan at the index went, with the phases of its actions tried.
        """
        evidence = tried_plan.evidence
        tried_count = len(tried_plan.tried_actions)
        phases = []
        for action_index, tried_action in enumerate(tried_plan.tried_actions):
            reading = self.phase_reader.read_action_phases(
                action=plan.actions[action_index],
                run=tried_action.run,
                bodies=plan.named_bodies[action_index],
            )
            if reading is not None:
                phases.append(
                    ActionPhasesStatement.from_phase_reading(
                        action_index=action_index, reading=reading
                    )
                )
        return TriedPlanStatement(
            plan_index=plan_index,
            reason=plan.reason,
            actions=plan.stated_actions,
            succeeded=evidence is None,
            tried_action_count=tried_count,
            failed_action_index=None if evidence is None else tried_count - 1,
            evidence=evidence,
            phases=phases,
        )
