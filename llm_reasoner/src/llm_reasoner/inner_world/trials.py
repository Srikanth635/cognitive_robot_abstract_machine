"""
Trials in hypothetical worlds: actions run one after another in a world that starts as
the robot believes the world is now, and what came of them as a model reads it.
"""

from __future__ import annotations

import dataclasses
import enum
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from uuid import UUID

from coraplex.robot_plans.actions.base import Action
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world_description.world_entity import WorldEntityWithID
from typing_extensions import Any

from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.inner_world.failure_details import FailureDetail
from llm_reasoner.inner_world.hypothetical_world_process import (
    HypotheticalWorldProcess,
)
from llm_reasoner.inner_world.isaac_mirror import IsaacMirror
from llm_reasoner.inner_world.liquid import LiquidFilling, LiquidFlow, LiquidSample
from llm_reasoner.inner_world.process_messages import ActionRunReport
from llm_reasoner.inner_world.run_observations import DetectedEvent


# %% a trial
@dataclass(frozen=True, kw_only=True)
class TriedAction:
    """
    An action asked for in a trial, with the values a model stated for it.
    """

    action: Action
    """
    The action of the believed world.
    """

    stated_fields: dict[str, Any]
    """
    The value of each field as the model stated it, by field name; a field left out
    kept its default.
    """


@dataclass(frozen=True, kw_only=True)
class Trial:
    """
    Actions run one after another in a hypothetical world, until one failed.
    """

    number: int
    """
    The number of the trial among those run, counted from 1.
    """

    filling: LiquidFilling | None
    """
    The container filled with a liquid before the first action ran, if any.
    """

    tried_actions: list[TriedAction]
    """
    The actions asked for, in the order they were to run.
    """

    reports: list[ActionRunReport]
    """
    How each action that ran went, in the order they ran.
    """

    @property
    def actions_not_run(self) -> list[TriedAction]:
        """
        The actions that never ran, because one before them failed.
        """
        return self.tried_actions[len(self.reports) :]


@dataclass(kw_only=True)
class TrialRunner(ABC):
    """
    Runs trials, each in a hypothetical world starting as the robot believes the world
    is when the trial starts, and keeps them.
    """

    trials: list[Trial] = field(default_factory=list, init=False)
    """
    The trials run, in the order they ran.
    """

    @abstractmethod
    def run_actions(
        self, *, actions: list[Action], filling: LiquidFilling | None
    ) -> list[ActionRunReport]:
        """
        :param actions: Actions of the believed world, in the order they are to run.
        :param filling: A container to fill with a liquid before the first action.
        :return: How each action that ran went: every action up to and including the
            first that failed.
        """

    def run_trial(
        self, *, tried_actions: list[TriedAction], filling: LiquidFilling | None
    ) -> Trial:
        """
        :param tried_actions: Actions of the believed world, in the order they are to
            run.
        :param filling: A container to fill with a liquid before the first action.
        :return: The trial, which is kept in :attr:`trials`.
        """
        trial = Trial(
            number=len(self.trials) + 1,
            filling=filling,
            tried_actions=tried_actions,
            reports=self.run_actions(
                actions=[tried.action for tried in tried_actions], filling=filling
            ),
        )
        self.trials.append(trial)
        return trial


@dataclass(kw_only=True)
class ProcessTrialRunner(TrialRunner):
    """
    Runs trials in the hypothetical worlds of one process, each world spawned from the
    mirror of the believed world.
    """

    process: HypotheticalWorldProcess
    """
    The process holding the hypothetical worlds.
    """

    mirror: IsaacMirror
    """
    The mirror of the believed world the hypothetical worlds start as.
    """

    robot: AbstractRobot
    """
    The robot of the believed world that performs the actions.
    """

    def run_actions(
        self, *, actions: list[Action], filling: LiquidFilling | None
    ) -> list[ActionRunReport]:
        self.process.spawn_hypothetical_world(mirror=self.mirror, filling=filling)
        reports = []
        for action in actions:
            report = self.process.run_action(robot=self.robot, action=action)
            reports.append(report)
            if not report.succeeded:
                break
        return reports


# %% a trial as a model reads it
class TrialResultKey(StrEnum):
    """
    The keys of what a model reads of a trial.
    """

    TRIAL = "trial"
    """
    The number of the trial.
    """

    ACTIONS = "actions"
    """
    The actions that ran, in the order they ran.
    """

    FIELDS = "fields"
    """
    The value of each field an action was tried with, as the model stated it.
    """

    ACTIONS_NOT_RUN = "actions_not_run"
    """
    The kinds of the actions that never ran, because one before them failed.
    """

    KIND = "kind"
    """
    The kind of an action, or of a failure, cause or event.
    """

    SUCCEEDED = "succeeded"
    """
    Whether an action succeeded.
    """

    DURATION = "duration"
    """
    The simulated seconds an action took.
    """

    FAILURE = "failure"
    """
    Why an action failed.
    """

    MESSAGE = "message"
    """
    What a failure says of itself.
    """

    UNFINISHED_ACTIONS = "unfinished_actions"
    """
    The parts of a failed action that never ended, with the state each was left in.
    """

    CAUSE = "cause"
    """
    What a failure says about why the action failed, beyond its message.
    """

    EVENT_COUNT = "event_count"
    """
    How many events were detected while an action ran.
    """

    EVENTS = "events"
    """
    The events detected while an action ran.
    """

    TIME = "time"
    """
    The second of an action's run something happened at.
    """

    BODY = "body"
    """
    The handle of the body an event happened to.
    """

    OTHER_BODIES = "other_bodies"
    """
    The handles of the other bodies an event involves.
    """

    LIQUID = "liquid"
    """
    Where the liquid was while an action ran.
    """

    SHARES_AT_START = "shares_at_start"
    """
    The share of the liquid each container held when an action started.
    """

    SHARES_AT_END = "shares_at_end"
    """
    The share of the liquid each container held when an action ended.
    """

    SPILLED_SHARE_AT_END = "spilled_share_at_end"
    """
    The share of the liquid no container held when an action ended.
    """

    SAMPLES = "samples"
    """
    Where the liquid was, at every sample of an action's run.
    """

    SHARES = "shares"
    """
    The share of the liquid each container held at a sample, by its handle.
    """

    SPILLED_SHARE = "spilled_share"
    """
    The share of the liquid no container held at a sample.
    """


@dataclass(kw_only=True)
class TrialReading:
    """
    What a model reads of trials: individuals named by their handles in the believed
    world, and the liquid as shares of all of it.
    """

    belief_state: BeliefState
    """
    The world as the robot believes it, whose handles name individuals.
    """

    @cached_property
    def individuals_by_id(self) -> dict[UUID, Any]:
        """
        The individuals of the believed world that have an id, by it.
        """
        return {
            individual.id: individual
            for individual in self.belief_state.source.individuals()
            if isinstance(individual, WorldEntityWithID)
        }

    def summary(self, *, trial: Trial) -> dict[str, Any]:
        """
        :param trial: A trial.
        :return: How each action went, and where the liquid was when it started and
            ended, without the events and samples between.
        """
        return {
            TrialResultKey.TRIAL: trial.number,
            TrialResultKey.ACTIONS: [
                self._action_summary(tried=tried, report=report)
                for tried, report in zip(trial.tried_actions, trial.reports)
            ],
            TrialResultKey.ACTIONS_NOT_RUN: [
                type(tried.action).__name__ for tried in trial.actions_not_run
            ],
        }

    def detail(self, *, trial: Trial) -> dict[str, Any]:
        """
        :param trial: A trial.
        :return: Every event detected and every sample of the liquid, for each action
            that ran.
        """
        return {
            TrialResultKey.TRIAL: trial.number,
            TrialResultKey.ACTIONS: [
                {
                    TrialResultKey.KIND: type(tried.action).__name__,
                    TrialResultKey.EVENTS: [
                        self._event(event=event) for event in report.detected_events
                    ],
                    TrialResultKey.SAMPLES: []
                    if report.liquid_flow is None
                    else [
                        self._sample(sample=sample, flow=report.liquid_flow)
                        for sample in report.liquid_flow.samples
                    ],
                }
                for tried, report in zip(trial.tried_actions, trial.reports)
            ],
        }

    def _action_summary(
        self, *, tried: TriedAction, report: ActionRunReport
    ) -> dict[str, Any]:
        """
        :return: How one action went, with the values it was tried with.
        """
        summary = {
            TrialResultKey.KIND: type(tried.action).__name__,
            TrialResultKey.FIELDS: tried.stated_fields,
            TrialResultKey.SUCCEEDED: report.succeeded,
            TrialResultKey.DURATION: report.duration,
            TrialResultKey.EVENT_COUNT: len(report.detected_events),
        }
        if report.failure is not None:
            summary[TrialResultKey.FAILURE] = self._failure(failure=report.failure)
        if report.liquid_flow is not None and report.liquid_flow.samples:
            flow = report.liquid_flow
            first, last = flow.samples[0], flow.samples[-1]
            summary[TrialResultKey.LIQUID] = {
                TrialResultKey.SHARES_AT_START: self._shares(sample=first, flow=flow),
                TrialResultKey.SHARES_AT_END: self._shares(sample=last, flow=flow),
                TrialResultKey.SPILLED_SHARE_AT_END: last.spilled_particles
                / flow.particle_count,
            }
        return summary

    def _failure(self, *, failure: FailureDetail) -> dict[str, Any]:
        """
        :return: Why an action failed.
        """
        return {
            TrialResultKey.KIND: failure.failure_type.__name__,
            TrialResultKey.MESSAGE: failure.failure_message,
            TrialResultKey.UNFINISHED_ACTIONS: self._readable(
                value=failure.unfinished_actions
            ),
            TrialResultKey.CAUSE: None
            if failure.cause is None
            else {
                TrialResultKey.KIND: type(failure.cause).__name__,
                **self._readable(value=dataclasses.asdict(failure.cause)),
            },
        }

    def _event(self, *, event: DetectedEvent) -> dict[str, Any]:
        """
        :return: An event, its bodies named by their handles.
        """
        return {
            TrialResultKey.KIND: event.event_type.__name__,
            TrialResultKey.TIME: event.time,
            TrialResultKey.BODY: self._readable(value=event.body_id),
            TrialResultKey.OTHER_BODIES: self._readable(value=event.other_body_ids),
        }

    def _sample(self, *, sample: LiquidSample, flow: LiquidFlow) -> dict[str, Any]:
        """
        :return: Where the liquid was at one sample.
        """
        return {
            TrialResultKey.TIME: sample.time,
            TrialResultKey.SHARES: self._shares(sample=sample, flow=flow),
            TrialResultKey.SPILLED_SHARE: sample.spilled_particles
            / flow.particle_count,
        }

    def _shares(self, *, sample: LiquidSample, flow: LiquidFlow) -> dict[str, float]:
        """
        :return: The share of the liquid each container held at a sample, by its
            handle.
        """
        return {
            self._readable(value=container_id): count / flow.particle_count
            for container_id, count in sample.particles_in_containers.items()
        }

    def _readable(self, *, value: Any) -> Any:
        """
        :param value: A value of a report.
        :return: The value as JSON data: an id as the handle of the individual it
            names, or as text when it names none; a member by its name; a class by its
            name; a dataclass as an object of its fields.
        """
        if isinstance(value, UUID):
            if value not in self.individuals_by_id:
                return str(value)
            return self.belief_state.handles.handle_of(
                individual=self.individuals_by_id[value]
            )
        if isinstance(value, enum.Enum):
            return value.name
        if isinstance(value, type):
            return value.__name__
        if dataclasses.is_dataclass(value):
            return self._readable(value=dataclasses.asdict(value))
        if isinstance(value, dict):
            return {
                self._readable(value=key): self._readable(value=item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self._readable(value=item) for item in value]
        return value
