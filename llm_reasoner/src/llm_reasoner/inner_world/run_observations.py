"""
Watching the world an action is run in: where everything was and what happened, each at
the second of the run it was seen at.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from uuid import UUID

import numpy as np
from coraplex.robot_plans.actions.base import Action
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from cramph.executor import Executor, StatechartExecutor, TickingExecutorExtension
from segmind.datastructures.events import EventWithTrackedObjects, InsertionEvent
from segmind.event_segmentation import Segmind
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import TYPE_CHECKING, Self

from llm_reasoner.belief_state.grasp_outcomes import GraspOutcome
from llm_reasoner.inner_world.liquid import LiquidFlow, LiquidSample

from llm_reasoner.inner_world.trajectories import Trajectory

if TYPE_CHECKING:
    from llm_reasoner.inner_world.isaac_liquid import IsaacLiquid


# %% observing a run
@dataclass(kw_only=True)
class RunObservation(TickingExecutorExtension, ABC):
    """
    Observes the world an action is run in once the action is compiled, before every
    tick but the first, and when it is told the run ended.
    """

    def after_compile(self, *, executor: Executor) -> None:
        """
        Differs from :meth:`~cramph.executor.ExecutorExtension.after_compile` in
        observing the start of the run.
        """
        self.observe_start()

    def after_recompile(self, *, executor: StatechartExecutor) -> None:
        """
        Differs from :meth:`~cramph.executor.TickingExecutorExtension.after_recompile`
        in observing nothing, since the run goes on.
        """
        return None

    def before_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Differs from :meth:`~cramph.executor.TickingExecutorExtension.before_tick` in
        observing the world as the ticks so far left it, from the second tick on.
        """
        if executor.tick_count > 0:
            self.observe(time=executor.time)

    @abstractmethod
    def observe_start(self) -> None:
        """
        Observe the world as the run starts, at its second 0.
        """

    @abstractmethod
    def observe(self, *, time: float) -> None:
        """
        Observe the world as the ticks so far left it.

        :param time: The second of the run, counted from its start.
        """

    @abstractmethod
    def observe_end(self, *, time: float) -> None:
        """
        Observe where the run left the world.

        :param time: The second of the run it ended at.
        """


@dataclass(kw_only=True)
class PeriodicRunObservation(RunObservation, ABC):
    """
    Observes the world at the start of a run, then whenever a period of the run has
    passed since it last observed, and at the end.
    """

    _next_observation: float = field(default=0.0, init=False)
    """
    The second of the run the world is next observed at.
    """

    @property
    @abstractmethod
    def observation_period(self) -> float:
        """
        The seconds of the run from one observation to the next.
        """

    @abstractmethod
    def observe_now(self, *, time: float) -> None:
        """
        Observe the world as it is.

        :param time: The second of the run it is.
        """

    def observe_start(self) -> None:
        self.observe_now(time=0.0)
        self._next_observation = self.observation_period

    def observe(self, *, time: float) -> None:
        """
        Only once the period has passed since the last observation.
        """
        if time < self._next_observation:
            return
        self.observe_now(time=time)
        self._next_observation = time + self.observation_period

    def observe_end(self, *, time: float) -> None:
        self.observe_now(time=time)


# %% where everything was
@dataclass(kw_only=True)
class TrajectoryRecording(RunObservation):
    """
    Records where every degree of freedom of the world is at every observation.
    """

    world: World
    """
    The world the action is run in.
    """

    _times: list[float] = field(default_factory=list, init=False)
    """
    The seconds of the run recorded so far.
    """

    _positions: list[np.ndarray] = field(default_factory=list, init=False)
    """
    The positions of the degrees of freedom at each second in :attr:`_times`.
    """

    def observe_start(self) -> None:
        self.observe(time=0.0)

    def observe(self, *, time: float) -> None:
        self._times.append(time)
        self._positions.append(self.world.state.positions.copy())

    def observe_end(self, *, time: float) -> None:
        """
        Unless the run ended before its first tick, recorded already.
        """
        if time > self._times[-1]:
            self.observe(time=time)

    def recorded_trajectory(self) -> Trajectory:
        """
        :return: The trajectory recorded so far.
        """
        return Trajectory(
            times=np.array(self._times),
            degree_of_freedom_ids=list(self.world.state.ids),
            positions=np.array(self._positions),
        )


# %% what a pick-up did to the thing
@dataclass(kw_only=True)
class GraspOutcomeRecording(RunObservation):
    """
    Records what a pick-up does to the thing it grasps: where the thing is as the run
    starts and ends, and how the gripper holds it at the end.

    .. note:: The gripper is read from the world the action runs in, which holds the
        positions its joints were commanded to for joints driven by a servo.
    """

    pick_up: PickUpAction
    """
    The pick-up, of the world the action is run in; its gripper has two fingers.
    """

    _world_T_thing_at_start: np.ndarray = field(init=False)
    """
    Where the thing was as the run started.
    """

    _world_T_thing_at_end: np.ndarray = field(init=False)
    """
    Where the thing was as the run ended.
    """

    _held_grasp_at_end: np.ndarray = field(init=False)
    """
    The grasp frame of the gripper as the run ended, in the thing's frame.
    """

    @classmethod
    def pick_up_within(cls, *, action: Action) -> PickUpAction | None:
        """
        :param action: An action.
        :return: The pick-up the action is or was given as a parameter, itself or one
            of its parameters in turn; ``None`` if it holds none.
        """
        if isinstance(action, PickUpAction):
            return action
        for parameter in action.designator_parameter.values():
            if not isinstance(parameter, Action):
                continue
            held = cls.pick_up_within(action=parameter)
            if held is not None:
                return held
        return None

    def observe_start(self) -> None:
        self._world_T_thing_at_start = self._world_T_thing()

    def observe(self, *, time: float) -> None:
        return None

    def observe_end(self, *, time: float) -> None:
        gripper = self.pick_up.arm.end_effector
        self._world_T_thing_at_end = self._world_T_thing()
        self._held_grasp_at_end = gripper.body_T_grasp(
            body=self.pick_up.grasp_candidate.graspable.root,
            tool_P_grasp=gripper.tool_P_grasp_when_closed,
        ).to_np()

    def _world_T_thing(self) -> np.ndarray:
        """
        :return: Where the thing the pick-up grasps is now, in the world.
        """
        return self.pick_up.grasp_candidate.graspable.root.global_transform.to_np()

    def recorded_outcome(self, *, motion_completed: bool) -> GraspOutcome:
        """
        :param motion_completed: Whether the robot went through every step of the run.
        :return: What the pick-up did to the thing, once the run ended.
        """
        return GraspOutcome.from_grasp_held(
            motion_completed=motion_completed,
            aimed_grasp=self.pick_up.grasp_candidate.grasp_pose.to_np(),
            held_grasp=self._held_grasp_at_end,
            world_T_thing_before=self._world_T_thing_at_start,
            world_T_thing_after=self._world_T_thing_at_end,
        )


# %% what happened
# %% where the objects lying free went
@dataclass(frozen=True, kw_only=True)
class FreeObjectMove:
    """
    Where an object lying free was in the world as a run started and as it ended.
    """

    body_id: UUID
    """
    The id of the object's body, the same in the believed world.
    """

    world_T_body_at_start: np.ndarray
    """
    Where the body was as the run started.
    """

    world_T_body_at_end: np.ndarray
    """
    Where the body was as the run ended.
    """

    @property
    def distance_moved(self) -> float:
        """
        How far the body's origin lies from where it was, in metres.
        """
        return float(
            np.linalg.norm(
                self.world_T_body_at_end[:3, 3] - self.world_T_body_at_start[:3, 3]
            )
        )


@dataclass(kw_only=True)
class FreeObjectPlacementRecording(RunObservation):
    """
    Records where every object lying free is as the run starts and as it ends.
    """

    bodies: list[Body]
    """
    The bodies of the objects lying free, of the world the action is run in.
    """

    _at_start: dict[UUID, np.ndarray] = field(default_factory=dict, init=False)
    """
    Where each body was as the run started, by its id.
    """

    _moves: list[FreeObjectMove] = field(default_factory=list, init=False)
    """
    Where each body was as the run started and ended, once it ended.
    """

    def observe_start(self) -> None:
        self._at_start = {
            body.id: body.global_transform.to_np() for body in self.bodies
        }

    def observe(self, *, time: float) -> None:
        return None

    def observe_end(self, *, time: float) -> None:
        """
        Unless the run ended before it started, records where each body ended.
        """
        self._moves = [
            FreeObjectMove(
                body_id=body.id,
                world_T_body_at_start=self._at_start[body.id],
                world_T_body_at_end=body.global_transform.to_np(),
            )
            for body in self.bodies
            if body.id in self._at_start
        ]

    def recorded_moves(self) -> list[FreeObjectMove]:
        """
        :return: Where each object lying free was as the run started and ended.
        """
        return list(self._moves)


@dataclass(frozen=True, kw_only=True)
class DetectedEvent:
    """
    Something that happened to a body during a run.
    """

    event_type: type[EventWithTrackedObjects]
    """
    What happened, as the kind of event segmind states it with.
    """

    time: float
    """
    The second of the run it was detected at.
    """

    body_id: UUID
    """
    The id of the body it happened to.
    """

    other_body_ids: list[UUID]
    """
    The ids of the bodies it happened with, such as what the body touched, rests on or
    was inserted into; empty when it happened to the body alone.
    """

    @classmethod
    def from_segmind_event(cls, *, event: EventWithTrackedObjects, time: float) -> Self:
        """
        :param event: An event segmind stated.
        :param time: The second of the run it was stated at.
        """
        others: list[Body] = (
            event.inserted_into_objects
            if isinstance(event, InsertionEvent)
            else [event.with_object]
            if event.with_object is not None
            else []
        )
        return cls(
            event_type=type(event),
            time=time,
            body_id=event.tracked_object.id,
            other_body_ids=[body.id for body in others],
        )


@dataclass(kw_only=True)
class EventRecording(PeriodicRunObservation):
    """
    Has segmind's detectors watch bodies of the world, ticked every
    :attr:`Segmind.tick_period` seconds of the run, and keeps what they detect.
    """

    segmentation: Segmind
    """
    The detectors, watching the bodies of the world the action is run in.
    """

    _detected_events: list[DetectedEvent] = field(default_factory=list, init=False)
    """
    What was detected so far, in the order it was detected.
    """

    _events_kept: int = field(default=0, init=False)
    """
    How many of the events segmind stated are in :attr:`_detected_events`.
    """

    @property
    def observation_period(self) -> float:
        return self.segmentation.tick_period

    def observe_now(self, *, time: float) -> None:
        self.segmentation.tick()
        self._keep_new_events(time=time)

    def observe_start(self) -> None:
        """
        Tick the detectors on the world as it is as often as they need to see it at
        rest, so that what holds at the start and any motion from it on are detected.
        """
        self._see_the_world_at_rest()
        super().observe_start()

    def observe_end(self, *, time: float) -> None:
        """
        Tick the detectors as often as they need to see the world at rest, so that what
        the run ended in is detected.
        """
        self._see_the_world_at_rest()
        super().observe_end(time=time)

    def _see_the_world_at_rest(self) -> None:
        """
        Tick the detectors once less than they need to see the world at rest.
        """
        for _ in range(self.segmentation.ticks_to_see_the_world_at_rest - 1):
            self.segmentation.tick()

    def _keep_new_events(self, *, time: float) -> None:
        """
        :param time: The second of the run the events stated since the last call were
            detected at.
        """
        events = self.segmentation.event_logger.get_events()
        self._detected_events.extend(
            DetectedEvent.from_segmind_event(event=event, time=time)
            for event in events[self._events_kept :]
            if isinstance(event, EventWithTrackedObjects)
        )
        self._events_kept = len(events)

    def detected_events(self) -> list[DetectedEvent]:
        """
        :return: What was detected so far, in the order it was detected.
        """
        return list(self._detected_events)


# %% where the liquid was
@dataclass(kw_only=True)
class LiquidRecording(PeriodicRunObservation):
    """
    Counts where the particles of the world's liquid are, every :attr:`sampling_period`
    seconds of the run.
    """

    liquid: IsaacLiquid
    """
    The liquid of the world the action is run in.
    """

    sampling_period: float = 0.1
    """
    The seconds of the run from one count to the next.
    """

    _samples: list[LiquidSample] = field(default_factory=list, init=False)
    """
    The counts so far, in the order of the run.
    """

    @property
    def observation_period(self) -> float:
        return self.sampling_period

    def observe_now(self, *, time: float) -> None:
        self._samples.append(self.liquid.sample(time=time))

    def recorded_flow(self) -> LiquidFlow:
        """
        :return: Where the liquid was so far.
        """
        return LiquidFlow(
            particle_count=len(self.liquid.start_positions),
            particle_volume=self.liquid.filling.liquid.particle_volume,
            samples=list(self._samples),
        )
