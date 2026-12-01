"""
Watching the world an action is run in: where everything was and what happened, each at
the second of the run it was seen at.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from uuid import UUID

import numpy as np
from cramph.executor import Executor, StatechartExecutor, TickingExecutorExtension
from segmind.datastructures.events import EventWithTrackedObjects, InsertionEvent
from segmind.event_segmentation import Segmind
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Self

from llm_reasoner.inner_world.trajectories import Trajectory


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


# %% what happened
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
class EventRecording(RunObservation):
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

    _next_observation: float = field(default=0.0, init=False)
    """
    The second of the run the detectors are next ticked at.
    """

    def observe_start(self) -> None:
        """
        Tick the detectors as often on the world as it is as they need to see it at
        rest, so that what holds at the start and any motion from it on are detected.
        """
        for _ in range(self.segmentation.ticks_to_see_the_world_at_rest):
            self.segmentation.tick()
        self._keep_new_events(time=0.0)
        self._next_observation = self.segmentation.tick_period

    def observe(self, *, time: float) -> None:
        if time < self._next_observation:
            return
        self.segmentation.tick()
        self._keep_new_events(time=time)
        self._next_observation = time + self.segmentation.tick_period

    def observe_end(self, *, time: float) -> None:
        """
        Tick the detectors as often as they need to see the world at rest, so that what
        the run ended in is detected.
        """
        for _ in range(self.segmentation.ticks_to_see_the_world_at_rest):
            self.segmentation.tick()
        self._keep_new_events(time=time)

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
