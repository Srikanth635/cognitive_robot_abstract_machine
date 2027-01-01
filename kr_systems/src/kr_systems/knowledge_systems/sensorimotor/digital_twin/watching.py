"""Goes along with a plan of Coraplex and compares each picking up, placing and pouring with its predicted events.  It only watches."""

from __future__ import annotations

import typing
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

from kr_systems.cram_interface.actions import (
    Action as CoraplexAction,
    PickUpAction,
    PlaceAction,
    PouringAction,
)
from kr_systems.cram_interface.statecharts import (
    LifeCycleValue,
    StatechartExecutor,
    StatechartNode,
    TickingExecutorExtension,
)
from kr_systems.cram_interface.things import HasFillLevel
from kr_systems.cram_interface.world import Body

from kr_systems.knowledge_systems.sensorimotor import (
    Action,
    Condition,
    FlowBegins,
    GoalStateReached,
    Movement,
    Observation,
    Outcome,
    Relation,
    Remembered,
    SensorimotorEvent,
    SurfaceContact,
    advice,
    compare,
    look_before,
)

from kr_systems.knowledge_systems.sensorimotor.digital_twin.asking import SensorimotorSystem
from kr_systems.knowledge_systems.sensorimotor.digital_twin.movements import (
    TellsHowLong,
    TellsWhenEnough,
    carrier_of,
    is_above,
    is_done,
    metres_left,
    movements_of,
    seconds_at_full_speed,
    surface_below,
)
from kr_systems.knowledge_systems.sensorimotor.digital_twin.observing import SegmindObserver
from kr_systems.knowledge_systems.sensorimotor.digital_twin.streams import StreamObserver


@dataclass(eq=False, kw_only=True)
class Noticed:
    """That an event did not come as predicted, and when that was clear."""

    at: float
    action: Action
    event: SensorimotorEvent
    outcome: Outcome

    def __str__(self) -> str:
        return f"{self.at:6.2f}s  {self.event}: {self.outcome}"


@dataclass(kw_only=True)
class EventWatcher(TickingExecutorExtension):
    """
    An extension of the executor of a plan::

        watcher = EventWatcher(bodies=[mug.root])
        executor.extensions.append(watcher)
        executor.execute()
        for action in watcher.actions: print(action.name, advice(action))

    :attr:`actions` can be asked at any time, also while the plan goes on.  A pouring is only compared if both vessels have a fill level in CRAM, see
    :mod:`streams`.
    """

    bodies: Iterable[Body]
    system: SensorimotorSystem = field(default_factory=SensorimotorSystem)
    feel: Callable[[Observation], Mapping[str, float] | None] | None = None
    """
    What was felt of the thing at an event, such as ``{"weight": 0.45}`` when it left the table.  A real robot has it from its sensors.  A simulation
    without physics feels nothing, so there somebody has to say it, or nothing is learned.
    """
    cues: Callable[[CoraplexAction], Mapping[str, float] | None] | None = None
    """What somebody takes the properties of the thing to be before an action, such as ``{"fill level": 0.9}``.  They can come from another system."""
    is_simulation: bool = True
    """Whether the world is only simulated.  Whoever follows a real robot has to say so."""
    every: int = 5
    """After how many ticks of the plan to look.  While an event is due it looks at every tick."""
    actions: list[Action] = field(default_factory=list)
    noticed: list[Noticed] = field(default_factory=list)
    """Whatever did not come as predicted, as soon as it was clear, so before the plan goes on to do something about it."""
    not_ready: list[tuple[Action, Condition]] = field(default_factory=list)
    """What an action needed from before it and was not so in the world when it began.  It is only noted."""
    only_in: CoraplexAction | None = None
    """The action to go along with, with all that is done in it.  Without one it is the whole plan."""
    learned: list[Remembered] = field(default_factory=list, init=False)
    """What the system has remembered from it."""
    observer: SegmindObserver | None = field(default=None, init=False)
    _streams: list[StreamObserver] = field(default_factory=list, init=False)
    _begun: dict[int, Action] = field(default_factory=dict, init=False)
    _nodes: dict[int, CoraplexAction] = field(default_factory=dict, init=False)
    """The other way round: for each action what it is in the plan."""
    _first: dict[int, int] = field(default_factory=dict, init=False)
    """For each action how much had been seen when it began."""
    _open: dict[Body, tuple[Action, bool]] = field(default_factory=dict, init=False)
    """The last action with each body, and whether it is over.  What happens before the next one still belongs to it."""
    _steps: dict[int, dict[str, StatechartNode]] = field(default_factory=dict, init=False)
    """For each action the movements that bring about its events."""
    _there: set[tuple[int, str]] = field(default_factory=set, init=False)
    """Which goal states were seen to be reached, by action and phase."""
    _over: set[int] = field(default_factory=set, init=False)
    _ticks: int = field(default=0, init=False)

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        if self.observer is None:
            self.observer = SegmindObserver(world=executor.context.world, bodies=self.bodies)
            self.observer.look(executor.time)
        self._ticks += 1
        changed, due = self._follow(executor), self._time(executor)
        if changed or due or self._ticks % self.every == 0:
            self._look(executor.time)
            for action, is_over in self._open.values():
                self._compare(action, is_over, executor.time)
                if self._arrivals(action, executor.time):  # a goal state can be reached at the same moment as the contact that it waits for
                    self._compare(action, is_over, executor.time)
                self._note(action, executor.time)
                self._note_how_far(action, executor)
                if is_over and id(action) not in self._over:
                    self._over.add(id(action))
                    self.learned += self.system.learn_from(action)
                    self.system.remember(action)

    def _compare(self, action: Action, is_over: bool, now: float) -> None:
        compare(action, self.observer.seen[self._first[id(action)] :], is_over=is_over, now=now, watched=self._watched, is_simulation=self.is_simulation)

    @property
    def _watched(self) -> list[Body]:
        """What the observers look at."""
        return [*self.observer.bodies, *(each.contents for each in self._streams)]

    def _arrivals(self, action: Action, now: float) -> bool:
        """Notes which goal states were reached, and says whether there was a new one."""
        steps = self._steps[id(action)]
        return any([
            self._arrived(action, each, steps[each.phase], now) for each in action.events if isinstance(each, GoalStateReached) and each.phase in steps
        ])  # fmt: skip

    def _time(self, executor: StatechartExecutor) -> bool:
        """Notes when the movements begin and end that bring about the events, and says whether an event is due now."""
        due = False
        for action, is_over in self._open.values():
            due = self._arrivals(action, executor.time) or due
            for event in action.events:
                step = self._steps[id(action)].get(event.phase)
                if step is None or isinstance(event, GoalStateReached):
                    continue
                is_running = step.life_cycle_state is LifeCycleValue.RUNNING
                if event.movement is None and is_running:
                    depends_on_level = isinstance(event, FlowBegins) and not isinstance(step, TellsHowLong)
                    takes = None if depends_on_level else seconds_at_full_speed(step, executor.context.world)
                    event.movement = Movement(begins=executor.time, takes=takes)
                elif event.movement is not None and event.movement.ends is None and not is_running:
                    event.movement.ends = executor.time
                due = due or (not is_over and event.movement is not None and event.observed is None)
        return due

    def _arrived(self, action: Action, event: GoalStateReached, step: StatechartNode, now: float) -> bool:
        """Notes that a goal state is reached, and says whether that is new."""
        if (id(action), event.phase) in self._there or not self._can_be_reached(action, event):
            return False
        if not (step.has_enough if isinstance(step, TellsWhenEnough) else is_done(step, self._nodes[id(action)])):
            return False
        self._there.add((id(action), event.phase))
        self.observer.seen.append(
            Observation(makes_contact=None, tracked_object=event.tracked_object, with_object=None, at=now, arrived=event.phase)
        )
        return True

    def _can_be_reached(self, action: Action, event: GoalStateReached) -> bool:
        """
        The movement being done is not enough: the contact event before it has to have come, and to hold still.  And where the state is about two things, their
        places in the world have to fit it.
        """
        phase = next(each for each in action.phases if each.ends_with is event)
        before = next((each for each in reversed(action.events[: phase.number - 1]) if not isinstance(each, GoalStateReached)), None)
        if before is not None:
            if before.observed is None or self.touch(before.observed.tracked_object, before.observed.with_object) is (not before.makes_contact):
                return False
        first, second = phase.subgoal.first, phase.subgoal.second
        if phase.subgoal.relation is Relation.IS_ABOVE and isinstance(first, Body) and isinstance(second, Body):
            return is_above(first, second)
        return True

    def touch(self, one: Body, other: Body) -> bool | None:
        """Whether two things touch now, or one is in the other if it is contents, or None if nobody can tell."""
        contents = {each.contents: each for each in self._streams}
        stream = contents.get(one) or contents.get(other)
        return self.observer.touch(one, other) if stream is None else stream.touch(one, other)

    def _note_how_far(self, action: Action, executor: StatechartExecutor) -> None:
        """Whether a thing touched the surface where the hand was told to put it, or on the way there."""
        event = action.event_of(SurfaceContact)
        if event is not None and event.observed is not None and event.movement is not None and event.movement.left is None:
            step = self._steps[id(action)][event.phase]
            event.movement.left = metres_left(step, executor.context.world) if event.movement.ends is None else 0.0

    def _note(self, action: Action, now: float) -> None:
        known = {(id(each.event), each.outcome) for each in self.noticed}
        self.noticed += [
            Noticed(at=now, action=action, event=each, outcome=each.outcome) for each in action.problems if (id(each), each.outcome) not in known
        ]

    def _look(self, at: float) -> None:
        new = self.observer.look(at)
        for each in self._streams:
            new = [*new, *(streamed := each.look(at))]
            self.observer.seen.extend(streamed)
        for each in new if self.feel is not None else ():
            each.measured = self.feel(each)

    def _follow(self, executor: StatechartExecutor) -> bool:
        """Notes which actions have begun or ended."""
        changed = False
        for node in executor.statechart.nodes:
            if not isinstance(node, (PickUpAction, PlaceAction, PouringAction)) or not self._is_followed(node):
                continue
            if isinstance(node, PouringAction) and not _can_be_watched(node):
                continue
            is_running = node.life_cycle_state is LifeCycleValue.RUNNING
            action = self._begun.get(id(node))
            if action is None and is_running:
                self._begin(node)
                changed = True
            elif action is not None and not is_running:
                body = _body_of(node)
                if self._open.get(body) == (action, False):
                    self._open[body] = (action, True)
                    changed = True
        return changed

    def _is_followed(self, node: StatechartNode | None) -> bool:
        while node is not None and node is not self.only_in:
            node = node.parent_node
        return node is self.only_in

    def _begin(self, node: CoraplexAction) -> None:
        body, support, more = _body_of(node), None, {}
        self._look(self.observer.seen[-1].at if self.observer.seen else 0.0)
        if isinstance(node, PouringAction):
            more = self._watch_stream(node)
        if isinstance(node, PickUpAction):
            support = carrier_of(body, among=self.observer.touched_by(body))
        if isinstance(node, PlaceAction):
            support = surface_below(body, at=node.goal_pose, robot=node.robot)
        action = self.system.expect(
            type(node).__name__, object=body, hand=node.arm.end_effector.tool_frame, support=support, kind=_kind_of(node),
            cues=None if self.cues is None else self.cues(node), **more
        )
        self.not_ready += [(action, each) for each in look_before(action, self.touch, is_simulation=self.is_simulation)]
        self._begun[id(node)], self._nodes[id(action)] = action, node
        self._steps[id(action)] = movements_of(node, action)
        self._first[id(action)] = len(self.observer.seen)
        self._open[body] = (action, False)
        self.actions.append(action)

    def _watch_stream(self, node: PouringAction) -> dict[str, Body]:
        world = node.world
        [receiver] = [each for each in world.get_semantic_annotations_by_type(semantic_annotation_type=HasFillLevel) if each.root is node.target_container]
        stream = StreamObserver(source=node.source_container, receiver=receiver)
        self._streams.append(stream)
        return {"goal": receiver.root, "contents": stream.contents}

    def __str__(self) -> str:
        lines: list[str] = []
        for action in self.actions:
            lines.append(action.name)
            lines += [f"  {_when(each.observed)}  {each.phase:<10} {each}: {each.outcome}{_predicted(each)}" for each in action.events]
            lines += [f"  advice: {each}" for each in advice(action)]
        return "\n".join(lines)


def _body_of(node: typing.Any) -> Body:
    if isinstance(node, PouringAction):
        return node.source_container.root
    return (node.grasp_candidate.graspable if isinstance(node, PickUpAction) else node.graspable).root


def _kind_of(node: typing.Any) -> str:
    if isinstance(node, PouringAction):
        return type(node.source_container).__name__
    return type(node.grasp_candidate.graspable if isinstance(node, PickUpAction) else node.graspable).__name__


def _can_be_watched(node: PouringAction) -> bool:
    vessels = node.world.get_semantic_annotations_by_type(semantic_annotation_type=HasFillLevel)
    return any(each.root is node.target_container and StreamObserver.can_watch(node.source_container, each) for each in vessels)


def _predicted(event: SensorimotorEvent) -> str:
    predicted = event.predicted
    if predicted is None:
        return ""
    if predicted.at is not None:
        return f" (predicted at {predicted.at:.2f}s)"
    return f" (predicted from {event.movement.begins:.2f}s" + (f" to {event.movement.ends:.2f}s)" if event.movement.ends is not None else " on)")


def _when(seen: typing.Any) -> str:
    return "      -" if seen is None else f"{seen.at:6.2f}s"
