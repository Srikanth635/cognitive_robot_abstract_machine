"""
Lets Coraplex tilt what it pours from until something runs, and hold it still until nothing runs any more.

Coraplex tilts by the angle it was told, whether or not anything runs out at that angle.  The Flanagan system predicts that the contents reach the
vessel at the end of tilting, and says what it means if they do not: there is less in it, so tilt further, slowly.  It knows nothing of Coraplex.  This
turns its answer into two more steps of :class:`PouringAction`, after tilting:

* If it has run by then, nothing more is tilted.  If not, it is tilted on slowly until it runs, but at most to the angle that Coraplex takes when nobody
  tells it one.  If nothing runs even then, the pouring fails, and the report says why.
* The hand stays where it is until nothing runs any more.

It needs to know whether anything runs.  In the simulation that is CRAM's own model of liquids, so both vessels need a fill level there, and nothing is
changed for vessels without one.  Nothing in CRAM is changed::

    poured = []
    PlanRewriting(transformations=[TiltUntilItRuns(report=poured)])
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
from kr_systems.cram_interface.actions import (
    Action,
    HasArmParameter,
    HasVariablePoses,
    MovesToolCenterPoint,
    PouringAction,
)
from kr_systems.cram_interface.filling import MeasuredFilling
from kr_systems.cram_interface.plans import PlanTransformation
from kr_systems.cram_interface.statecharts import (
    EndedByOwner,
    FailsOnObservingFalse,
    LifeCycleValue,
    NodeArtifacts,
    ObservationStateValue,
    StatechartNode,
    SucceedsOnObservingTrue,
)
from kr_systems.cram_interface.things import HasFillLevel
from kr_systems.cram_interface.world import World
from krrood.symbolic_math.symbolic_math import Scalar, trinary_if_cases
from krrood_spatial_math.spatial_types import Pose3Dimensional
from kr_systems.knowledge_systems.sensorimotor import Action as SensorimotorAction
from kr_systems.knowledge_systems.sensorimotor import (
    FlowBegins,
    Observation,
    Outcome,
    SensorimotorEvent,
    compare,
)
from kr_systems.knowledge_systems.sensorimotor.digital_twin import SensorimotorSystem
from kr_systems.knowledge_systems.sensorimotor.digital_twin import StreamObserver

TILT_AT_MOST = next(each.default for each in dataclasses.fields(PouringAction) if each.name == "tilt_angle")
"""In rad.  What Coraplex takes itself if nobody says anything."""

TILTING_SPEED = 0.2
"""In rad/s, for tilting on.  Our own estimate."""

RUNS = 0.02
"""What counts as running, in parts of the vessel per second: about 10 ml per second into a mug.  Less is only drops.  Our own estimate."""

STOPPED = 0.001
"""Below this nothing runs any more.  CRAM's model never quite gets to zero.  Our own estimate."""

WAIT_AT_MOST = 15.0
"""How long the hand waits for it to stop, in s.  Our own estimate."""


@dataclass(kw_only=True)
class Poured:
    """What became of one pouring."""

    source: HasFillLevel
    receiver: HasFillLevel
    world: World
    """Coraplex also tries actions in a copy of the world, and those are reported as well."""
    event: SensorimotorEvent
    """The predicted beginning, compared with what happened."""
    tilted_on: float = 0.0
    """How much further it was tilted than it was told, in rad."""
    arrived: float = 0.0
    """How much of the vessel was filled, as a part of it."""
    still_runs: bool = False
    """Whether it was still running when the waiting was given up."""

    @property
    def ran(self) -> bool:
        return self.event.observed is not None

    def __str__(self) -> str:
        source, receiver = self.source.root.name.name, self.receiver.root.name.name
        why = f" Most likely {self.event.correction.means}." if self.event.correction else ""
        on = f" after it was tilted {np.degrees(self.tilted_on):.0f} degrees further than told" if self.tilted_on else ""
        if not self.ran:
            return f"nothing ran out of {source}{on.replace('after', 'even after')}.{why}"
        still = " It still ran when the hand stopped waiting." if self.still_runs else ""
        return f"{source} ran into {receiver}{on}, and filled {self.arrived:.0%} of it.{why}{still}"


# The steps ---------------------------------------------------------------------------------------


@dataclass(eq=False, repr=False, kw_only=True)
class NoteTheLevel(SucceedsOnObservingTrue, StatechartNode):
    """Notes how full the vessel is before anything is poured."""

    receiver: HasFillLevel
    before: float = field(default=0.0, init=False)

    def build_artifacts(self) -> NodeArtifacts:
        return NodeArtifacts(observation=Scalar.const_true())

    def on_start(self) -> None:
        self.before = self.receiver.fill_level

    @property
    def arrived(self) -> float:
        return self.receiver.fill_level - self.before


@dataclass(eq=False, repr=False, kw_only=True)
class HasRun(EndedByOwner, StatechartNode):
    """Observes whether something runs into the vessel, or has since the level was noted."""

    noted: NoteTheLevel
    ticks: int = field(default=0, init=False)
    runs: bool = field(default=False, init=False)

    def on_start(self) -> None:
        self.ticks, self.runs = 0, False

    def on_tick(self) -> ObservationStateValue:
        self.ticks += 1
        flow = MeasuredFilling(vessel=self.noted.receiver).rise
        self.runs = flow > RUNS or self.noted.arrived > RUNS  # as much as runs in a second
        return ObservationStateValue.TRUE if self.runs else ObservationStateValue.FALSE


@dataclass(eq=False, repr=False, kw_only=True)
class HasStopped(EndedByOwner, StatechartNode):
    """Observes whether nothing runs into the vessel any more, or it took too long."""

    receiver: HasFillLevel
    ticks: int = field(default=0, init=False)
    runs: bool = field(default=True, init=False)

    def on_start(self) -> None:
        self.ticks, self.runs = 0, True

    def on_tick(self) -> ObservationStateValue:
        self.ticks += 1
        self.runs = MeasuredFilling(vessel=self.receiver).rise > STOPPED
        too_long = self.ticks * self.context.require_tick_duration() > WAIT_AT_MOST
        return ObservationStateValue.FALSE if self.runs and not too_long else ObservationStateValue.TRUE


@dataclass(eq=False, repr=False, kw_only=True)
class TiltOn(MovesToolCenterPoint, HasArmParameter, SucceedsOnObservingTrue, FailsOnObservingFalse, Action):
    """Succeeds once something runs, and fails if nothing does at :attr:`furthest`.  It only moves if it has to."""

    furthest: Pose3Dimensional
    noted: NoteTheLevel
    pouring: SensorimotorAction
    result: Poured
    report: list[Poured]
    speed: float = TILTING_SPEED

    stream: HasRun | None = field(default=None, init=False)
    on: StatechartNode | None = field(default=None, init=False)
    _start: np.ndarray | None = field(default=None, init=False)

    def _create_children(self) -> None:
        self.stream = HasRun(noted=self.noted)
        self.on = self.tool_center_point_goal(
            target=self.furthest, arm=self.arm, cruise_linear_velocity=self.speed * 0.05, cruise_angular_velocity=self.speed
        )
        self._add_child_to_statechart(node=self.stream)
        self._add_child_to_statechart(node=self.on)
        self.on.start_condition = self.stream.observes_false

    def build_artifacts(self) -> NodeArtifacts:
        cases = [(self.stream.observes_true, Scalar.const_true()), (self.on.observes_true, Scalar.const_false())]
        return NodeArtifacts(observation=trinary_if_cases(cases=cases, else_result=Scalar.const_trinary_unknown()))

    def on_start(self) -> None:
        super().on_start()
        self._start = _hand(self)

    def on_end(self) -> None:
        super().on_end()
        if self.life_cycle_state not in (LifeCycleValue.SUCCEEDED, LifeCycleValue.FAILED):
            return  # something else ended it
        if self.stream.ticks > 1:
            self.result.tilted_on = _angle_between(self._start, _hand(self))
        now = (self.stream.ticks - 1) * self.context.require_tick_duration()  # it was predicted for the end of tilting, which is 0 here
        event = self.result.event
        seen = [Observation(makes_contact=True, tracked_object=event.tracked_object, with_object=event.with_object, at=now)]
        compare(self.pouring, seen if self.stream.runs else [], expected_between={event.phase: (0.0, 0.0)}, now=max(now, 1e-9))
        self.report.append(self.result)


@dataclass(eq=False, repr=False, kw_only=True)
class StayUntilItStops(MovesToolCenterPoint, HasVariablePoses, HasArmParameter, SucceedsOnObservingTrue, Action):
    """Holds the hand where it is until nothing runs any more."""

    noted: NoteTheLevel
    result: Poured

    stopped: HasStopped | None = field(default=None, init=False)
    _here: Pose3Dimensional | None = field(default=None, init=False)

    @property
    def variable_poses(self) -> list[Pose3Dimensional]:
        return [] if self._here is None else [self._here]

    def _create_children(self) -> None:
        self._here = self.create_variable_pose(name="here", reference_frame=self.world.root)
        self.stopped = HasStopped(receiver=self.noted.receiver)
        self._add_child_to_statechart(node=self.stopped)
        self._add_child_to_statechart(node=self.tool_center_point_goal(target=self._here, arm=self.arm))

    def build_artifacts(self) -> NodeArtifacts:
        cases = [(self.stopped.observes_true, Scalar.const_true())]
        return NodeArtifacts(observation=trinary_if_cases(cases=cases, else_result=Scalar.const_trinary_unknown()))

    def on_start(self) -> None:
        super().on_start()
        hand = self.world.compute_forward_kinematics(root=self.world.root, tip=self.arm.end_effector.tool_frame)
        self.set_variable_pose(variable_pose=self._here, value=hand.pose)

    def on_end(self) -> None:
        super().on_end()
        self.result.arrived, self.result.still_runs = self.noted.arrived, self.stopped.runs


def _hand(action: Action) -> np.ndarray:
    return action.world.compute_forward_kinematics_np(root=action.world.root, tip=action.arm.end_effector.tool_frame).copy()


def _angle_between(one: np.ndarray, other: np.ndarray) -> float:
    return float(np.arccos(np.clip((np.trace(one[:3, :3].T @ other[:3, :3]) - 1) / 2, -1, 1)))


# The transformation ------------------------------------------------------------------------------


def vessel_of(pour: PouringAction) -> HasFillLevel | None:
    """What is poured into, if CRAM knows how full it is."""
    vessels = pour.world.get_semantic_annotations_by_type(semantic_annotation_type=HasFillLevel)
    return next((each for each in vessels if each.root is pour.target_container), None)


def can_be_watched(pour: PouringAction) -> bool:
    """Whether CRAM knows how full both vessels are, and that the one runs into the other."""
    source, receiver = pour.source_container, vessel_of(pour)
    return receiver is not None and StreamObserver.can_watch(source, receiver) and receiver.poured_from() is source


@dataclass(kw_only=True)
class TiltUntilItRuns(PlanTransformation[PouringAction]):
    """Puts :class:`TiltOn` and :class:`StayUntilItStops` after the last step of a pouring."""

    report: list[Poured] = field(default_factory=list)
    system: SensorimotorSystem = field(default_factory=SensorimotorSystem)
    at_most: float = TILT_AT_MOST
    speed: float = TILTING_SPEED

    def is_applicable(self, *, plan_node: PouringAction) -> bool:
        return can_be_watched(plan_node)

    def apply(self, *, plan_node: PouringAction) -> None:
        source, receiver = plan_node.source_container, vessel_of(plan_node)
        pouring = self.system.expect(
            type(plan_node).__name__,
            object=source.root, goal=receiver.root, contents=MeasuredFilling(vessel=source).contents, hand=plan_node.arm.end_effector.tool_frame,
        )  # fmt: skip
        begins = next(each for each in pouring.events if isinstance(each, FlowBegins))
        if not any(each.outcome is Outcome.MISSING for each in begins.corrections):
            return
        noted = NoteTheLevel(receiver=receiver)
        result = Poured(source=source, receiver=receiver, world=plan_node.world, event=begins)
        on = TiltOn(
            arm=plan_node.arm, furthest=self._pose_when_tilted_by(plan_node, max(self.at_most, plan_node.tilt_angle)), noted=noted, pouring=pouring,
            result=result, report=self.report, speed=self.speed,
        )  # fmt: skip
        first, last = plan_node.nodes[0], plan_node.nodes[-1]
        plan_node.insert_before(reference=first, node=noted)
        plan_node.insert_after(reference=last, node=on)
        plan_node.insert_after(reference=on, node=StayUntilItStops(arm=plan_node.arm, noted=noted, result=result))

    @staticmethod
    def _pose_when_tilted_by(pour: PouringAction, angle: float) -> Pose3Dimensional:
        """Coraplex moves the hand aside with the angle, so that the edge stays over the vessel, and this has to do the same."""
        told = pour.tilt_angle
        try:
            pour.tilt_angle = angle
            return pour._pour_poses()[1]
        finally:
            pour.tilt_angle = told
