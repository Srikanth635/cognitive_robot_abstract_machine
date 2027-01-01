"""
Pours until there is enough, with the two poses that Coraplex works out itself: beside
the vessel, and tilted.

In here is only when the tilting waits, when it ends, and how fast it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kr_systems.cram_interface.actions import (
    Action,
    HasArmParameter,
    MovesToolCenterPoint,
    PouringAction,
)
from kr_systems.cram_interface.filling import MeasuredFilling
from kr_systems.cram_interface.motions import (
    CartesianOrientation,
    CartesianPose,
    CartesianPosition,
)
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
from kr_systems.cram_interface.world import KinematicChain
from kr_systems.careful_execution.fill_to_level import FULL, Filled, runs_at, tilt_of
from krrood.symbolic_math.symbolic_math import (
    Scalar,
    logic_and,
    logic_not,
    logic_or,
    trinary_if_cases,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from kr_systems.knowledge_systems.sensorimotor import FlowBegins, FlowEnds, Movement, compare
from kr_systems.knowledge_systems.sensorimotor.digital_twin import SensorimotorSystem, StreamObserver
from kr_systems.careful_execution.tilt_until_it_runs import can_be_watched, vessel_of
from typing_extensions import Any


# %% how it is to run


@dataclass(frozen=True, kw_only=True)
class Flow:
    """
    How fast it may run, and when it counts as enough.

    All of it is estimated, and none of it says where the hand is.
    """

    at_most: float = 0.1
    """
    How much is to run at most, in parts of the vessel per second.
    """

    last_drops: float = 0.02
    """
    The same just before there is enough.
    """

    has_stopped: float = 0.001
    """
    Below this nothing runs any more, since the model of the digital twin never quite
    gets to zero.
    """

    goes_on_for: float = 0.3
    """
    How long as much goes on running after the hand begins to turn back, in s.
    """

    is_empty_after: float = 2.0
    """
    How long nothing may run once it is fully tilted before it is given up, in s.
    """

    too_much: float = 1.3
    """
    How many times as much as may run has to run until the hand turns back a little.
    """

    fastest_tilting: float = 0.2
    """
    How fast the hand may tilt at most while it is watched, in rad/s.
    """

    def limit(self, *, missing: float) -> float:
        """
        :param missing: How much is still missing, as a part of the vessel.
        :return: How much may run now.
        """
        return min(self.at_most, self.last_drops + missing)

    def will_be_enough(self, *, missing: float, running: float) -> bool:
        """
        :param missing: How much is still missing, as a part of the vessel.
        :param running: How much runs, in parts of the vessel per second.
        :return: Whether there is enough once what still runs has arrived.
        """
        return missing <= running * self.goes_on_for


# %% what is watched


@dataclass(eq=False, repr=False, kw_only=True)
class WatchesTheVessel(EndedByOwner, StatechartNode):
    """
    Watches how full the vessel gets.
    """

    result: Filled
    """
    What became of the pouring.
    """

    flow: Flow
    """
    How it is to run.
    """

    @property
    def missing(self) -> float:
        """
        How much is still missing, as a part of the vessel.
        """
        return self.result.wanted - self.result.receiver.fill_level

    @property
    def running(self) -> float:
        """
        How much runs now, in parts of the vessel per second.
        """
        return MeasuredFilling(vessel=self.result.receiver).rise


@dataclass(eq=False, repr=False, kw_only=True)
class RunsFastEnough(WatchesTheVessel):
    """
    Observes whether as much runs as may, so that nobody has to tilt further.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        :return: Whether as much runs as may.
        """
        if self.running >= self.flow.limit(missing=self.missing):
            return ObservationStateValue.TRUE
        return ObservationStateValue.FALSE


@dataclass(eq=False, repr=False, kw_only=True)
class RunsTooFast(WatchesTheVessel):
    """
    Observes whether so much more runs than may that the hand has to turn back a little.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        :return: Whether so much more runs that the hand has to turn back.
        """
        limit = self.flow.limit(missing=self.missing)
        if self.running >= self.flow.too_much * limit:
            return ObservationStateValue.TRUE
        return ObservationStateValue.FALSE


@dataclass(eq=False, repr=False, kw_only=True)
class IsOver(WatchesTheVessel):
    """
    Observes whether there is enough, or nothing more comes although it is fully tilted.
    """

    stream: StreamObserver
    """
    What sees when it begins and ends to run.
    """

    tilting: CartesianOrientation
    """
    The movement that tilts.
    """

    has_enough: bool = field(default=False, init=False)
    """
    Whether there is enough.
    """

    is_empty: bool = field(default=False, init=False)
    """
    Whether nothing more comes.
    """

    _seconds: float = field(default=0.0, init=False)
    """
    For how long it has been watched.
    """

    _seconds_without: float = field(default=0.0, init=False)
    """
    For how long nothing has run although it is fully tilted.
    """

    def on_start(self) -> None:
        """
        Begins to count anew.
        """
        self.has_enough = self.is_empty = False
        self._seconds = self._seconds_without = 0.0

    def on_tick(self) -> ObservationStateValue:
        """
        :return: Whether the tilting is over.
        """
        duration = self.context.require_tick_duration()
        self._seconds += duration
        self._note_the_beginning()
        if not self.has_enough and not self.is_empty:
            self.has_enough = self.flow.will_be_enough(
                missing=self.missing, running=self.running
            )
            self._count_without(duration=duration)
        is_over = self.has_enough or self.is_empty
        return ObservationStateValue.TRUE if is_over else ObservationStateValue.FALSE

    def _note_the_beginning(self) -> None:
        """
        How far it was tilted when it began to run tells how full the source was.
        """
        for each in self.stream.look(self._seconds):
            if each.makes_contact and self.result.ran_at is None:
                self.result.ran_at = tilt_of(self.result.source)
                each.measured = {"fill level": self.result.seems}

    def _count_without(self, *, duration: float) -> None:
        """
        :param duration: How long the tick takes, in s.
        """
        is_tilted = self.tilting.observation_state == ObservationStateValue.TRUE
        if is_tilted and self.running < self.flow.has_stopped:
            self._seconds_without += duration
        else:
            self._seconds_without = 0.0
        self.is_empty = self._seconds_without > self.flow.is_empty_after


@dataclass(eq=False, repr=False, kw_only=True)
class HasStoppedRunning(WatchesTheVessel):
    """
    Observes whether nothing runs any more.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        :return: Whether nothing runs.
        """
        if self.running < self.flow.has_stopped:
            return ObservationStateValue.TRUE
        return ObservationStateValue.FALSE


@dataclass(eq=False, repr=False, kw_only=True)
class NothingCame(WatchesTheVessel):
    """
    Observes whether it was given up without anything having run.
    """

    is_over: IsOver
    """
    What ends the tilting.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        :return: Whether it was in vain.
        """
        if self.is_over.is_empty and self.result.ran_at is None:
            return ObservationStateValue.TRUE
        return ObservationStateValue.FALSE


# %% the step


@dataclass(eq=False, repr=False, kw_only=True)
class PourUntilThereIsEnough(
    MovesToolCenterPoint,
    HasArmParameter,
    SucceedsOnObservingTrue,
    FailsOnObservingFalse,
    Action,
):
    """
    Tilts to Coraplex's tilted pose, waits on the way as long as enough runs, turns back
    towards Coraplex's upright pose while too much does, and goes there once there is
    enough.

    All the time the hand stays at the place that both poses have.
    """

    upright: Pose3Dimensional
    """
    Where Coraplex holds the hand before it tilts it.
    """

    tilted: Pose3Dimensional
    """
    Where Coraplex holds the hand once it is fully tilted.
    """

    result: Filled
    """
    What became of the pouring.
    """

    report: list[Any]
    """
    Where the result is put down.
    """

    system: SensorimotorSystem
    """
    Who predicted when it runs, and learns from what came.
    """

    is_simulation: bool
    """
    Whether nothing real is poured.
    """

    flow: Flow = field(default_factory=Flow)
    """
    How it is to run.
    """

    turning_speed: float
    """
    How fast the hand turns, in rad/s.
    """

    is_over: IsOver | None = field(default=None, init=False)
    """
    What ends the tilting.
    """

    has_stopped: HasStoppedRunning | None = field(default=None, init=False)
    """
    What sees that nothing runs any more.
    """

    nothing_came: NothingCame | None = field(default=None, init=False)
    """
    What sees that it was in vain.
    """

    staying: CartesianPosition | None = field(default=None, init=False)
    """
    What keeps the hand at its place, without which it does not tilt any further.
    """

    turning_back: CartesianOrientation | None = field(default=None, init=False)
    """
    The movement back to the upright pose, which waits as long as it is not needed.
    """

    _level_before: float = field(default=0.0, init=False)
    """
    How full the vessel was before.
    """

    @property
    def has_enough(self) -> bool:
        """
        The Flanagan system asks for this, to know when the vessel is as full as wanted.
        """
        return self.is_over is not None and self.is_over.has_enough

    def _create_children(self) -> None:
        watched = {"result": self.result, "flow": self.flow}
        chain = KinematicChain(
            root=self.controlled_root, tip=self.arm.end_effector.tool_frame
        )
        self.staying = CartesianPosition(
            kinematic_chain=chain,
            goal_point=self.tilted.position,
            threshold=self.position_threshold,
        )
        tilting, self.turning_back = (
            CartesianOrientation(
                kinematic_chain=chain,
                goal_orientation=pose.rotation_matrix,
                cruise_angular_velocity=self.turning_speed,
                threshold=self.orientation_threshold,
            )
            for pose in (self.tilted, self.upright)
        )
        stream = StreamObserver(
            source=self.result.source, receiver=self.result.receiver
        )
        self.is_over = IsOver(stream=stream, tilting=tilting, **watched)
        self.has_stopped = HasStoppedRunning(**watched)
        self.nothing_came = NothingCame(is_over=self.is_over, **watched)
        fast_enough, too_fast = RunsFastEnough(**watched), RunsTooFast(**watched)
        for each in (
            self.is_over,
            self.has_stopped,
            self.nothing_came,
            fast_enough,
            too_fast,
            *self.keep_base_still(),
            self.staying,
            tilting,
            self.turning_back,
        ):
            self._add_child_to_statechart(node=each)
        tilting.pause_condition = logic_or(
            fast_enough.observes_true, logic_not(self.staying.observes_true)
        )
        tilting.interrupt_condition = self.is_over.observes_true
        self.turning_back.pause_condition = logic_not(
            logic_or(self.is_over.observes_true, too_fast.observes_true)
        )

    def build_artifacts(self) -> NodeArtifacts:
        """
        :return: That it is done once the source is upright again and nothing runs, and
            that it failed if nothing came at all.
        """
        done = logic_and(
            self.is_over.observes_true,
            self.staying.observes_true,
            self.turning_back.observes_true,
            self.has_stopped.observes_true,
        )
        return NodeArtifacts(
            observation=trinary_if_cases(
                cases=[
                    (self.nothing_came.observes_true, Scalar.const_false()),
                    (done, Scalar.const_true()),
                ],
                else_result=Scalar.const_trinary_unknown(),
            )
        )

    def on_start(self) -> None:
        """
        Notes how full the vessel is before, and when it should begin to run.
        """
        super().on_start()
        self._level_before = self.result.receiver.fill_level
        movement = Movement(begins=0.0, takes=self.seconds_until())
        self.result.event.movement = movement

    def seconds_until(self) -> float | None:
        """
        :return: How long it should take until it runs, if somebody said how full the
            source is.
        """
        said = self.result.said
        if said is None:
            return None
        self.result.expected_at = runs_at(said, self.result.source)
        return self.result.expected_at / self.turning_speed

    def on_end(self) -> None:
        """
        Compares what was predicted with what happened, and reports it.
        """
        super().on_end()
        result, is_empty = self.result, self.is_over.is_empty
        is_in_vain = is_empty and self.life_cycle_state is LifeCycleValue.FAILED
        if self.life_cycle_state is not LifeCycleValue.SUCCEEDED and not is_in_vain:
            return
        result.level = result.receiver.fill_level
        result.arrived = result.level - self._level_before
        never = (float("inf"), float("inf"))
        stops = result.pouring.event_of(FlowEnds)
        compare(
            result.pouring,
            self.is_over.stream.seen,
            is_over=result.arrived > 0 or is_empty,
            expected_between={stops.phase: never} if is_empty else {},
            is_simulation=self.is_simulation,
        )
        self.system.learn_from(result.pouring)
        self.report.append(result)


# %% putting it into a plan


@dataclass(kw_only=True)
class StopTiltingAtTheLevel(PlanTransformation[PouringAction]):
    """
    Has the tilting of Coraplex end when there is enough, and not at its angle.
    """

    wanted: float
    """
    How full the vessel is to be, as a part of it.
    """

    said_level: float | None = None
    """
    How full the source is said to be, as a part of it.
    """

    report: list[Any] = field(default_factory=list)
    """
    Where it is put down what became of it.
    """

    system: SensorimotorSystem = field(default_factory=SensorimotorSystem)
    """
    Who predicts when it runs.
    """

    is_simulation: bool = True
    """
    Whether nothing real is poured. Whoever moves a real robot has to say so.
    """

    def is_applicable(self, *, plan_node: PouringAction) -> bool:
        return can_be_watched(plan_node)

    @property
    def level(self) -> float:
        """
        How full it is made, which is never up to the rim.
        """
        return min(self.wanted, FULL)

    def apply(self, *, plan_node: PouringAction) -> None:
        going_there, tilting = (
            each for each in plan_node.nodes if isinstance(each, CartesianPose)
        )
        flow = Flow()
        step = PourUntilThereIsEnough(
            arm=plan_node.arm,
            upright=going_there.goal_pose,
            tilted=tilting.goal_pose,
            result=self._expected(pour=plan_node),
            report=self.report,
            system=self.system,
            is_simulation=self.is_simulation,
            flow=flow,
            turning_speed=min(flow.fastest_tilting, tilting.cruise_angular_velocity),
        )
        plan_node.statechart.replace(node=tilting, replacement=step)

    def _expected(self, *, pour: PouringAction) -> Filled:
        """
        :return: What the Flanagan system expects of the pouring.
        """
        source, receiver = pour.source_container, vessel_of(pour)
        said = self.said_level
        pouring = self.system.expect(
            PouringAction.__name__,
            kind=type(source).__name__,
            cues=None if said is None else {"fill level": said},
            object=source.root,
            goal=receiver.root,
            contents=MeasuredFilling(vessel=source).contents,
            hand=pour.arm.end_effector.tool_frame,
        )
        begins = next(each for each in pouring.events if isinstance(each, FlowBegins))
        return Filled(
            source=source,
            receiver=receiver,
            world=pour.world,
            event=begins,
            pouring=pouring,
            wanted=self.level,
        )
