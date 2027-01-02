"""
Lets Coraplex pour until the vessel is as full as wanted, and turn what it pours from upright again.

Coraplex has an angle for pouring, but no amount.  Here the end of the pouring is an event and not an angle: it is over when enough has arrived.  So
instead of tilting by the angle it was told, the hand tilts on as long as too little runs, holds still or gives way when enough runs, slows down when
the vessel is nearly as full as wanted, and turns back when it is.  The edge that it runs over stays above the vessel all the time.

How full is meant with what was in the vessel before, as a part of the vessel.  It needs vessels that have a fill level in CRAM, see
:mod:`tilt_until_it_runs`, which is for when nobody says how much.  Use one of the two.  Nothing in CRAM is changed::

    poured = []
    fill = FillTo(wanted=0.8, report=poured)
    PlanRewriting(transformations=[TiltAsFarAsNeeded(fill=fill), *others, fill])

The two stand around the others so that these know how far it may be tilted, and see the pouring as Coraplex made it.  The settings from the properties
then hold the carton high enough for every angle, and do not work out an angle of their own.
"""

from __future__ import annotations

from collections.abc import Callable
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
from kr_systems.cram_interface.motions import CartesianPose
from kr_systems.cram_interface.plans import (
    ConfigurationTransformation,
    PlanTransformation,
)
from kr_systems.cram_interface.statecharts import (
    EndedByOwner,
    LifeCycleValue,
    NodeArtifacts,
    ObservationStateValue,
    StatechartNode,
    SucceedsOnObservingTrue,
)
from kr_systems.cram_interface.things import HasFillLevel
from krrood.symbolic_math.symbolic_math import Scalar, trinary_if_cases
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from scipy.spatial.transform import Rotation
from kr_systems.careful_execution.tilt_until_it_runs import STOPPED, TILT_AT_MOST, Poured, can_be_watched, vessel_of

from kr_systems.knowledge_systems.sensorimotor import Action as SensorimotorAction
from kr_systems.knowledge_systems.sensorimotor import FlowBegins, FlowEnds, Movement, Outcome, compare
from kr_systems.knowledge_systems.sensorimotor.digital_twin import SensorimotorSystem
from kr_systems.knowledge_systems.sensorimotor.digital_twin import StreamObserver

FULL = 0.9
"""How full a vessel is made at most, whatever is wanted.  The same as ``FILL_UP_TO`` of the settings from the properties."""

FLOW = 0.1
"""How much is to run at most, in parts of the vessel per second.  Our own estimate, like all that follow."""

LAST_DROPS = 0.02
"""The same just before the wanted level is reached."""

TILTING = 0.2
"""How fast it is tilted, and turned back while something runs, in rad/s.  Never faster than the step was told that it
takes the place of, and once nothing runs it is turned upright as fast as that."""

UPRIGHT = 0.1
"""In rad.  From this angle on it is tilted slowly, and to it it is turned back."""

LAG = 0.3
"""How long as much goes on running after the hand turns back, in s."""

NOTHING_FOR = 2.0
"""How long nothing may run at the furthest angle before it is given up, in s."""

CLEAR_BY = 0.06
"""How far above the vessel the source has to be when it is turned upright, in m, since it stands beside the vessel no longer tilted, and lower than its rim."""

THERE = (0.05, 0.05)
"""How near the hand has to be to where the source is upright, in m and in rad.  It does not matter where exactly that is, and something else, such as the
distance that is kept from other things, may not let it get there exactly.  Less than :data:`CLEAR_BY`, so that the source is clear of the vessel."""

TOLD_FOR = 3
"""For how many ticks the hand has to be told to be upright before it counts that it is.  Until then it can still be measured against the pose before."""

OFF_BY = 0.01
"""How far the hand may be from where it was told so that it is tilted on although it has stopped running, in m.  Further off, the edge can miss the vessel."""


@dataclass(kw_only=True)
class Filled(Poured):
    """What became of pouring a wanted amount."""

    wanted: float
    """How full the vessel was to be, as a part of it."""
    level: float = 0.0
    """How full it is."""
    pouring: SensorimotorAction
    expected_at: float | None = None
    """How far it should have to be tilted until it runs, in rad, for as full as the source is said to be."""
    ran_at: float | None = None
    """How far it was tilted when it ran."""

    @property
    def said(self) -> float | None:
        """How full the source was said to be."""
        belief = self.event.beliefs.get("fill level")
        return None if belief is None else belief.value

    @property
    def seems(self) -> float | None:
        """How full the source seems to have been, from how far it had to be tilted."""
        return None if self.ran_at is None else level_when_it_runs_at(self.ran_at, self.source)

    @property
    def fell_short(self) -> bool:
        ends = next(each for each in self.pouring.events if isinstance(each, FlowEnds))
        return not self.event.observed and self.event.outcome is Outcome.MISSING or ends.outcome is Outcome.TOO_EARLY

    def __str__(self) -> str:
        receiver, source = self.receiver.root.name.name, self.source.root.name.name
        said = f"{receiver} is {self.level:.0%} full, {self.wanted:.0%} was wanted"
        if self.expected_at is not None and self.ran_at is not None:
            said += (
                f". It ran at {np.degrees(self.ran_at):.0f} degrees and was expected at {np.degrees(self.expected_at):.0f}, "
                f"so {source} seems to have been {self.seems:.0%} full, and {self.said:.0%} was said"
            )
        if not self.fell_short:
            return f"{said}."
        event = next(each for each in self.pouring.problems if each.correction)
        return f"{said}. Nothing more ran out of {source}. Most likely {event.correction}."


# When it should run ------------------------------------------------------------------------------


def _wide_and_high(source: HasFillLevel) -> tuple[float, float]:
    low, high = source.root.combined_mesh.bounds
    return float(high[0] - low[0]), float(high[2] - low[2])


def level_when_it_runs_at(angle: float, source: HasFillLevel) -> float:
    """How full an upright cylinder is that begins to run at an angle.  When it is tilted, what is in it reaches the edge on one side."""
    wide, high = _wide_and_high(source)
    if angle >= np.pi / 2:
        return 0.0
    across = np.linspace(-1, 1, 2001)
    chord = np.sqrt(1 - across**2)
    return float((np.clip(high - wide / 2 * (1 + across) * np.tan(angle), 0, high) * chord).sum() / (high * chord.sum()))


def runs_at(level: float, source: HasFillLevel) -> float:
    """The other way round: how far it has to be tilted until it runs, in rad."""
    low, high = 0.0, np.pi / 2
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if level_when_it_runs_at(middle, source) > level else (low, middle)
    return low


def tilt_of(source: HasFillLevel) -> float:
    return float(np.arccos(np.clip(source.root.global_transform.to_np()[2, 2], -1, 1)))


# The step ----------------------------------------------------------------------------------------


@dataclass(eq=False, repr=False, kw_only=True)
class Pourer(EndedByOwner, StatechartNode):
    """Decides at every tick how far it is to be tilted.  Observes whether it is upright again and nothing runs."""

    result: Filled
    stream: StreamObserver
    off_by: Callable[[], tuple[float, float]]
    """How far the hand is from where it was last told to be, in m and in rad."""
    tilting: float = TILTING
    angle: float = field(default=UPRIGHT, init=False)
    enough: bool = field(default=False, init=False)
    fell_short: bool = field(default=False, init=False)
    may_rise: bool = field(default=False, init=False)
    """Whether nothing runs any more, so that the edge does not have to stay where it is."""
    _ticks: int = field(default=0, init=False)
    _nothing_for: float = field(default=0.0, init=False)
    _upright_for: int = field(default=0, init=False)

    def on_start(self) -> None:
        self.angle, self.enough, self.fell_short, self._ticks, self._nothing_for = UPRIGHT, False, False, 0, 0.0
        self.may_rise, self._upright_for = False, 0

    def on_tick(self) -> ObservationStateValue:
        self._ticks += 1
        dt = self.context.require_tick_duration()
        for each in self.stream.look(self._ticks * dt):
            if each.makes_contact and self.result.ran_at is None:
                self.result.ran_at = tilt_of(self.result.source)
                each.measured = {"fill level": self.result.seems}
        vessel = self.result.receiver
        flow, missing = MeasuredFilling(vessel=vessel).rise, self.result.wanted - vessel.fill_level
        if not self.enough and not self.fell_short:
            self.enough = missing <= flow * LAG
            self._nothing_for = self._nothing_for + dt if self.angle >= TILT_AT_MOST and flow < STOPPED else 0.0
            self.fell_short = self._nothing_for > NOTHING_FOR
        if self.enough or self.fell_short:
            self.may_rise = self.may_rise or flow < STOPPED
            self.angle = UPRIGHT if self.may_rise else max(self.angle - self.tilting * dt, UPRIGHT)
        elif flow >= STOPPED or self.result.ran_at is None or self.off_by()[0] <= OFF_BY:
            aim = min(FLOW, LAST_DROPS + missing)
            self.angle += self.tilting * dt * float(np.clip((aim - flow) / aim, -1, 1))
            self.angle = min(max(self.angle, UPRIGHT), TILT_AT_MOST)
        self._upright_for += self.may_rise
        away, turned = self.off_by()
        is_upright = self._upright_for >= TOLD_FOR and away <= THERE[0] and turned <= THERE[1]
        done = (self.enough or self.fell_short) and is_upright and flow < STOPPED
        return ObservationStateValue.TRUE if done else ObservationStateValue.FALSE


@dataclass(eq=False, repr=False, kw_only=True)
class PourUntilEnough(MovesToolCenterPoint, HasVariablePoses, HasArmParameter, SucceedsOnObservingTrue, Action):
    """Takes the place of tilting by a fixed angle."""

    pose_when_tilted_by: Callable[[float], np.ndarray]
    result: Filled
    report: list[Poured]
    system: SensorimotorSystem
    linear: float | None = None
    turning: float | None = None
    """How fast the hand may go at most, in m/s, and turn, in rad/s, as it was told for the step that this one takes the place of."""

    pourer: Pourer | None = field(default=None, init=False)
    follow: StatechartNode | None = field(default=None, init=False)
    _goal: Pose3Dimensional | None = field(default=None, init=False)
    _told: np.ndarray | None = field(default=None, init=False)
    _before: float = field(default=0.0, init=False)

    @property
    def variable_poses(self) -> list[Pose3Dimensional]:
        return [] if self._goal is None else [self._goal]

    @property
    def _tilting(self) -> float:
        return TILTING if self.turning is None else min(TILTING, self.turning)

    @property
    def has_enough(self) -> bool:
        """The Flanagan system asks for this, to know when the vessel is as full as wanted."""
        return self.pourer is not None and self.pourer.enough

    def _create_children(self) -> None:
        self._goal = self.create_variable_pose(name="goal", reference_frame=self.world.root)
        self.follow = self.tool_center_point_goal(
            target=self._goal, arm=self.arm, cruise_linear_velocity=self.linear, cruise_angular_velocity=self.turning
        )
        stream = StreamObserver(source=self.result.source, receiver=self.result.receiver)
        self.pourer = Pourer(result=self.result, stream=stream, off_by=self._off_by, tilting=self._tilting)
        self._add_child_to_statechart(node=self.pourer)
        self._add_child_to_statechart(node=self.follow)

    def build_artifacts(self) -> NodeArtifacts:
        cases = [(self.pourer.observes_true, Scalar.const_true())]
        return NodeArtifacts(observation=trinary_if_cases(cases=cases, else_result=Scalar.const_trinary_unknown()))

    def on_start(self) -> None:
        super().on_start()
        self._before = self.result.receiver.fill_level
        self._aim(UPRIGHT)
        self.result.event.movement = Movement(begins=0.0, takes=self.seconds_until())

    def seconds_until(self) -> float | None:
        """How long it should take until it runs, if somebody said how full the source is."""
        said = self.result.said
        if said is None:
            return None
        self.result.expected_at = runs_at(said, self.result.source)
        return max(self.result.expected_at - UPRIGHT, 0.0) / self._tilting

    def on_tick(self) -> None:
        self._aim(self.pourer.angle)

    def _aim(self, angle: float) -> None:
        matrix = self.pose_when_tilted_by(angle)
        if self.pourer.may_rise:
            matrix[2, 3] += self._too_low(matrix)
        self._told = matrix
        pose = HomogeneousTransformationMatrix3Dimensional(matrix, reference_frame=self.world.root).pose
        self.set_variable_pose(variable_pose=self._goal, value=pose)

    def _off_by(self) -> tuple[float, float]:
        hand = self.world.compute_forward_kinematics_np(root=self.world.root, tip=self.arm.end_effector.tool_frame)
        between = Rotation.from_matrix(self._told[:3, :3].T @ hand[:3, :3]).magnitude()
        return float(np.linalg.norm(self._told[:3, 3] - hand[:3, 3])), float(between)

    def _too_low(self, world_T_hand: np.ndarray) -> float:
        """How far the hand has to be higher than in a pose so that the source clears the vessel, in m."""
        source, vessel = self.result.source.root, self.result.receiver.root
        hand_T_source = self.world.compute_forward_kinematics_np(root=self.arm.end_effector.tool_frame, tip=source)
        lowest, highest = (
            matrix @ np.c_[body.combined_mesh.vertices, np.ones(len(body.combined_mesh.vertices))].T
            for matrix, body in ((world_T_hand @ hand_T_source, source), (vessel.global_transform.to_np(), vessel))
        )
        return max(float(highest[2].max() + CLEAR_BY - lowest[2].min()), 0.0)

    def on_end(self) -> None:
        super().on_end()
        if self.life_cycle_state is not LifeCycleValue.SUCCEEDED:
            return  # something else ended it
        result = self.result
        result.level = result.receiver.fill_level
        result.arrived = result.level - self._before
        # that nothing runs any more was predicted for when there is enough
        predicted = {"Straighten": (float("inf"), float("inf"))} if self.pourer.fell_short else {}
        needed = result.arrived > 0 or self.pourer.fell_short
        compare(result.pouring, self.pourer.stream.seen, is_over=needed, expected_between=predicted)
        self.system.learn_from(result.pouring)
        self.report.append(result)


@dataclass(kw_only=True)
class FillTo(PlanTransformation[PouringAction]):
    """Puts :class:`PourUntilEnough` in the place of tilting."""

    wanted: float | Callable[[PouringAction], float | None]
    """How full the vessel is to be, as a part of it, or what says it for a pouring.  If that says None, the pouring stays as it is."""
    report: list[Poured] = field(default_factory=list)
    system: SensorimotorSystem = field(default_factory=SensorimotorSystem)
    said_level: Callable[[PouringAction], float | None] | None = None
    """How full the source is said to be, as a part of it.  With that it is predicted when it runs, and a difference tells that it was wrong."""

    def _wanted(self, pour: PouringAction) -> float | None:
        wanted = self.wanted(pour) if callable(self.wanted) else self.wanted
        return None if wanted is None else min(wanted, FULL)

    def is_applicable(self, *, plan_node: PouringAction) -> bool:
        return can_be_watched(plan_node) and self._wanted(plan_node) is not None

    def apply(self, *, plan_node: PouringAction) -> None:
        source, receiver = plan_node.source_container, vessel_of(plan_node)
        said = None if self.said_level is None else self.said_level(plan_node)
        pouring = self.system.expect(
            type(plan_node).__name__, kind=type(source).__name__, cues=None if said is None else {"fill level": said},
            object=source.root, goal=receiver.root, contents=MeasuredFilling(vessel=source).contents, hand=plan_node.arm.end_effector.tool_frame,
        )  # fmt: skip
        begins = next(each for each in pouring.events if isinstance(each, FlowBegins))
        result = Filled(source=source, receiver=receiver, world=plan_node.world, event=begins, pouring=pouring, wanted=self._wanted(plan_node))
        tilting = plan_node.nodes[-1]
        told = next((each for each in [tilting, *tilting.descendants] if isinstance(each, CartesianPose)), None)
        step = PourUntilEnough(
            arm=plan_node.arm, pose_when_tilted_by=poses_of(plan_node), result=result, report=self.report, system=self.system,
            linear=None if told is None else told.cruise_linear_velocity, turning=None if told is None else told.cruise_angular_velocity,
        )  # fmt: skip
        plan_node.statechart.replace(node=tilting, replacement=step)


@dataclass(kw_only=True)
class TiltAsFarAsNeeded(ConfigurationTransformation[PouringAction]):
    """
    Says before anything else is worked out that it may be tilted as far as Coraplex does, because the amount decides when to stop.  It is a hair less
    than what Coraplex takes by itself, since others take exactly that for nobody having said anything.
    """

    fill: FillTo

    def is_applicable(self, *, plan_node: PouringAction) -> bool:
        return self.fill.is_applicable(plan_node=plan_node)

    def apply(self, *, plan_node: PouringAction) -> None:
        plan_node.tilt_angle = TILT_AT_MOST - 0.001


def poses_of(pour: PouringAction) -> Callable[[float], np.ndarray]:
    """Where Coraplex would hold the hand at each angle.  It moves aside with the angle, so that the edge stays over the vessel."""
    told = pour.tilt_angle

    def matrices(angle: float) -> list[np.ndarray]:
        try:
            pour.tilt_angle = angle
            return [each.to_coordinate_change().to_np() for each in pour._pour_poses()]
        finally:
            pour.tilt_angle = told

    upright, tilted = (Rotation.from_matrix(each[:3, :3]) for each in matrices(TILT_AT_MOST))
    whole_turn = (upright.inv() * tilted).as_rotvec() / TILT_AT_MOST
    angles = np.linspace(0, TILT_AT_MOST, 100)
    places = np.array([matrices(each)[1][:3, 3] for each in angles])

    def pose(angle: float) -> np.ndarray:
        made = np.eye(4)
        made[:3, :3] = (upright * Rotation.from_rotvec(whole_turn * angle)).as_matrix()
        made[:3, 3] = [np.interp(angle, angles, places[:, axis]) for axis in range(3)]
        return made

    return pose
