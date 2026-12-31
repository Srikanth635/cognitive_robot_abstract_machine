"""
Lets Coraplex act on what the Flanagan system notices while a thing is set down.

The Flanagan system predicts when the thing touches what it is put on.  This turns a difference into what the hand does:

* It touches **earlier**: the hand stops there, and lets go there.  If that is far above the place it was told, something else is in the way: the
  placing fails and the hand stays closed.
* It is **overdue** while the hand still moves: the hand goes on slowly.
* It is **missing** when the hand is where it was told: as in :mod:`release_on_contact`, the hand stays closed and goes on down slowly.

A warning alone never opens the hand and never stops a placing.  Only a contact, or none, does that.  Nothing in CRAM is changed::

    warned = []
    PlanRewriting(transformations=[HeedTheWarnings(report=warned)])
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from coraplex.plans.plan_transformation import PlanTransformation
from coraplex.robot_plans.actions.base import Action
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.mixins import (
    HasArmParameter,
    HasGraspableParameter,
    MovesToolCenterPoint,
)
from cramph.data_types import LifeCycleValue, ObservationStateValue
from cramph.node import (
    EndedByOwner,
    FailsOnObservingFalse,
    NodeArtifacts,
    StatechartNode,
    SucceedsOnObservingTrue,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from krrood.symbolic_math.symbolic_math import Scalar, trinary_if_cases
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from kr_systems.knowledge_systems.sensorimotor import Action as SensorimotorAction
from kr_systems.knowledge_systems.sensorimotor import (
    Movement,
    Observation,
    Outcome,
    SensorimotorEvent,
    SensorimotorSystem,
    compare,
)
from kr_systems.knowledge_systems.sensorimotor.digital_twin.movements import seconds_at_full_speed

from kr_systems.careful_execution.release_on_contact import (
    LOWER_AT_MOST,
    LOWERING_SPEED,
    OpenOnlyOnContact,
    RestsOnSomething,
    Settled,
    contact_before_letting_go,
)

HIGHER_AT_MOST = 0.05
"""How far above the place it was told a thing may be let go, in m.  Our own estimate."""


@dataclass(kw_only=True)
class GoneDown:
    """What became of the predicted contact while the hand went down to where it was told."""

    thing: Body
    world: World
    """Coraplex also tries actions in a copy of the world, and those are reported as well."""
    event: SensorimotorEvent
    on: Body | None = None
    higher: float = 0.0
    """How far above the place it was told the hand stopped, in m."""
    slowed_down: bool = False
    may_let_go: bool = True

    def __str__(self) -> str:
        thing, slowly = self.thing.name.name, " The hand went on slowly, because the contact was overdue." if self.slowed_down else ""
        if self.on is None:
            return f"{thing} touched nothing on the way down to where it was told.{slowly}"
        if not self.higher:
            return f"{thing} touched {self.on.name.name} where it was told.{slowly}"
        then = "The hand stopped there." if self.may_let_go else "That is too far up to let go, so it is still in the hand."
        return f"{thing} touched {self.on.name.name} {self.higher * 100:.1f} cm above where it was told. {then}{slowly}"


# The step ----------------------------------------------------------------------------------------


@dataclass(eq=False, repr=False, kw_only=True)
class FirstTouch(RestsOnSomething):
    """Observes True once the thing touches something, False if that is too far up, and nothing before."""

    @property
    def _step(self) -> GoDownAsPredicted:
        return next(each for each in self.path if isinstance(each, GoDownAsPredicted))

    def on_tick(self) -> ObservationStateValue:
        if super().on_tick() is not ObservationStateValue.TRUE:
            return ObservationStateValue.UNKNOWN
        return ObservationStateValue.TRUE if self._step.above_where_it_was_told() <= self._step.higher_at_most else ObservationStateValue.FALSE


@dataclass(eq=False, repr=False, kw_only=True)
class IsOverdue(EndedByOwner, StatechartNode):
    """Observes whether the Flanagan system says by now that the contact is missing."""

    touch: FirstTouch

    @property
    def _step(self) -> GoDownAsPredicted:
        return next(each for each in self.path if isinstance(each, GoDownAsPredicted))

    def on_tick(self) -> ObservationStateValue:
        is_missing = self._step.look() is Outcome.MISSING
        return ObservationStateValue.TRUE if is_missing else ObservationStateValue.FALSE


@dataclass(eq=False, repr=False, kw_only=True)
class GoDownAsPredicted(MovesToolCenterPoint, HasArmParameter, HasGraspableParameter, SucceedsOnObservingTrue, FailsOnObservingFalse, Action):
    """Goes down to where the thing is to be put, or until it touches something."""

    place: PlaceAction
    system: SensorimotorSystem
    report: list[GoneDown | Settled]
    speed: float | None
    slow: float
    higher_at_most: float
    position_threshold: float = 0.001  # otherwise it can end just before the contact, and the time of that is never learned

    touch: FirstTouch | None = field(default=None, init=False)
    overdue: IsOverdue | None = field(default=None, init=False)
    down: CartesianPose | None = field(default=None, init=False)
    slowly: CartesianPose | None = field(default=None, init=False)
    _placing: SensorimotorAction | None = field(default=None, init=False)
    _event: SensorimotorEvent | None = field(default=None, init=False)

    def _create_children(self) -> None:
        goal = self.place._tool_goals.grasp
        self.touch = FirstTouch(thing=self.graspable.root, robot_bodies=frozenset(self.robot.bodies))
        self.overdue = IsOverdue(touch=self.touch)
        self.down = self.tool_center_point_goal(target=goal, arm=self.arm, cruise_linear_velocity=self.speed)
        self.slowly = self.tool_center_point_goal(target=goal, arm=self.arm, cruise_linear_velocity=self.slow)
        for each in (self.touch, self.overdue, self.down, self.slowly):
            self._add_child_to_statechart(node=each)
        self.down.interrupt_condition = self.overdue.observes_true
        self.slowly.start_condition = self.overdue.observes_true

    def build_artifacts(self) -> NodeArtifacts:
        cases = [
            (self.touch.observes_true, Scalar.const_true()),
            (self.touch.observes_false, Scalar.const_false()),
            (self.down.observes_true, Scalar.const_true()),
            (self.slowly.observes_true, Scalar.const_true()),
        ]
        return NodeArtifacts(observation=trinary_if_cases(cases=cases, else_result=Scalar.const_trinary_unknown()))

    def on_start(self) -> None:
        super().on_start()
        thing = self.graspable
        self._placing = self.system.expect(
            PlaceAction.__name__, object=thing.root, hand=self.arm.end_effector.tool_frame, kind=type(thing).__name__
        )
        contact = contact_before_letting_go(self.system, self.place)
        self._event = self._placing.event_ending(contact.phase)
        self._event.movement = Movement(begins=0.0, takes=seconds_at_full_speed(self.down, self.world))

    def look(self) -> Outcome:
        """What the Flanagan system says by now."""
        now, on = self.touch.ticks * self.context.require_tick_duration(), self.touch.touches
        seen = [Observation(makes_contact=True, tracked_object=self.graspable.root, with_object=on, at=now)] if on else []
        compare(self._placing, seen, now=now)
        return self._event.outcome

    def on_end(self) -> None:
        super().on_end()
        if self.life_cycle_state not in (LifeCycleValue.SUCCEEDED, LifeCycleValue.FAILED):
            return  # something else ended it
        self.look()
        higher = self.above_where_it_was_told()
        is_higher = self.touch.touches is not None and higher > self.place.position_threshold  # less is only how exactly the hand gets there
        may_let_go = self.life_cycle_state is LifeCycleValue.SUCCEEDED
        self._event.movement.left = max(higher, 0.0) if self.touch.touches is not None else None  # so that a wrong height is not learned as a wrong time
        if is_higher and may_let_go:
            self._stay_here(higher)
        self.system.learn_from(self._placing)
        self.report.append(
            GoneDown(
                thing=self.graspable.root, world=self.world, event=self._event, on=self.touch.touches, higher=higher if is_higher else 0.0,
                slowed_down=self.slowly.life_cycle_state is not LifeCycleValue.NOT_STARTED, may_let_go=may_let_go,
            )
        )  # fmt: skip

    def above_where_it_was_told(self) -> float:
        hand = self.world.compute_forward_kinematics_np(root=self.world.root, tip=self.arm.end_effector.tool_frame)
        return float(hand[2, 3] - self._in_world(self.place._tool_goals.grasp)[2, 3])

    def _stay_here(self, higher: float) -> None:
        """Otherwise the hand would still go to where it was told, and press the thing into what is there."""
        for pose in self.place.variable_poses:
            moved = self._in_world(pose)
            moved[2, 3] += higher
            self.place.set_variable_pose(
                variable_pose=pose, value=HomogeneousTransformationMatrix3Dimensional(moved, reference_frame=self.world.root).pose
            )

    def _in_world(self, pose) -> np.ndarray:
        now = HomogeneousTransformationMatrix3Dimensional(pose.to_coordinate_change().evaluate(), reference_frame=pose.reference_frame)
        return self.world.transform(spatial_object=now, target_frame=self.world.root).to_np().copy()


# The transformation ------------------------------------------------------------------------------


@dataclass(kw_only=True)
class HeedTheWarnings(PlanTransformation[PlaceAction]):
    """
    Puts :class:`GoDownAsPredicted` before the step that sets the thing down, and what :class:`OpenOnlyOnContact` does after it, so that one is not
    needed as well.
    """

    report: list[GoneDown | Settled] = field(default_factory=list)
    system: SensorimotorSystem = field(default_factory=SensorimotorSystem)
    """With a file for what is remembered it predicts the moment also in the next program."""
    lower_at_most: float = LOWER_AT_MOST
    higher_at_most: float = HIGHER_AT_MOST
    slow: float = LOWERING_SPEED
    speed: float | None = None
    """How fast to go down as long as nothing is overdue, in m/s, or None for what the placing was told.  The slower, the sooner it stops on a contact."""

    def is_applicable(self, *, plan_node: PlaceAction) -> bool:
        return contact_before_letting_go(self.system, plan_node) is not None

    def apply(self, *, plan_node: PlaceAction) -> None:
        setting_down = next(each for each in plan_node.nodes if isinstance(each, CartesianPose) and each.goal_pose is plan_node._tool_goals.grasp)
        speed = min((each for each in (self.speed, plan_node.placing_cruise_linear_velocity) if each is not None), default=None)
        step = GoDownAsPredicted(
            arm=plan_node.arm, graspable=plan_node.graspable, place=plan_node, system=self.system, report=self.report, speed=speed,
            slow=self.slow if speed is None else min(self.slow, speed), higher_at_most=self.higher_at_most,
        )  # fmt: skip
        OpenOnlyOnContact(report=self.report, system=self.system, at_most=self.lower_at_most, speed=self.slow).apply(plan_node=plan_node)
        plan_node.insert_before(reference=setting_down, node=step)
