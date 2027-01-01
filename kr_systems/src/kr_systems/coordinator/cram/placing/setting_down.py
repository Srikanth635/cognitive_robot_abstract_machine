"""
Goes on setting a thing down until it stands, and opens the hand only then.

In here is only when to stop and how far to go on. Coraplex says where the thing goes,
Giskard moves the hand down from there, and once the thing stands, Coraplex works out
anew from where it stands how the hand lets go of it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from kr_systems.cram_interface.actions import (
    Action,
    HasArmParameter,
    MovesToolCenterPoint,
    PlaceAction,
)
from kr_systems.cram_interface.motions import (
    CartesianPose,
    DistanceAlongAxis,
    HoldOrientation,
    MotionStatechartNode,
)
from kr_systems.cram_interface.plans import PlanRewriting, PlanTransformation
from kr_systems.cram_interface.robots import AbstractRobot
from kr_systems.cram_interface.statecharts import (
    EndedByOwner,
    FailsOnObservingFalse,
    LifeCycleValue,
    NodeArtifacts,
    ObservationStateValue,
    StatechartContext,
    StatechartNode,
    SucceedsOnObservingTrue,
)
from kr_systems.cram_interface.world import Body, KinematicChain, World
from krrood.entity_query_language.factories import entity, not_, variable
from krrood.symbolic_math.symbolic_math import Scalar, trinary_if_cases
from krrood_spatial_math.spatial_types import (
    Point3Dimensional,
    Pose3Dimensional,
    Vector3Dimensional,
)
from kr_systems.careful_execution.release_on_contact import contact_before_letting_go
from kr_systems.knowledge_systems.sensorimotor import Action as ExpectedAction
from kr_systems.knowledge_systems.sensorimotor import (
    Movement,
    Observation,
    SensorimotorEvent,
    compare,
)
from kr_systems.knowledge_systems.sensorimotor.digital_twin import SensorimotorSystem
from kr_systems.knowledge_systems.sensorimotor.digital_twin.movements import metres_left, seconds_at_full_speed
from typing_extensions import Any

from kr_systems.coordinator.cram.placing.touching import SeenInTheTwin, SenseOfTouch


@dataclass(kw_only=True)
class SetDown:
    """
    What became of setting something down.
    """

    thing: Body
    """
    What was set down.
    """

    told: Pose3Dimensional
    """
    Where it was to be put.
    """

    world: World
    """
    Where that was, which can be the copy in which Coraplex tries things out.
    """

    on: Body | None
    """
    What it stands on, if anything.
    """

    may_let_go: bool
    """
    Whether the hand may open, which it may not if the thing stands far above where it
    was to be set down.
    """

    event: SensorimotorEvent
    """
    The contact that was predicted, compared with what happened.
    """

    def is_about(self, *, place: Pose3Dimensional) -> bool:
        """
        :return: Whether it was to be put there, however it was turned.
        """
        there, told = place.to_np()[:3, 3], self.told.to_np()[:3, 3]
        is_same_frame = place.reference_frame.name == self.told.reference_frame.name
        return is_same_frame and np.allclose(there, told, atol=1e-6)

    def __str__(self) -> str:
        """
        :return: What happened, in words.
        """
        thing, correction = self.thing.name.name, self.event.correction
        why = f" Most likely {correction.means}." if correction else ""
        if self.on is None:
            return (
                f"{thing} is still in the hand: where it was to be set down, it stands "
                f"on nothing.{why}"
            )
        on = self.on.name.name
        if not self.may_let_go:
            return f"{thing} is still in the hand: {on} is far too high for it.{why}"
        return f"{thing} stands on {on}, so the hand may open.{why}"


# %% what is watched


@dataclass(eq=False, repr=False, kw_only=True)
class StandsOnSomething(EndedByOwner, StatechartNode):
    """
    Observes true once a thing stands on something, and false if that is too high up.
    """

    thing: Body
    """
    What is set down.
    """

    robot: AbstractRobot
    """
    Who sets it down, and on whom it cannot stand.
    """

    touch: SenseOfTouch
    """
    What tells whether it stands.
    """

    setting_down: CartesianPose
    """
    The movement to where Coraplex sets it down.
    """

    higher_at_most: float
    """
    How far above there it may stand, in m.
    """

    on: Body | None = field(default=None, init=False)
    """
    What it stands on, if anything.
    """

    seconds: float = field(default=0.0, init=False)
    """
    For how long it has been watched.
    """

    arrived_after: float | None = field(default=None, init=False)
    """
    When the hand was where Coraplex sets it down, in s, if it ever was.
    """

    _others: list[Body] = field(default_factory=list, init=False)
    """
    What it could stand on.
    """

    def on_start(self) -> None:
        """
        Asks what it can stand on, which is neither the robot nor what is in or on the
        thing itself.
        """
        self.on = self.arrived_after = None
        self.seconds = 0.0
        world = self.context.world
        own = world.get_kinematic_structure_entities_of_branch(root=self.thing)
        left_out = {self.thing, *own, *self.robot.bodies}
        self._others = [
            each for each in world.bodies_with_collision if each not in left_out
        ]

    def on_tick(self) -> ObservationStateValue:
        """
        :return: Whether it stands, and nothing as long as it does not.
        """
        self.seconds += self.context.require_tick_duration()
        self.on = self.touch.find_support(thing=self.thing, others=self._others)
        has_arrived = self.setting_down.life_cycle_state is LifeCycleValue.SUCCEEDED
        if has_arrived and self.arrived_after is None:
            self.arrived_after = self.seconds
        if self.on is None:
            return ObservationStateValue.UNKNOWN
        if self.metres_above > self.higher_at_most:
            return ObservationStateValue.FALSE
        return ObservationStateValue.TRUE

    @property
    def metres_above(self) -> float:
        """
        How far the hand still is from where Coraplex sets the thing down, in m, which
        is nothing once it was there.
        """
        if self.arrived_after is not None:
            return 0.0
        return metres_left(self.setting_down, self.context.world)


# %% the step


@dataclass(eq=False, repr=False, kw_only=True)
class SetDownUntilItStands(
    MovesToolCenterPoint,
    HasArmParameter,
    SucceedsOnObservingTrue,
    FailsOnObservingFalse,
    Action,
):
    """
    Sets a thing down where Coraplex says, stops as soon as it stands, and goes on
    straight down if it does not stand there yet.
    """

    place: PlaceAction
    """
    The action that puts it down.
    """

    told: Pose3Dimensional
    """
    Where Coraplex holds the hand once the thing is set down.
    """

    speed: float
    """
    How fast the hand gets there, in m/s.
    """

    report: list[Any]
    """
    Where it is put down what became of it.
    """

    system: SensorimotorSystem
    """
    Who predicted the contact, and learns from when it came.
    """

    touch: SenseOfTouch
    """
    What tells whether it stands.
    """

    is_simulation: bool
    """
    Whether nothing real is touched.
    """

    further_at_most: float
    """
    How much lower than believed a surface may be, in m.
    """

    higher_at_most: float
    """
    How much higher than believed a surface may be, in m.
    """

    feeling_speed: float
    """
    How fast the hand goes on once the thing should stand already, in m/s.
    """

    lowering_threshold: float = 0.001
    """
    How exactly the hand goes on as far as it may, in m.
    """

    stands: StandsOnSomething | None = field(default=None, init=False)
    """
    What sees that the thing stands.
    """

    there: CartesianPose | None = field(default=None, init=False)
    """
    The movement to where Coraplex says.
    """

    down: DistanceAlongAxis | None = field(default=None, init=False)
    """
    The movement of Giskard that goes on down.
    """

    _placing: ExpectedAction | None = field(default=None, init=False)
    """
    What the Flanagan system expects of the placing.
    """

    @property
    def thing(self) -> Body:
        """
        What is set down.
        """
        return self.place.graspable.root

    def _create_children(self) -> None:
        self.there = self.tool_center_point_goal(
            target=self.told, arm=self.arm, cruise_linear_velocity=self.speed
        )
        self.stands = StandsOnSomething(
            thing=self.thing,
            robot=self.robot,
            touch=self.touch,
            setting_down=self.there,
            higher_at_most=self.higher_at_most,
        )
        going_on = self._go_on_down()
        for each in (self.stands, self.there, *going_on):
            self._add_child_to_statechart(node=each)
        self._succeed_at_its_goal(child=self.there)
        for each in going_on:
            each.start_condition = self.there.is_succeeded

    def _go_on_down(self) -> list[MotionStatechartNode]:
        """
        :return: The tasks of Giskard that move the hand down from where Coraplex holds
            it, and in no other direction.
        """
        root, tool = self.controlled_root, self.arm.end_effector.tool_frame
        x, y, z = (
            DistanceAlongAxis(
                name=f"{self.name}/{axis}",
                root_link=self.world.root,
                tip_point=Point3Dimensional(reference_frame=tool),
                reference_point=self.told.position,
                axis=direction,
                distance=distance,
                cruise_velocity=self.feeling_speed,
                threshold=self.lowering_threshold,
            )
            for axis, direction, distance in (
                ("x", Vector3Dimensional.X(reference_frame=self.world.root), 0.0),
                ("y", Vector3Dimensional.Y(reference_frame=self.world.root), 0.0),
                (
                    "down",
                    Vector3Dimensional.Z(reference_frame=self.world.root),
                    -self.further_at_most,
                ),
            )
        )
        self.down = z
        turned = HoldOrientation(kinematic_chain=KinematicChain(root=root, tip=tool))
        return [x, y, z, turned, *self.keep_base_still()]

    def build_artifacts(self) -> NodeArtifacts:
        """
        :return: That it is done once the thing stands, and that it failed if it does
            not although the hand went on as far as it may, or stands far too high.
        """
        return NodeArtifacts(
            observation=trinary_if_cases(
                cases=[
                    (self.stands.observes_true, Scalar.const_true()),
                    (self.stands.observes_false, Scalar.const_false()),
                    (self.down.observes_true, Scalar.const_false()),
                ],
                else_result=Scalar.const_trinary_unknown(),
            )
        )

    def on_start(self) -> None:
        """
        Has the contact predicted.
        """
        super().on_start()
        self._placing = self.system.expect(
            PlaceAction.__name__,
            object=self.thing,
            hand=self.arm.end_effector.tool_frame,
            kind=type(self.place.graspable).__name__,
        )
        takes = seconds_at_full_speed(self.there, self.context.world)
        self._contact.movement = Movement(begins=0.0, takes=takes)

    @property
    def _contact(self) -> SensorimotorEvent:
        """
        The predicted contact.
        """
        contact = contact_before_letting_go(self.system, self.place)
        return self._placing.event_ending(contact.phase)

    def on_end(self) -> None:
        """
        Compares what was predicted with what happened, reports it, and lets Coraplex
        know where the thing stands.
        """
        super().on_end()
        has_ended_itself = self.life_cycle_state in (
            LifeCycleValue.SUCCEEDED,
            LifeCycleValue.FAILED,
        )
        if not has_ended_itself:
            return
        contact, on, told = self._contact, self.stands.on, self.place.goal_pose
        contact.movement.ends = self.stands.arrived_after
        contact.movement.left = self.stands.metres_above
        self._compare(on=on)
        may_let_go = self.life_cycle_state is LifeCycleValue.SUCCEEDED
        if may_let_go:
            self._have_the_rest_worked_out_anew()
        self.report.append(
            SetDown(
                thing=self.thing,
                told=told,
                world=self.context.world,
                on=on,
                may_let_go=may_let_go,
                event=contact,
            )
        )

    def _have_the_rest_worked_out_anew(self) -> None:
        """
        Coraplex measures the grasp whenever a place starts, and from there works out
        where the hand opens and how it leaves.
        """
        self.place.goal_pose = self.thing.global_transform.pose
        self.place.on_start()

    def _compare(self, *, on: Body | None) -> None:
        """
        :param on: What the thing stands on.
        """
        seconds, seen = self.stands.seconds, []
        if on is not None:
            seen.append(
                Observation(
                    makes_contact=True,
                    tracked_object=self.thing,
                    with_object=on,
                    at=seconds,
                )
            )
        compare(
            self._placing,
            seen,
            now=seconds,
            expected_between=self._expected_between(),
            is_simulation=self.is_simulation,
        )
        self.system.learn_from(self._placing)

    def _expected_between(self) -> dict[str, tuple[float, float]]:
        """
        :return: When the contact was expected if the hand has not got there yet, any
            time if it is there, and otherwise what the Flanagan system expects.
        """
        phase = self._contact.phase
        if metres_left(self.there, self.context.world) <= self.position_threshold:
            return {phase: (0.0, float("inf"))}
        if self.stands.arrived_after is not None:
            return {}
        still_takes = seconds_at_full_speed(self.there, self.context.world)
        return {phase: (self.stands.seconds + still_takes, float("inf"))}


# %% putting it into a plan


@dataclass(kw_only=True)
class OpenOnlyIfItStands(PlanTransformation[PlaceAction]):
    """
    Has the step in which Coraplex sets a thing down end when it stands, and not at its
    pose, so that the hand stays closed if it never does.
    """

    report: list[Any] = field(default_factory=list)
    """
    Where it is put down what became of it.
    """

    system: SensorimotorSystem = field(default_factory=SensorimotorSystem)
    """
    Who predicts the contact.
    """

    touch: SenseOfTouch = field(default_factory=SeenInTheTwin)
    """
    What tells whether the thing stands.
    """

    is_simulation: bool = True
    """
    Whether nothing real is touched. Whoever moves a real robot has to say so.
    """

    further_at_most: float = 0.03
    """
    How much lower than believed a surface may be, in m.
    """

    higher_at_most: float = 0.05
    """
    How much higher than believed a surface may be, in m.
    """

    feeling_speed: float = 0.02
    """
    How fast the hand goes on at most once the thing should stand already, in m/s.
    """

    def is_applicable(self, *, plan_node: PlaceAction) -> bool:
        return contact_before_letting_go(self.system, plan_node) is not None

    def apply(self, *, plan_node: PlaceAction) -> None:
        _, setting_down, *_ = plan_node.nodes
        speed = setting_down.cruise_linear_velocity
        step = SetDownUntilItStands(
            arm=plan_node.arm,
            place=plan_node,
            told=setting_down.goal_pose,
            speed=speed,
            report=self.report,
            system=self.system,
            touch=self.touch,
            is_simulation=self.is_simulation,
            further_at_most=self.further_at_most,
            higher_at_most=self.higher_at_most,
            feeling_speed=min(self.feeling_speed, speed),
        )
        plan_node.statechart.replace(node=setting_down, replacement=step)


# %% not trying the same again


def was_in_vain(*, place: Pose3Dimensional, context: StatechartContext) -> bool:
    """
    :param context: What knows the plan.
    :return: Whether a thing did not stand there before, which does not change with
        where the robot stands.
    """
    rewriting = context.get_extension(extension_type=PlanRewriting)
    if rewriting is None:
        return False
    reports = [
        each
        for transformation in rewriting.transformations
        if isinstance(transformation, OpenOnlyIfItStands)
        for each in transformation.report
    ]
    became = variable(SetDown, domain=reports)
    was_there = became.is_about(place=place)
    return bool(
        entity(became).where(not_(became.may_let_go), was_there).limit(n=1).tolist()
    )
