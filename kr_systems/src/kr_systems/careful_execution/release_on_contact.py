"""
Lets Coraplex open the hand only once the thing touches what it is put on.

The Flanagan system says which contact comes before letting go, and what it means if that contact is late or missing.  It knows nothing of
Coraplex.  This turns its answer into one more step of :class:`PlaceAction`, between setting down and opening the hand:

* If the thing touches something under it, the hand opens at once, as before.
* If it does not, the hand goes straight down, slowly, until it does, but no further than a limit.
* If it still does not, the step fails: the hand stays closed, the thing stays in it, and the report says why.

Nothing in CRAM is changed::

    settled = []
    PlanRewriting(transformations=[OpenOnlyOnContact(report=settled)])
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, field, replace

import krrood.entity_query_language.factories as eql
from coraplex.datastructures.enums import InsertionPosition
from coraplex.plans.plan_transformation import SequentialInsertion
from coraplex.robot_plans.actions.base import Action
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.mixins import (
    HasArmParameter,
    HasGraspableParameter,
    HasVariablePoses,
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
    Pose3Dimensional,
)
from semantic_digital_twin.collision_checking.collision_rules import (
    AvoidCollisionBetweenGroups,
)
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from kr_systems.knowledge_systems.sensorimotor import (
    LettingGo,
    MakesContact,
    Observation,
    SensorimotorEvent,
    SensorimotorSystem,
    compare,
)

LOWER_AT_MOST = 0.03
"""How far the hand goes down beyond the place it was told, in m.  Our own estimate of how wrong the height of a surface may be."""

LOWERING_SPEED = 0.02
"""In m/s.  Our own estimate.  Whoever placed slower than this goes on as slowly."""

TOUCHING = 0.001
"""How close is touching, in m, as in :class:`semantic_digital_twin.reasoning.predicates.InContactWith`."""


@dataclass(kw_only=True)
class Settled:
    """What became of the contact before letting go, for one placing."""

    thing: Body
    world: World
    """Coraplex also tries actions in a copy of the world, and those are reported as well."""
    on: Body | None
    """What it touches, or None if it touched nothing."""
    lowered: float
    """How far the hand went down beyond the place it was told, in m."""
    event: SensorimotorEvent
    """The predicted contact, compared with what happened."""

    @property
    def may_let_go(self) -> bool:
        return self.on is not None

    def __str__(self) -> str:
        thing = self.thing.name.name
        why = f" Most likely {self.event.correction.means}." if self.event.correction else ""
        if self.on is None:
            return f"{thing} is still in the hand: it touched nothing, also {self.lowered * 100:.1f} cm further down.{why}"
        further = f" {self.lowered * 100:.1f} cm further down than it was told.{why}" if self.lowered else "."
        return f"{thing} was let go on {self.on.name.name}{further}"


def contact_before_letting_go(system: SensorimotorSystem, place: PlaceAction) -> SensorimotorEvent | None:
    """The contact that has to be there before the hand lets go, as the Flanagan system predicts it."""
    action = system.expect(type(place).__name__, object=place.graspable.root, hand=place.arm.end_effector.tool_frame)
    letting_go = next((each for each in action.events if isinstance(each, LettingGo)), None)
    if letting_go is None:
        return None
    event = eql.variable(SensorimotorEvent, action.events[: action.events.index(letting_go)])
    found = eql.entity(event).where(event.tracked_object == place.graspable.root, MakesContact(event=event)).tolist()
    return found[-1] if found else None


# The step ----------------------------------------------------------------------------------------


@dataclass(eq=False, repr=False, kw_only=True)
class RestsOnSomething(EndedByOwner, StatechartNode):
    """Observes whether anything that is not part of the robot, or of the thing, touches the thing from below."""

    thing: Body
    robot_bodies: frozenset[Body]
    touches: Body | None = field(default=None, init=False)
    ticks: int = field(default=0, init=False)
    _others: list[Body] = field(default_factory=list, init=False)

    def on_start(self) -> None:
        self.touches, self.ticks = None, 0
        self._others = self.others(self.context.world)

    def others(self, world: World) -> list[Body]:
        """What the thing can be put on: not the robot, and not what is in or on the thing itself."""
        own = {self.thing, *world.get_kinematic_structure_entities_of_branch(root=self.thing)}
        return [each for each in world.bodies_with_collision if each not in own and each not in self.robot_bodies]

    def on_tick(self) -> ObservationStateValue:
        self.ticks += 1
        self.touches = next(
            (each for each in self._others if SupportedBy(supported=self.thing, supporting=each, contact_tolerance=TOUCHING)()), None
        )
        return ObservationStateValue.TRUE if self.touches else ObservationStateValue.FALSE


@dataclass(eq=False, repr=False, kw_only=True)
class GoDownUntilItTouches(
    MovesToolCenterPoint, HasVariablePoses, HasArmParameter, HasGraspableParameter, SucceedsOnObservingTrue, FailsOnObservingFalse, Action
):
    """Succeeds once the held thing rests on something, and fails if it does not within :attr:`at_most`.  It only moves if it has to."""

    predicted: SensorimotorEvent
    report: list[Settled]
    at_most: float = LOWER_AT_MOST
    speed: float = LOWERING_SPEED
    position_threshold: float = 0.001

    contact: RestsOnSomething | None = field(default=None, init=False)
    down: StatechartNode | None = field(default=None, init=False)
    _lowest: Pose3Dimensional | None = field(default=None, init=False)

    @property
    def variable_poses(self) -> list[Pose3Dimensional]:
        return [] if self._lowest is None else [self._lowest]

    def _create_children(self) -> None:
        self._lowest = self.create_variable_pose(name="lowest", reference_frame=self.world.root)
        self.contact = RestsOnSomething(thing=self.graspable.root, robot_bodies=frozenset(self.robot.bodies))
        self.down = self.tool_center_point_goal(target=self._lowest, arm=self.arm, cruise_linear_velocity=self.speed)
        self._add_child_to_statechart(node=self.contact)
        self._add_child_to_statechart(node=self.down)
        self.down.start_condition = self.contact.observes_false

    def build_artifacts(self) -> NodeArtifacts:
        cases = [(self.contact.observes_true, Scalar.const_true()), (self.down.observes_true, Scalar.const_false())]
        return NodeArtifacts(observation=trinary_if_cases(cases=cases, else_result=Scalar.const_trinary_unknown()))

    def _hand(self) -> HomogeneousTransformationMatrix3Dimensional:
        return self.world.compute_forward_kinematics(root=self.world.root, tip=self.arm.end_effector.tool_frame)

    def on_start(self) -> None:
        super().on_start()
        self._let_it_touch_what_is_below()
        hand = self._hand()
        self.set_variable_pose(variable_pose=self._lowest, value=self._moved_down(hand, self.at_most))

    def on_end(self) -> None:
        super().on_end()
        if self.life_cycle_state not in (LifeCycleValue.SUCCEEDED, LifeCycleValue.FAILED):
            return  # something else ended it
        on = self.contact.touches
        lowered, late = 0.0, on is None
        if self.contact.ticks > 1:  # otherwise it touched at once, and everything stays as Coraplex does it
            lowered = max(self._below_where_it_was_told(), 0.0)
            late = late or lowered > self._place.position_threshold  # any less is only how exactly the hand gets to its goal
            if on is not None and lowered:
                self._stay_here(lowered)
        event = self._compared(on, late)
        self.report.append(Settled(thing=self.graspable.root, world=self.world, on=on, lowered=lowered if late else 0.0, event=event))

    def _below_where_it_was_told(self) -> float:
        """How far under the goal of the placing the hand is, in m."""
        later = (each for step in self.right_siblings for each in [step, *step.descendants])
        told = next(each.goal_pose for each in later if isinstance(each, CartesianPose))  # it holds the hand there while it opens
        return float(self._in_world(told).to_np()[2, 3] - self._hand().to_np()[2, 3])

    @property
    def _place(self) -> PlaceAction:
        return next(each for each in self.path if isinstance(each, PlaceAction))

    def _let_it_touch_what_is_below(self) -> None:
        """
        Somebody else may have told the place to keep the thing away from what is around, such as a fragile one.  From here on that does not
        count for what the thing is put on, because it has to touch that.
        """
        place, thing = self._place, self.graspable.root
        below = {
            each for each in self.contact.others(self.world)
            if SupportedBy(supported=thing, supporting=each, contact_tolerance=self.at_most + TOUCHING)()
        }  # fmt: skip
        rules = []
        for rule in place.temporary_collision_rules:
            if isinstance(rule, AvoidCollisionBetweenGroups):
                a, b = rule.body_group_a, rule.body_group_b
                if thing in a and below & set(b):
                    rule = replace(rule, body_group_b=[each for each in b if each not in below])
                elif thing in b and below & set(a):
                    rule = replace(rule, body_group_a=[each for each in a if each not in below])
            rules.append(rule)
        if all(old is new for old, new in zip(place.temporary_collision_rules, rules)):
            return
        manager = self.world.collision_manager
        manager.take_temporary_rules_out_of_force(rules=place.temporary_collision_rules)
        place.temporary_collision_rules = rules
        manager.put_temporary_rules_in_force(rules=rules)

    def _stay_here(self, below: float) -> None:
        """Otherwise the hand would go back to where it was told to be while it opens, and lift the thing again."""
        place = self._place
        for pose in place.variable_poses:
            place.set_variable_pose(variable_pose=pose, value=self._moved_down(self._in_world(pose), below))

    def _in_world(self, pose: Pose3Dimensional) -> HomogeneousTransformationMatrix3Dimensional:
        """What a pose with variables comes to now."""
        now = HomogeneousTransformationMatrix3Dimensional(pose.to_coordinate_change().evaluate(), reference_frame=pose.reference_frame)
        return self.world.transform(spatial_object=now, target_frame=self.world.root)

    def _moved_down(self, pose: HomogeneousTransformationMatrix3Dimensional, by: float) -> Pose3Dimensional:
        moved = pose.to_np().copy()
        moved[2, 3] -= by
        return HomogeneousTransformationMatrix3Dimensional(moved, reference_frame=self.world.root).pose

    def _compared(self, on: Body | None, late: bool) -> SensorimotorEvent:
        """The contact was predicted for when the hand got to its goal, which is 0 here."""
        now = self.contact.ticks * self.context.require_tick_duration() if late else 0.0
        place = SensorimotorSystem().expect(PlaceAction.__name__, object=self.graspable.root, hand=self.arm.end_effector.tool_frame)
        event = place.event_ending(self.predicted.phase)
        seen = [Observation(makes_contact=True, tracked_object=event.tracked_object, with_object=on, at=now)] if on else []
        compare(place, seen, expected_between={event.phase: (0.0, 0.0)}, now=now)
        return event


# The transformation ------------------------------------------------------------------------------


@dataclass(kw_only=True)
class OpenOnlyOnContact(SequentialInsertion[PlaceAction]):
    """Puts :class:`GoDownUntilItTouches` right before the step that opens the hand."""

    report: list[Settled] = field(default_factory=list)
    system: SensorimotorSystem = field(default_factory=SensorimotorSystem)
    at_most: float = LOWER_AT_MOST
    speed: float = LOWERING_SPEED

    @property
    def position(self) -> InsertionPosition:
        return InsertionPosition.BEFORE

    def is_applicable(self, *, plan_node: PlaceAction) -> bool:
        return contact_before_letting_go(self.system, plan_node) is not None

    def anchor(self, *, plan_node: PlaceAction) -> StatechartNode:
        """The step in which the hand opens."""
        opening = plan_node.gripper_goal_type
        return next(step for step in plan_node.nodes if any(isinstance(each, opening) for each in [step, *step.descendants]))

    def nodes_to_insert(self, *, plan_node: PlaceAction) -> list[StatechartNode]:
        placing_speed: typing.Any = plan_node.placing_cruise_linear_velocity
        return [
            GoDownUntilItTouches(
                arm=plan_node.arm,
                graspable=plan_node.graspable,
                predicted=contact_before_letting_go(self.system, plan_node),
                report=self.report,
                at_most=self.at_most,
                speed=self.speed if placing_speed is None else min(self.speed, placing_speed),
            )
        ]
