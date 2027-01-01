"""
Finds the movement of a Coraplex action that is to bring about each event.  Coraplex does an action in steps: closing the hand, lifting, setting down, opening
the hand, tilting.  Which phase each belongs to follows from the event that ends the phase, whatever the phase is called.
"""

from __future__ import annotations

import typing
from collections.abc import Iterator

import numpy as np
from kr_systems.cram_interface.actions import PickUpAction, PlaceAction, PouringAction
from kr_systems.cram_interface.collisions import RayTracer
from kr_systems.cram_interface.motions import (
    CartesianPose,
    DistanceAlongAxis,
    MoveGripper,
)
from kr_systems.cram_interface.robots import AbstractRobot, GripperState
from kr_systems.cram_interface.statecharts import LifeCycleValue, StatechartNode
from kr_systems.cram_interface.relations import SupportedBy
from kr_systems.cram_interface.world import Body, World
from krrood_spatial_math.spatial_types import Pose3Dimensional

from kr_systems.knowledge_systems.sensorimotor import (
    Action,
    FlowBegins,
    GoalStateReached,
    GraspContact,
    LettingGo,
    LiftOff,
    SensorimotorEvent,
    SurfaceContact,
)


INTO = 0.05
"""How much higher than the place that a thing is brought to its surface may be and still count as below it, in m.  Ours."""


@typing.runtime_checkable
class TellsHowLong(typing.Protocol):
    """A step that somebody put in the place of one of Coraplex, and that can say itself when its event should come."""

    def seconds_until(self) -> float | None: ...


@typing.runtime_checkable
class TellsWhenEnough(typing.Protocol):
    """A step that pours until there is as much in the vessel as wanted.  Nobody else knows how much that is."""

    @property
    def has_enough(self) -> bool: ...


def movements_of(node: PickUpAction | PlaceAction | PouringAction, action: Action) -> dict[str, StatechartNode]:
    """
    The movement for the event of each phase, by the name of the phase.  A phase is left out if there is none.

    A goal state is mostly brought about by the same movement as the contact event before it, such as lifting on after the thing has left the table, or
    going down until the surface carries all of it.  Before the first event it is the movement that takes the held thing over its place.  That a vessel is full
    enough can only be told by a step that knows how much is wanted.
    """
    steps, found, last = list(node.nodes), {}, None
    by_event = _by_event(node, steps)
    for event in action.events:
        if isinstance(event, GoalStateReached):
            step = _for_a_goal_state(node, steps, last, by_event)
        else:
            last = event
            step = _of(event, by_event)
        if step is not None:
            found[event.phase] = step
    return found


def _of(event: SensorimotorEvent, by_event: dict[type[SensorimotorEvent], StatechartNode | None]) -> StatechartNode | None:
    return next((step for kind, step in by_event.items() if isinstance(event, kind)), None)


def _for_a_goal_state(
    node: typing.Any, steps: list[StatechartNode], last: SensorimotorEvent | None, by_event: dict[type[SensorimotorEvent], StatechartNode | None]
) -> StatechartNode | None:
    if last is None:
        return None if isinstance(node, PickUpAction) else steps[0]
    if isinstance(last, FlowBegins):
        return next((each for each in steps if isinstance(each, TellsWhenEnough)), None)
    if isinstance(node, PickUpAction) or isinstance(last, SurfaceContact):
        return _of(last, by_event)
    return None


def is_done(step: StatechartNode, node: StatechartNode) -> bool:
    """
    Whether a movement got to its goal, as the joints of the robot tell.  Others may have put it into a step of their own.  Such a step often ends what is in it
    without calling that a success, so what counts is the step that stands directly in the action.
    """
    while step.parent_node is not None and step.parent_node is not node:
        step = step.parent_node
    return step.life_cycle_state is LifeCycleValue.SUCCEEDED


def is_above(one: Body, other: Body) -> bool:
    """
    Whether the top of a thing is higher than that of another, and it is over it or right beside it.  Coraplex holds a carton beside the mug before it tilts
    it, so that its edge is over the mug once it is tilted.  So a gap up to its own width counts as well.  This is ours.
    """
    (low, high), (its_low, its_high) = _bounds(one), _bounds(other)
    gap = np.maximum(its_low - high, low - its_high)[:2].max()
    return bool(high[2] > its_high[2] and gap <= (high - low)[:2].min())


def carrier_of(thing: Body, *, among: list[Body]) -> Body | None:
    """What a thing rests on, of all that it touches.  None if it is not clear, since a thing can also touch what stands beside it."""
    carriers = [each for each in among if SupportedBy(supported=thing, supporting=each)()]
    return carriers[0] if len(carriers) == 1 else None


def surface_below(thing: Body, *, at: Pose3Dimensional, robot: AbstractRobot) -> Body | None:
    """
    What a held thing would come down on if it was let go at a place, however far down that is.

    :param robot: who holds it, and on whom it cannot be put.
    """
    world = thing._world
    place = world.transform(spatial_object=at, target_frame=world.root).to_np()
    low, high = thing.combined_mesh.copy().apply_transform(place).bounds
    start = np.array([*((low + high) / 2)[:2], low[2] + INTO])
    hits = RayTracer(world=world).ray_test(origin_points=start, target_points=start - [0, 0, 1], multiple_hits=True)
    left_out = {thing, *world.get_kinematic_structure_entities_of_branch(root=thing), *robot.bodies}
    found = [(point[2], body) for point, body in zip(hits.hit_points, hits.bodies, strict=True) if body not in left_out]
    return max(found, key=lambda each: each[0])[1] if found else None


def _bounds(body: Body) -> np.ndarray:
    mesh = body.combined_mesh.copy()
    mesh.apply_transform(body.global_transform.to_np())
    return mesh.bounds


def _by_event(node: PickUpAction | PlaceAction | PouringAction, steps: list[StatechartNode]) -> dict[type[SensorimotorEvent], StatechartNode | None]:
    if isinstance(node, PickUpAction):
        return {GraspContact: _of_the_fingers(steps), LiftOff: _last_to_a_pose(steps)}
    if isinstance(node, PlaceAction):
        goal = node._tool_goals.grasp if node._tool_goals is not None else None
        return {SurfaceContact: _first_to(goal, steps), LettingGo: _of_the_fingers(steps)}
    return {FlowBegins: next((each for each in steps if isinstance(each, TellsHowLong)), None) or _tilting(steps)}


def _tilting(steps: list[StatechartNode]) -> CartesianPose | None:
    """
    The last step to a pose, unless it only takes the hand back upright to where it was before.  That one is not said to end the stream: the vessel can run
    empty while it is still tilted.
    """
    to_a_pose = [each for each in steps if isinstance(each, CartesianPose)]
    first = to_a_pose[0].goal_pose if to_a_pose else None
    return next((each for each in reversed(to_a_pose) if each.goal_pose is not first), None) or next(iter(to_a_pose), None)


def _first_to(goal: typing.Any, steps: list[StatechartNode]) -> CartesianPose | None:
    """Somebody may have put a step of their own before the one of Coraplex, which then finds the hand there already."""
    return next((each for each in _below(steps) if isinstance(each, CartesianPose) and each.goal_pose is goal), None)


def _last_to_a_pose(steps: list[StatechartNode]) -> CartesianPose | None:
    """Somebody may have put the last step of Coraplex into one of their own, such as one that keeps the thing upright meanwhile."""
    *_, last = [None, *(each for each in _below(steps[-1:]) if isinstance(each, CartesianPose))]
    return last


def _of_the_fingers(steps: list[StatechartNode]) -> DistanceAlongAxis | None:
    *_, last = [None, *(each for each in _below(steps) if isinstance(each, DistanceAlongAxis))]
    return last


def _below(steps: list[StatechartNode]) -> Iterator[StatechartNode]:
    for each in steps:
        yield each
        yield from _below(getattr(each, "nodes", None) or [])


def seconds_at_full_speed(step: StatechartNode, world: World) -> float | None:
    """How long a movement that begins now would take if it went at its cruise speed all the way."""
    if isinstance(step, TellsHowLong):
        return step.seconds_until()
    if isinstance(step, DistanceAlongAxis):
        between = _position(world, step.root_link, step.tip_point) - _position(world, step.root_link, step.reference_point)
        way = abs(step.distance - float(between @ step.axis.to_np()[:3]))
        return way / min(float(step.cruise_velocity), _limit_of_the_fingers(step))
    if isinstance(step, CartesianPose):
        return metres_left(step, world) / float(step.cruise_linear_velocity)
    return None


def _limit_of_the_fingers(step: DistanceAlongAxis) -> float:
    """How fast the distance between the fingers can change at most, if their joints were told not to go faster than something."""
    around = step
    while around is not None and not isinstance(around, MoveGripper):
        around = around.parent_node
    if around is None or around.max_joint_velocity is None:
        return float("inf")
    hand = around.two_finger_gripper
    opened, closed = (hand.default_configuration(state_type=each).joint_state for each in (GripperState.OPEN, GripperState.CLOSE))
    angles = dict(closed.items())
    ways = [abs(angle - angles[joint]) for joint, angle in opened.items() if joint in angles]
    apart = abs(hand.separation_at(joint_state=opened) - hand.separation_at(joint_state=closed))
    return float(around.max_joint_velocity) * apart / max(ways, default=0.0) if any(ways) else float("inf")


def metres_left(step: CartesianPose, world: World) -> float:
    """How far the hand still is from where the step takes it."""
    hand = world.compute_forward_kinematics(root=world.root, tip=step.kinematic_chain.tip).to_np()[:3, 3]
    goal = np.asarray(world.transform(spatial_object=step.goal_pose, target_frame=world.root).to_coordinate_change().evaluate())[:3, 3]
    return float(np.linalg.norm(goal - hand))


def _position(world: World, root: typing.Any, point: typing.Any) -> np.ndarray:
    return (world.compute_forward_kinematics(root=root, tip=point.reference_frame).to_np() @ point.to_np())[:3]
