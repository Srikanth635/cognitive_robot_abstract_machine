"""
What the joints of an arm allow is known before anything is tried.
"""

import numpy as np
import pytest

pytest.importorskip("coraplex")
pytest.importorskip("kr_systems.coordinator.cram")
from kr_systems.coordinator.cram.reaching.reach_before_trying import (  # noqa: E402
    BackOffPastTheHandle,
    HandInsideOfSomething,
    OutOfReach,
    ReachBeforeTrying,
    Stop,
    links_behind_the_hand,
)
from kr_systems.world.world_agent.reach_of_an_arm import ReachOfAnArm  # noqa: E402
from coraplex.plans.executors import (  # noqa: E402
    KinematicallySimulatedPlanExecutor,
)
from coraplex.robot_plans.actions.core.container import OpenAction  # noqa: E402
from cramph.statechart import Statechart  # noqa: E402
from coraplex.robot_plans.actions.base import Action  # noqa: E402
from semantic_digital_twin.collision_checking.collision_rules import (  # noqa: E402
    AvoidCollisionBetweenGroups,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (  # noqa: E402
    Fridge,
)


@pytest.fixture(scope="module")
def kitchen():
    from . import small_scene

    made = small_scene.make(with_floor=True)
    small_scene.pull_arms_in(robot=made.robot)
    return made


@pytest.fixture(scope="module")
def fridge(kitchen) -> Fridge:
    (found,) = kitchen.world.get_semantic_annotations_by_type(
        semantic_annotation_type=Fridge
    )
    return found


def hand_of(*, kitchen, arm) -> np.ndarray:
    """
    :return: Where the digital twin has the hand, seen from the base.
    """
    root_T_world = np.linalg.inv(kitchen.robot.root.global_transform.to_np())
    return root_T_world @ arm.end_effector.tool_frame.global_transform.to_np()


def test_the_joints_are_those_of_the_digital_twin(kitchen):
    for arm in kitchen.robot.all_arms:
        reach = ReachOfAnArm(robot=kitchen.robot, arm=arm)
        hand, _ = reach._hand(positions=reach._beginnings[:1])
        assert np.allclose(hand[0], hand_of(kitchen=kitchen, arm=arm), atol=1e-6)


def test_every_pose_that_the_joints_have_is_reached(kitchen):
    arm = kitchen.robot.all_arms[0]
    reach = ReachOfAnArm(robot=kitchen.robot, arm=arm)
    drawn = np.random.default_rng(7).uniform(
        [each.lower for each in reach._moving[1]],
        [each.upper for each in reach._moving[1]],
        size=(40, len(reach._moving[1])),
    )
    hands, _ = reach._hand(positions=drawn)
    found = [
        reach.along_matrices(goals=[each], stands=np.eye(4))[0].succeeds
        for each in hands
    ]
    assert all(found)


def test_what_is_too_far_away_is_not_reached(kitchen):
    arm = kitchen.robot.all_arms[0]
    goal = hand_of(kitchen=kitchen, arm=arm)
    goal[0, 3] += 3.0
    (attempt,) = ReachOfAnArm(robot=kitchen.robot, arm=arm).along_matrices(
        goals=[goal, goal], stands=np.eye(4)
    )
    assert not attempt.succeeds and attempt.position_error > 1.5


def test_the_links_behind_the_hand_go_where_it_goes(kitchen):
    arm = kitchen.robot.all_arms[0]
    links = links_behind_the_hand(arm=arm, robot=kitchen.robot)
    hand = {*arm.end_effector.bodies_with_collision}
    assert not hand & {*links}
    moving = [each for each in arm.connections if hasattr(each, "dof")]
    tool = arm.end_effector.tool_frame
    before = [_seen_from(tool, each) for each in links]
    positions = [float(each.position) for each in moving]
    try:
        for each in moving:
            limits = each.dof.limits
            if limits.lower.position is not None:
                each.position = (
                    0.3 * limits.lower.position + 0.7 * limits.upper.position
                )
        after = [_seen_from(tool, each) for each in links]
    finally:
        for each, position in zip(moving, positions, strict=True):
            each.position = position
    assert np.allclose(before, after, atol=1e-6)


def _seen_from(tool, body) -> np.ndarray:
    world_T_tool = tool.global_transform.to_np()
    return np.linalg.inv(world_T_tool) @ body.global_transform.to_np()


def opening(*, kitchen, joined: bool, tried: bool):
    """
    :return: Opening the fridge from where the robot stands, written out by Coraplex.
    """
    (fridge,) = kitchen.world.get_semantic_annotations_by_type(
        semantic_annotation_type=Fridge
    )
    handle = fridge.doors[0].handle
    action = OpenAction(
        grasp_candidate=handle.grasp_candidates()[0], arm=kitchen.robot.all_arms[0]
    )
    context = kitchen.context.__class__.with_extensions(
        world=kitchen.world,
        extensions=[each for each in small_extensions(kitchen)],
    )
    executor = KinematicallySimulatedPlanExecutor(context=context)
    look = ReachBeforeTrying()
    if joined:
        look.join(executor=executor)
    if tried:
        look._plans.clear()
    chart = Statechart(context=context)
    chart.add_node(node=action)
    executor.compile(statechart=chart)
    return action


def small_extensions(kitchen):
    from coraplex.plans.context_extensions import RobotAccess, StatementGrounding

    return RobotAccess(robot=kitchen.robot), StatementGrounding(sampling_seed=0)


def test_a_try_is_passed_over_but_the_plan_goes_on(kitchen):
    stood = kitchen.robot.root.global_transform
    connection = kitchen.robot.root.parent_connection
    away = stood.to_np()
    away[0, 3] += 4.0
    connection.origin = type(stood)(data=away, reference_frame=kitchen.world.root)
    try:
        with pytest.raises(OutOfReach):
            opening(kitchen=kitchen, joined=True, tried=True)
        opening(kitchen=kitchen, joined=True, tried=False)
    finally:
        connection.origin = stood


def test_the_hand_backs_off_until_its_fingers_are_past_the_handle(kitchen):
    usual = opening(kitchen=kitchen, joined=False, tried=False)
    further = opening(kitchen=kitchen, joined=True, tried=False)
    assert further.release_clearance >= usual.release_clearance
    assert BackOffPastTheHandle().room > 0


def test_actions_inside_each_other_agree_on_every_distance(kitchen, fridge):
    look, action = (
        ReachBeforeTrying(),
        opening(kitchen=kitchen, joined=False, tried=False),
    )
    nodes = [action, *action.descendants]
    inner = [x for x in nodes if isinstance(x, Action) and x.temporary_collision_rules]
    assert len(inner) > 1
    wrist = links_behind_the_hand(arm=action.arm, robot=kitchen.robot)[0]
    other = fridge.root
    rooms = iter([0.004, 0.02])
    look._close_to_the_wrist = lambda **_: [(wrist, other, next(rooms))]
    look._that_makes_room = lambda *, node: node
    stops = [
        Stop(
            node=each,
            arm=action.arm,
            world_T_hand=np.eye(4),
            world_T_standing=np.eye(4),
        )
        for each in inner[:2]
    ]
    look._make_room(stops=stops, robot=kitchen.robot, is_tried=False)
    added = [
        rule.buffer_zone_distance
        for each in inner[:2]
        for rule in each.temporary_collision_rules
        if isinstance(rule, AvoidCollisionBetweenGroups)
    ]
    assert len(added) == 2 and len(set(added)) == 1


def test_a_hand_inside_of_something_is_seen_where_that_is_by_then(kitchen, fridge):
    door = fridge.doors[0]
    hand = door.root.global_transform.to_np()
    hand[:3, 3] = np.mean(
        door.root.combined_mesh.bounds @ hand[:3, :3].T + hand[:3, 3], axis=0
    )
    away = np.eye(4)
    away[2, 3] = 5.0
    about = {
        "node": None,
        "arm": kitchen.robot.all_arms[0],
        "world_T_hand": hand,
        "world_T_standing": np.eye(4),
    }
    look = ReachBeforeTrying(deepest=0.005)
    others = [x for x in kitchen.world.bodies_with_collision if x is not door.root]
    here, gone = Stop(**about), Stop(**about, moved={door.movable_joint: away})
    with pytest.raises(HandInsideOfSomething):
        look._look_at_the_hand(stop=here, robot=kitchen.robot, taken=[])
    _, inside_of, _ = look._deepest_at(stop=here, robot=kitchen.robot, held=others)
    assert inside_of is door.root
    assert look._deepest_at(stop=gone, robot=kitchen.robot, held=others)[-1] == 0


def test_what_no_way_of_holding_avoids_is_let_pass(kitchen, fridge):
    handle, arm = fridge.doors[0].handle, kitchen.robot.all_arms[0]
    look = ReachBeforeTrying(deepest=0.0)
    stop = Stop(node=None, arm=arm, world_T_hand=np.eye(4), world_T_standing=np.eye(4))
    look._deepest_at = lambda **_: (handle.root, fridge.root, 0.02)
    look._look_at_the_hand(stop=stop, robot=kitchen.robot, taken=[handle])
    with pytest.raises(HandInsideOfSomething):
        look._look_at_the_hand(stop=stop, robot=kitchen.robot, taken=[])
