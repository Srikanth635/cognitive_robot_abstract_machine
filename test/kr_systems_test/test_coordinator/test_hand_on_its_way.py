"""
Where the robot stands depends on everything that an action does with the hand.
"""

import numpy as np
import pytest

pytest.importorskip("coraplex")
pytest.importorskip("kr_systems.coordinator.cram")
from kr_systems.coordinator.cram.reaching.hand_on_its_way import HandOnItsWay  # noqa: E402
from kr_systems.coordinator.cram.action.left_to_coraplex import SampledStanding  # noqa: E402
from kr_systems.world.world_agent.reach_of_an_arm import ReachOfAnArm  # noqa: E402
from coraplex.datastructures.enums import ReachFraction  # noqa: E402
from coraplex.plans.context_extensions import (  # noqa: E402
    RobotAccess,
    StatementGrounding,
)
from coraplex.robot_plans.actions.core.container import (  # noqa: E402
    CloseAction,
    OpenAction,
)
from coraplex.robot_plans.actions.core.pick_up import PickUpAction  # noqa: E402
from cramph.context import StatechartContext  # noqa: E402
from semantic_digital_twin.semantic_annotations.semantic_annotations import (  # noqa: E402
    Fridge,
)

ALL = {OpenAction: "door", CloseAction: "door", PickUpAction: "milk"}


@pytest.fixture(scope="module")
def kitchen():
    from . import small_scene

    made = small_scene.make(with_floor=True)
    small_scene.pull_arms_in(robot=made.robot)
    return made


@pytest.fixture(scope="module")
def door(kitchen):
    (fridge,) = kitchen.world.get_semantic_annotations_by_type(
        semantic_annotation_type=Fridge
    )
    return fridge.doors[0]


@pytest.fixture
def hand(kitchen):
    """
    What makes the hand of an action, whichever it is.
    """
    context = StatechartContext.with_extensions(
        world=kitchen.world,
        extensions=[
            RobotAccess(robot=kitchen.robot),
            StatementGrounding(sampling_seed=0),
        ],
    )
    return lambda action: HandOnItsWay(
        context=context, action=action, grasp_field="grasp_candidate"
    )


def moved(*, kitchen, door, share: float) -> None:
    """
    Opens the door by a share of its way.
    """
    limits = door.movable_joint.dof.limits
    lower, upper = limits.lower.position, limits.upper.position
    door.movable_joint.position = lower + share * (upper - lower)
    kitchen.world.notify_state_change()


def test_many_ways_at_once_give_the_same_answers(kitchen):
    arm = kitchen.robot.all_arms[0]
    reach = ReachOfAnArm(robot=kitchen.robot, arm=arm)
    here = arm.end_effector.tool_frame.global_transform.to_np()
    drawn = np.random.default_rng(3).uniform(-0.7, 0.7, size=(6, 2, 3))
    ways = []
    for each in drawn:
        way = [here.copy(), here.copy()]
        for pose, off in zip(way, each, strict=True):
            pose[:3, 3] += off
        ways.append(way)
    stands = kitchen.robot.root.global_transform.to_np()
    one_by_one = [
        all(x.succeeds for x in reach.along_matrices(goals=way, stands=stands))
        for way in ways
    ]
    assert reach.which_get_along(ways=ways, stands=stands) == one_by_one
    assert reach.which_get_along(ways=[], stands=stands) == []


@pytest.mark.parametrize("action", ALL, ids=lambda each: each.__name__)
def test_every_place_is_one_that_the_joints_allow_it_from(kitchen, door, hand, action):
    thing = door.handle if ALL[action] == "door" else kitchen.milk
    moved(kitchen=kitchen, door=door, share=0.3 if action is CloseAction else 0.0)
    try:
        asked, arm = hand(action), kitchen.robot.all_arms[0]
        grasps = thing.grasp_candidates()
        found = SampledStanding(context=asked.context, amount=4).samples_in_reach(
            body=thing.root,
            arm=arm,
            hand=asked,
            grasps=grasps,
            reach_fraction=ReachFraction.ACCESSING,
        )
        assert found
        reach = ReachOfAnArm(robot=kitchen.robot, arm=arm)
        ways = asked.ways(arm=arm, grasps=grasps)
        for each in found:
            stands = each.pose.to_np()
            assert any(
                reach.which_get_along(
                    ways=[[x.world_T_hand for x in way] for way in ways], stands=stands
                )
            )
    finally:
        moved(kitchen=kitchen, door=door, share=0.0)


def test_the_way_is_looked_up_again_once_something_moved(kitchen, door, hand):
    asked, arm = hand(OpenAction), kitchen.robot.all_arms[0]
    grasps = door.handle.grasp_candidates()
    first = asked.ways(arm=arm, grasps=grasps)
    assert first and asked.ways(arm=arm, grasps=grasps)[0] is first[0]
    moved(kitchen=kitchen, door=door, share=0.5)
    try:
        again = asked.ways(arm=arm, grasps=grasps)
        assert not again or not np.allclose(
            again[0][0].world_T_hand, first[0][0].world_T_hand
        )
    finally:
        moved(kitchen=kitchen, door=door, share=0.0)
