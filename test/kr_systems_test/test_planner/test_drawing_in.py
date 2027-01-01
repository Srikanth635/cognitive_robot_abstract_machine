from __future__ import annotations

import numpy as np
import pytest
from coraplex.robot_plans.actions.core.robot_body import (
    MoveManipulatorAction,
    ParkArmsAction,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from kr_systems.knowledge_systems.frames.digital_twin import JamJar

from kr_systems.planner.execution.carrying_out import CoraplexCarrier
from kr_systems.planner.execution.drawing_in import DrawInArmsAction
from kr_systems.planner.plans.planning import Planner

from .carriers import put_in_hand


def carried_out(*, carrier, step) -> None:
    assert carrier._carry_out(executor=carrier._executor(), steps=[step])


def hand_at(*, robot, arm) -> np.ndarray:
    return robot._world.compute_forward_kinematics(
        root=robot.root, tip=arm.end_effector.tool_frame
    ).to_np()


def test_a_stretched_arm_comes_in_and_tilts_nothing(robot, scene):
    arm, carrier = robot.all_arms[0], CoraplexCarrier(robot=robot)
    carried_out(carrier=carrier, step=ParkArmsAction(arms=robot.all_arms))
    parked = hand_at(robot=robot, arm=arm)[:2, 3]
    out = Pose3Dimensional.from_xyz_rpy(x=0.7, y=0.2, z=0.9, reference_frame=robot.root)
    carried_out(carrier=carrier, step=MoveManipulatorAction(arm=arm, goal_pose=out))
    assert np.linalg.norm(hand_at(robot=robot, arm=arm)[:2, 3] - parked) > 0.2
    jar = scene.add_thing(name="full", annotation_type=JamJar, x=2.5, y=0.1)
    put_in_hand(thing=jar, arm=arm)
    before = jar.root.global_transform.to_np()[2, 2]
    carried_out(carrier=carrier, step=DrawInArmsAction(arms=[arm]))
    assert np.linalg.norm(hand_at(robot=robot, arm=arm)[:2, 3] - parked) < 0.08
    assert jar.root.global_transform.to_np()[2, 2] == pytest.approx(1, abs=2e-3)
    assert before == pytest.approx(1, abs=0.3)


def test_an_arm_that_does_not_get_all_the_way_comes_in_as_far_as_it_can(
    robot, monkeypatch
):
    arm, carrier = robot.all_arms[0], CoraplexCarrier(robot=robot)
    beyond_reach = np.array([-3.0, 0.0, 1.0])
    monkeypatch.setattr(DrawInArmsAction, "_parked", lambda self, *, arm: beyond_reach)
    before = hand_at(robot=robot, arm=arm)[0, 3]
    carried_out(carrier=carrier, step=DrawInArmsAction(arms=[arm]))
    assert hand_at(robot=robot, arm=arm)[0, 3] < before


@pytest.mark.parametrize("keeps_upright", [True, False])
def test_what_must_not_tilt_is_drawn_in_between_the_steps(
    robot, breakfast, keeps_upright
):
    comparison = breakfast(1)
    carrier = CoraplexCarrier(robot=robot)
    step = Planner(comparison=comparison).plan().steps[0]
    errand = carrier.errand(action=step.action, goal=comparison)
    steps = carrier.with_arms_out_of_the_way(
        statements=["take", "put"], errand=errand, keeps_upright=keeps_upright
    )
    between = steps[steps.index("take") + 1]
    assert isinstance(between, DrawInArmsAction if keeps_upright else ParkArmsAction)
    assert isinstance(steps[0], ParkArmsAction)
