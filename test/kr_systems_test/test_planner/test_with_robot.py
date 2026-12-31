from __future__ import annotations

import numpy as np
import pytest
from kr_systems.coordinator.cram.action.left_to_coraplex import StandingToPutDown
from krrood.entity_query_language.factories import literal
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from kr_systems.knowledge_systems.frames.digital_twin import Frames, JamJar
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    CounterTop,
    DiningTable,
    Knife,
    Plate,
    Spoon,
)
from semantic_digital_twin.world_description.geometry import Scale

from kr_systems.planner.execution.backing_off import BackingOff
from kr_systems.planner.execution.carrying_out import CoraplexCarrier, Reacher, TableSetter
from kr_systems.planner.table_setting.goals import BreakfastTable
from kr_systems.planner.plans.planning import Planner, hand_actions
from kr_systems.planner.execution.putting_down import FittingGrasps
from kr_systems.planner.execution.skills import Skill
from kr_systems.planner.execution.statements import LinkedAction

from .carriers import ClumsyCarrier, put_in_hand


def test_robot_brings_a_knife(robot, scene, settings, dining_table):
    goal = BreakfastTable(people=1, table=dining_table)
    (spoon,) = scene.world.get_semantic_annotations_by_type(
        semantic_annotation_type=Spoon
    )
    with scene.world.modify_world():
        scene.world.remove_semantic_annotation(semantic_annotation=spoon)
    report = TableSetter(settings=settings, carrier=CoraplexCarrier(robot=robot)).reach(
        goal=goal
    )
    assert [(str(each.step), each.succeeded) for each in report.done] == [
        ("bring knife to seat 1, right", True)
    ]


def test_what_stays_in_the_hand_goes_to_the_middle(robot, breakfast):
    comparison = breakfast(1)
    step = Planner(comparison=comparison).plan().steps[0]
    carrier = ClumsyCarrier(robot=robot)
    carrier.carry_out(action=step.action, goal=comparison)
    assert carrier.spots == ["seat 1, right", "middle of the table"]


def test_full_hands_carry_nothing(robot, scene, breakfast):
    comparison = breakfast(1)
    step = Planner(comparison=comparison).plan().steps[0]
    for number, arm in enumerate(robot.all_arms):
        other = scene.add_thing(
            name=f"other {number}", annotation_type=Spoon, x=2.5, y=0.1
        )
        put_in_hand(thing=other, arm=arm)
    before = step.action.thing.root.global_transform.to_np()
    CoraplexCarrier(robot=robot).carry_out(action=step.action, goal=comparison)
    assert (step.action.thing.root.global_transform.to_np() == before).all()


def test_a_hand_that_still_holds_something_is_not_pulled_in(robot, scene, breakfast):
    comparison = breakfast(1)
    step = Planner(comparison=comparison).plan().steps[0]
    carrier = CoraplexCarrier(robot=robot)
    errand = carrier.errand(action=step.action, goal=comparison)
    assert carrier._park(errand=errand).arms == robot.all_arms
    left = scene.add_thing(name="left over", annotation_type=JamJar, x=2.5, y=0.1)
    busy, free = robot.all_arms
    put_in_hand(thing=left, arm=busy)
    assert carrier._park(errand=errand).arms == [free]


def test_what_another_hand_holds_is_kept_upright(robot, scene, breakfast):
    comparison = breakfast(1)
    step = Planner(comparison=comparison).plan().steps[0]
    left = scene.add_thing(name="left over", annotation_type=JamJar, x=2.5, y=0.1)
    put_in_hand(thing=left, arm=robot.all_arms[0])
    carrier = CoraplexCarrier(robot=robot)
    errand = carrier.errand(action=step.action, goal=comparison)
    assert left.root.global_transform.to_np()[2, 2] < 0.98
    assert carrier._carry_out(
        executor=carrier._executor(),
        errand=errand,
        steps=[carrier._park(errand=errand)],
    )
    assert left.root.global_transform.to_np()[2, 2] == pytest.approx(1, abs=1e-3)


@pytest.mark.parametrize("kind, radius", [(Plate, 0.11), (JamJar, 0.035)])
def test_wide_and_low_things_are_taken_at_the_rim(pr2, scene, tmp_path, kind, radius):
    dish = scene.add_open_dish(
        name="dish", annotation_type=kind, radius=radius, folder=tmp_path
    )
    grasps = FittingGrasps(
        thing=dish, end_effector=pr2.all_arms[0].end_effector
    ).candidates()
    assert len(grasps) > 0
    for grasp in grasps:
        x, y, _ = grasp.grasp_pose.to_np()[:3, 3]
        assert (x**2 + y**2) ** 0.5 == pytest.approx(radius - 0.002, abs=0.003)


def test_narrow_things_are_taken_as_the_twin_says(pr2, scene):
    knife = scene.add_thing(name="knife", annotation_type=Knife, x=0, y=0)
    grasps = FittingGrasps(
        thing=knife, end_effector=pr2.all_arms[0].end_effector
    ).candidates()
    assert [each.grasp_pose.to_np().tolist() for each in grasps] == [
        each.grasp_pose.to_np().tolist() for each in knife.grasp_candidates()
    ]


@pytest.mark.parametrize("height", [0.12, 0.09])
def test_a_thing_is_held_high_enough_for_the_hand_to_keep_off_the_table(
    pr2, scene, height
):
    jar = scene.add_thing(
        name="jar",
        annotation_type=JamJar,
        x=0,
        y=0,
        scale=Scale(x=0.06, y=0.06, z=height),
    )
    fitting = FittingGrasps(thing=jar, end_effector=pr2.all_arms[0].end_effector)
    bottom, top = jar.root.combined_mesh.bounds[:, 2]
    beside = fitting.by_kind()[0]
    assert beside
    for grasp in beside:
        pose = grasp.grasp_pose.to_np()
        room = fitting._lowest_point(thing_T_grasp=pose) - bottom
        is_at_its_highest = pose[2, 3] == pytest.approx(top - fitting.below_the_top)
        assert room == pytest.approx(fitting.room_to_put_down) or is_at_its_highest
        assert room > fitting.room_to_put_down / 2


@pytest.mark.parametrize("pitch, loses", [(0.0, False), (np.pi / 2, True)])
def test_a_hand_that_points_down_loses_reach(robot, scene, pitch, loses):
    spoon = scene.add_thing(name="spoon to hold", annotation_type=Spoon, x=0, y=0)
    arm = robot.all_arms[0]
    put_in_hand(thing=spoon, arm=arm)
    hand = arm.end_effector.tool_frame
    hand_T_spoon = Pose3Dimensional.from_xyz_rpy(pitch=-pitch).to_np()
    spoon.root.parent_connection.origin = HomogeneousTransformationMatrix3Dimensional(
        hand_T_spoon, reference_frame=hand
    )
    standing = StandingToPutDown(
        target=Pose3Dimensional(reference_frame=robot._world.root),
        arm=arm,
        turn=0,
        standing=None,
        thing=spoon,
    )
    assert (standing._lost_reach() > 0.05) is loses


def test_robot_reaches_a_condition_that_is_no_set_table(robot, scene, settings):
    (spoon,) = scene.world.get_semantic_annotations_by_type(
        semantic_annotation_type=Spoon
    )
    (table,) = scene.world.get_semantic_annotations_by_type(
        semantic_annotation_type=DiningTable
    )
    reacher = Reacher.from_known(
        frames=settings.frames, carrier=CoraplexCarrier(robot=robot)
    )
    there = SupportedBy(supported=literal(spoon).root, supporting=literal(table).root)
    report = reacher.reach_condition(condition=there, world=scene.world)
    assert [(str(each.step), each.succeeded) for each in report.done] == [
        ("bring spoon to dining table", True)
    ]
    assert report.reached_goal
    assert len(report.plans) == 1


def test_robot_clears_the_table(robot, scene):
    """
    The frames say what a cleared table is, and where such a thing is usually kept.
    """
    scene.add_table(
        name="counter", annotation_type=CounterTop, size=(0.5, 1.0), x=-1.0, height=0.8
    )
    counter = scene.world.get_body_by_name(name="counter")
    jam = scene.add_thing(name="jam", annotation_type=JamJar, x=2.3, y=0.0)
    for name, y in (("spoon", 0.2), ("knife", -0.2)):
        body = scene.world.get_body_by_name(name=name)
        body.parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=2.55, y=y, z=0.805, reference_frame=scene.world.root
            )
        )
    reacher = Reacher.from_known(frames=Frames(), carrier=CoraplexCarrier(robot=robot))
    sideboard = scene.world.get_body_by_name(name="sideboard")
    (sideboard,) = [
        each
        for each in scene.world.semantic_annotations
        if getattr(each, "root", None) is sideboard
    ]
    report = reacher.reach_state(
        word="cleared", world=scene.world, fillers={"place": sideboard}
    )
    done = {str(each.step.action): each.succeeded for each in report.done}
    assert done["bring jam to counter"]
    assert SupportedBy(supported=jam.root, supporting=counter)()


def test_solid_thing_is_also_taken_from_above(pr2, scene):
    """
    Beside something low, an arm often gets too close to the table.
    """
    jar = scene.add_thing(name="jar", annotation_type=JamJar, x=0, y=0)
    beside, above = FittingGrasps(
        thing=jar, end_effector=pr2.all_arms[0].end_effector
    ).by_kind()
    assert all(each.grasp_pose.to_np()[2, 0] == pytest.approx(0) for each in beside)
    assert above
    assert all(each.grasp_pose.to_np()[2, 0] < -0.9 for each in above)


@pytest.mark.parametrize("depth, touches", [(0.01, True), (-0.05, False)])
def test_hand_that_was_left_in_something_is_taken_back(robot, scene, depth, touches):
    arm = robot.all_arms[0]
    hand = arm.end_effector.tool_frame.global_transform.to_np()
    direction = hand[:3, :3] @ arm.end_effector.approach_axis.to_np()[:3]
    x, y, z = hand[:3, 3] + (0.06 - depth) * direction
    scene.add_thing(name="in the way", annotation_type=JamJar, x=x, y=y, bottom=z - 0.045)
    backing_off = BackingOff(robot=robot)
    assert backing_off.is_touching(arm=arm) is touches
    CoraplexCarrier(robot=robot)._back_off()
    assert not backing_off.is_touching(arm=arm)


def test_a_pose_is_only_asked_for_when_something_is_put_down(robot, breakfast):
    step = Planner(comparison=breakfast(1)).plan().steps[0]
    carrier = CoraplexCarrier(robot=robot)
    taking, placing = hand_actions(action=step.action)
    put_down = carrier.linked(action=placing)
    assert put_down.suits
    (target, *_) = taking.fillers
    roles = dict.fromkeys(put_down.skill.roles, target)
    instead = Skill(
        frame=taking.frame.name,
        action=put_down.skill.action,
        roles=roles,
        proposed_by="",
    )
    assert not LinkedAction(action=taking, skill=instead).suits
