"""
Goals in EQL that are carried out, and the plans that are written down on the way.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from krrood.entity_query_language.factories import literal
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Cloth,
    Cup,
    Door,
    MilkCarton,
    Orange,
    SideTable,
)
from kr_systems.world.world_agent import IsOpen

from kr_systems.planner.execution.carrying_out import CoraplexCarrier, Reacher, Report
from kr_systems.planner.goals.needs import IsNoted

from .carriers import InstantCarrier


class LinkingCarrier(InstantCarrier):
    """
    Puts things where they should go at once, and knows the links to CRAM.
    """

    def linked(self, *, action):
        return self.robot.linked(action=action)

    def cannot_do(self, *, action) -> bool:
        return self.linked(action=action) is None


def only(world, kind):
    """
    :return: The one thing of a kind.
    """
    (found,) = world.get_semantic_annotations_by_type(semantic_annotation_type=kind)
    return found


@pytest.fixture
def carrier(pr2) -> LinkingCarrier:
    carrier = LinkingCarrier()
    carrier.robot = CoraplexCarrier(robot=pr2)
    return carrier


@pytest.fixture
def reach(scene, settings) -> Callable[..., Report]:
    """
    Reaches a condition.
    """

    def reach_with(condition, carrier) -> Report:
        reacher = Reacher.from_known(frames=settings.frames, carrier=carrier)
        return reacher.reach_condition(condition=condition, world=scene.world)

    return reach_with


@pytest.fixture
def milk_in_fridge(scene) -> MilkCarton:
    """
    Milk in a shut fridge.
    """
    return scene.put_into(
        fridge=scene.add_fridge(), name="milk", annotation_type=MilkCarton
    )


def test_milk_is_brought_to_the_small_table(scene, reach, carrier, milk_in_fridge):
    table = only(scene.world, SideTable)
    there = SupportedBy(
        supported=literal(milk_in_fridge).root, supporting=literal(table).root
    )
    report = reach(there, carrier)
    assert report.reached_goal
    assert carrier.asked == [
        "open fridge_door",
        "bring milk to nightstand",
        "close fridge_door",
    ]
    (first,) = report.plans
    assert str(first).splitlines() == [
        "# Plan 1",
        "plan = Sequence(nodes=[",
        "    ParkArmsAction(arms=robot.all_arms),",
        "    MoveTorsoAction(torso_state=TorsoState.HIGH),",
        "",
        "    # 1. open fridge_door, to take milk",
        "    a(MoveAndOpenAction)(",
        "        open_container=a(OpenAction)(",
        "            grasp_candidate=a(GraspCandidate)("
        "graspable=fridge_handle, grasp_pose=...),",
        "            arm=...,",
        "        ),",
        "    ),",
        "    ParkArmsAction(arms=robot.all_arms),",
        "",
        "    # 2. bring milk to nightstand",
        "    a(MoveAndPickUpAction)(",
        "        pick_up=a(PickUpAction)(",
        "            grasp_candidate=a(GraspCandidate)("
        "graspable=milk, grasp_pose=...),",
        "            arm=...,",
        "        ),",
        "    ),",
        "    ParkArmsAction(arms=robot.all_arms),",
        "    a(MoveAndPlaceAction)(",
        "        place=a(PlaceAction)(",
        "            goal_pose=variable("
        "Pose3Dimensional, domain=free_poses(milk, at=nightstand)),",
        "            graspable=milk,",
        "            arm=...,",
        "        ),",
        "    ),",
        "    ParkArmsAction(arms=robot.all_arms),",
        "",
        "    # 3. close fridge_door",
        "    a(CloseAction)(",
        "        grasp_candidate=a(GraspCandidate)("
        "graspable=fridge_handle, grasp_pose=...),",
        "        arm=...,",
        "    ),",
        "    ParkArmsAction(arms=robot.all_arms),",
        "])",
    ]


def test_plan_that_changes_is_written_down_again(scene, reach, carrier, milk_in_fridge):
    door = only(scene.world, Door)
    carrier.stuck.append(door)
    table = only(scene.world, SideTable)
    there = SupportedBy(
        supported=literal(milk_in_fridge).root, supporting=literal(table).root
    )
    report = reach(there, carrier)
    assert not report.reached_goal
    first, second = report.plans
    assert second.after == "open fridge_door, to take milk"
    assert not second.succeeded
    assert second.added == ()
    assert second.dropped == (
        "open fridge_door, to take milk",
        "bring milk to nightstand",
        "close fridge_door",
    )


def test_door_that_is_to_be_open_stays_open(scene, reach, carrier, milk_in_fridge):
    door = only(scene.world, Door)
    report = reach(IsOpen(part=literal(door)), carrier)
    assert report.reached_goal
    assert carrier.asked == ["open fridge_door"]


def test_missing_skill_is_named(scene, reach, carrier):
    cloth = scene.add_thing(name="cloth", annotation_type=Cloth, x=0, y=0, bottom=0.7)
    report = reach(IsNoted(thing=literal(cloth), name="folded"), carrier)
    assert not report.reached_goal
    assert "Folding" in [each.frame.name for each in report.missing_skills]
    assert "# CRAM has no action for Folding" in str(report.plans[0])
    assert report.plans[-1].written.steps == ()
    assert carrier.asked == []


def test_what_nobody_can_see_is_done_once(scene, pr2, reach):
    cup = scene.add_thing(name="cup", annotation_type=Cup, x=0, y=0, bottom=0.7)
    scene.add_thing(name="cloth", annotation_type=Cloth, x=0, y=0.4, bottom=0.7)
    carrier = InstantCarrier()
    report = reach(IsNoted(thing=literal(cup), name="washed"), carrier)
    assert report.reached_goal
    assert carrier.asked[-1] == "wiping clean cup with cloth"
    assert len(carrier.asked) == len(set(carrier.asked))


def test_nothing_is_begun_that_cannot_be_finished(scene, reach, carrier):
    orange = scene.add_thing(
        name="orange", annotation_type=Orange, x=0, y=0, bottom=0.7
    )
    report = reach(IsNoted(thing=literal(orange), name="squeezed"), carrier)
    assert "Squeezing" in [each.frame.name for each in report.missing_skills]
    assert carrier.asked == []
