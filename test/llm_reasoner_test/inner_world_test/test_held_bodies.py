"""
What holds a body, and what a held body touches that its hand is not expected to make it
touch, on the cup in the right gripper of the pouring scene's robot.
"""

from __future__ import annotations

import pytest
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import Connection6DoF

from llm_reasoner.inner_world.contact_policy import OnlyTheHoldingHand
from llm_reasoner.inner_world.monitors import SituationMonitor
from llm_reasoner.inner_world.situations import HeldSituation, Situation, TimeSpan
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    RelationDefinition,
)

from ..development_world.pouring_scene import PouringScene, PouringSceneSetup
from .scene_names import BesideTheHeldCupName
from .test_situation_monitor import situations_of


# %% the held cup
def cup_monitor(*, scene: PouringScene, is_hold_expected: bool) -> SituationMonitor:
    """
    :param is_hold_expected: Whether the right gripper is expected to go on holding the
        cup and the cup to touch nothing else.
    :return: A monitor of the cup in the believed world itself.
    """
    hand = scene.robot.right_arm.end_effector
    return SituationMonitor(
        world=scene.world,
        bodies=[scene.cup.root],
        contact_policy=(
            OnlyTheHoldingHand(held=scene.cup.root, hand=hand)
            if is_hold_expected
            else None
        ),
    )


def let_go_of_the_cup(*, scene: PouringScene) -> None:
    """
    Takes the cup out of the gripper and puts it 0.3 m below where it was held, free.
    """
    cup = scene.cup.root
    held_at = cup.global_transform.to_np()
    held_at[2, 3] -= 0.3
    with scene.world.modify_world():
        scene.world.remove_connection(cup.parent_connection)
        scene.world.add_connection(
            Connection6DoF.create_with_dofs(
                world=scene.world, parent=scene.world.root, child=cup
            )
        )
    cup.parent_connection.origin = HomogeneousTransformationMatrix(
        data=held_at, reference_frame=scene.world.root
    )


def held_by_the_right_gripper(
    *, scene: PouringScene, relation: RelationDefinition, span: TimeSpan
) -> HeldSituation:
    """
    :return: The relation between the right gripper and the cup, held over the span.
    """
    return HeldSituation(
        situation=Situation(
            relation=relation,
            individuals=(scene.robot.right_arm.end_effector.id, scene.cup.root.id),
        ),
        span=span,
    )


# %% holding
def test_a_cup_between_both_fingers_is_held(pouring_scene_with_held_cup):
    monitor = cup_monitor(scene=pouring_scene_with_held_cup, is_hold_expected=False)
    monitor.observe(time=0.0)
    monitor.observe(time=1.0)

    assert situations_of(
        monitor=monitor, relation=RelationDefinition.HOLDS, until=1.0
    ) == [
        held_by_the_right_gripper(
            scene=pouring_scene_with_held_cup,
            relation=RelationDefinition.HOLDS,
            span=TimeSpan(start=0.0, end=1.0),
        )
    ]


def test_an_expected_hold_that_ends_is_lost(pouring_scene_with_held_cup):
    """
    The cup let go of is held no longer, and its hold is lost from then on.
    """
    scene = pouring_scene_with_held_cup
    monitor = cup_monitor(scene=scene, is_hold_expected=True)
    monitor.observe(time=0.0)
    let_go_of_the_cup(scene=scene)
    monitor.observe(time=1.0)
    monitor.observe(time=2.0)

    assert situations_of(
        monitor=monitor, relation=RelationDefinition.HOLDS, until=2.0
    ) == [
        held_by_the_right_gripper(
            scene=scene,
            relation=RelationDefinition.HOLDS,
            span=TimeSpan(start=0.0, end=0.0),
        )
    ]
    assert situations_of(
        monitor=monitor, relation=RelationDefinition.HOLD_LOST, until=2.0
    ) == [
        held_by_the_right_gripper(
            scene=scene,
            relation=RelationDefinition.HOLD_LOST,
            span=TimeSpan(start=1.0, end=2.0),
        )
    ]


def test_a_hold_not_expected_is_not_lost_when_it_ends(pouring_scene_with_held_cup):
    monitor = cup_monitor(scene=pouring_scene_with_held_cup, is_hold_expected=False)
    monitor.observe(time=0.0)
    let_go_of_the_cup(scene=pouring_scene_with_held_cup)
    monitor.observe(time=1.0)

    assert (
        situations_of(monitor=monitor, relation=RelationDefinition.HOLD_LOST, until=1.0)
        == []
    )


# %% unexpected contacts
@pytest.fixture
def cup_held_against_the_drawer(pr2_apartment_world: World) -> PouringScene:
    """
    :return: The pouring scene with the robot 0.1 m closer to the kitchen island, and
        the cup in its right gripper, against a drawer's front.
    """
    setup = PouringSceneSetup(robot_x=PouringSceneSetup().robot_x + 0.1)
    scene = setup.build_scene(apartment=pr2_apartment_world)
    setup.take_cup_into_right_gripper(scene=scene)
    return scene


def test_what_a_held_cup_touches_besides_its_hand_is_unexpected(
    cup_held_against_the_drawer,
):
    """
    The drawer the cup touches is touched unexpectedly by the hand holding it, and the
    fingers it touches are not.
    """
    scene = cup_held_against_the_drawer
    monitor = cup_monitor(scene=scene, is_hold_expected=True)
    monitor.observe(time=0.0)

    assert situations_of(
        monitor=monitor, relation=RelationDefinition.UNEXPECTED_CONTACT, until=0.0
    ) == [
        HeldSituation(
            situation=Situation(
                relation=RelationDefinition.UNEXPECTED_CONTACT,
                individuals=(
                    scene.robot.right_arm.end_effector.id,
                    scene.world.get_body_by_name(BesideTheHeldCupName.DRAWER).id,
                ),
            ),
            span=TimeSpan(start=0.0, end=0.0),
        )
    ]


def test_nothing_is_unexpected_without_a_policy(cup_held_against_the_drawer):
    monitor = cup_monitor(scene=cup_held_against_the_drawer, is_hold_expected=False)
    monitor.observe(time=0.0)

    assert (
        situations_of(
            monitor=monitor,
            relation=RelationDefinition.UNEXPECTED_CONTACT,
            until=0.0,
        )
        == []
    )
