"""
Tests of the belief state's relation queries on the pouring scene: each answers exactly
what the semantic digital twin's own predicate says about the world's individuals.
"""

from __future__ import annotations

import pytest
from semantic_digital_twin.reasoning.predicates import InsideOf, SupportedBy
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody, IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Cereal,
    Milk,
    PouringCup,
)
from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.belief_state.relation_queries import RelationQueries
from llm_reasoner.belief_state.world import BeliefState

from ..development_world.pouring_scene import PouringScene


# %% helpers
def relations_of(scene: PouringScene) -> RelationQueries:
    """
    :return: The relation queries of a belief state over the scene's world.
    """
    return BeliefState(world=scene.world).relations


def things_with_collision(scene: PouringScene, kind: type = HasRootBody) -> list:
    """
    :return: The scene's things of the kind whose root body has collision geometry.
    """
    return [
        thing
        for thing in BeliefState(world=scene.world).source.individuals_of(kind=kind)
        if thing.root.has_collision()
    ]


def bodies_with_collision(scene: PouringScene) -> list[Body]:
    """
    :return: The scene's bodies with collision geometry.
    """
    return [body for body in scene.world.bodies if body.has_collision()]


# %% support
class TestSupport:
    def test_the_things_resting_on_a_body_are_those_it_supports(self, pouring_scene):
        counter = pouring_scene.counter
        assert relations_of(pouring_scene).things_resting_on(support=counter) == [
            thing
            for thing in things_with_collision(pouring_scene)
            if SupportedBy(supported=thing.root, supporting=counter)()
        ]

    def test_the_four_objects_rest_on_the_counter(self, pouring_scene):
        resting = relations_of(pouring_scene).things_resting_on(
            support=pouring_scene.counter
        )
        assert resting == pouring_scene.objects

    @pytest.mark.parametrize(
        ("kind", "object_name"),
        [(Milk, "milk"), (Cereal, "cereal"), (PouringCup, "cup"), (Bowl, "bowl")],
    )
    def test_the_things_resting_on_a_body_are_narrowed_to_a_kind(
        self, pouring_scene, kind: type, object_name: str
    ):
        resting = relations_of(pouring_scene).things_resting_on(
            support=pouring_scene.counter, kind=kind
        )
        assert resting == [vars(pouring_scene)[object_name]]

    def test_the_bodies_the_cup_rests_on_are_those_holding_it_up(self, pouring_scene):
        cup_body = pouring_scene.cup.root
        supporting = relations_of(pouring_scene).supporting_bodies(body=cup_body)
        assert supporting == [
            body
            for body in bodies_with_collision(pouring_scene)
            if SupportedBy(supported=cup_body, supporting=body)()
        ]
        assert supporting == [pouring_scene.counter]

    def test_nothing_rests_on_an_object_standing_alone(self, pouring_scene):
        assert (
            relations_of(pouring_scene).things_resting_on(
                support=pouring_scene.cup.root
            )
            == []
        )


# %% containment
class TestContainment:
    def test_the_things_inside_a_body_are_those_inside_of_it(self, pouring_scene):
        counter = pouring_scene.counter
        assert relations_of(pouring_scene).contained_things(container=counter) == [
            thing
            for thing in things_with_collision(pouring_scene)
            if thing.root is not counter and InsideOf(body=thing.root, other=counter)()
        ]

    def test_the_bodies_enclosing_the_cup_are_those_it_lies_inside(self, pouring_scene):
        cup_body = pouring_scene.cup.root
        assert relations_of(pouring_scene).enclosing_bodies(body=cup_body) == [
            body
            for body in bodies_with_collision(pouring_scene)
            if body is not cup_body and InsideOf(body=cup_body, other=body)()
        ]

    def test_an_object_standing_on_the_counter_lies_inside_nothing(self, pouring_scene):
        assert (
            relations_of(pouring_scene).enclosing_bodies(body=pouring_scene.cup.root)
            == []
        )

    def test_a_body_holds_none_of_the_things_it_is_the_root_of(self, pouring_scene):
        assert (
            relations_of(pouring_scene).contained_things(
                container=pouring_scene.bowl.root
            )
            == []
        )


# %% holding
class TestHolding:
    def test_the_robot_holds_no_cup_while_the_cup_stands_on_the_counter(
        self, pouring_scene
    ):
        held = relations_of(pouring_scene).things_held_by_robot(
            robot=pouring_scene.robot, kind=PouringCup
        )
        assert held == []

    def test_the_robot_holds_the_cup_taken_into_its_gripper(
        self, pouring_scene_with_held_cup
    ):
        scene = pouring_scene_with_held_cup
        held = relations_of(scene).things_held_by_robot(
            robot=scene.robot, kind=PouringCup
        )
        assert held == [scene.cup]

    def test_the_robot_holds_nothing_while_nothing_is_mounted_on_its_grippers(
        self, pouring_scene
    ):
        robot = pouring_scene.robot
        mounted = [
            body
            for arm in (robot.left_arm, robot.right_arm)
            for body in arm.end_effector.tool_frame.child_kinematic_structure_entities
        ]
        assert mounted == []
        assert relations_of(pouring_scene).things_held_by_robot(robot=robot) == []

    def test_the_robot_holds_exactly_what_is_mounted_on_one_of_its_grippers(
        self, pouring_scene_with_held_cup
    ):
        scene = pouring_scene_with_held_cup
        held = relations_of(scene).things_held_by_robot(robot=scene.robot)
        assert held == [scene.cup]

    def test_the_gripper_holding_the_cup_is_the_one_it_was_taken_into(
        self, pouring_scene_with_held_cup
    ):
        scene = pouring_scene_with_held_cup
        relations = relations_of(scene)
        held_by_right, held_by_left = (
            relations.things_held_by_gripper(gripper=arm.end_effector, kind=PouringCup)
            for arm in (scene.robot.right_arm, scene.robot.left_arm)
        )
        assert (held_by_right, held_by_left) == ([scene.cup], [])

    def test_a_gripper_holds_what_is_mounted_under_its_tool_frame(
        self, pouring_scene_with_held_cup
    ):
        scene = pouring_scene_with_held_cup
        relations = relations_of(scene)
        for arm in (scene.robot.right_arm, scene.robot.left_arm):
            gripper = arm.end_effector
            mounted = gripper.tool_frame.child_kinematic_structure_entities
            assert relations.things_held_by_gripper(gripper=gripper) == [
                thing
                for thing in things_with_collision(scene, kind=IsGraspable)
                if thing.root in mounted
            ]

    def test_a_thing_near_a_gripper_but_not_mounted_on_it_is_not_held(
        self, pouring_scene
    ):
        left_gripper = pouring_scene.robot.left_arm.end_effector
        held = relations_of(pouring_scene).things_held_by_gripper(gripper=left_gripper)
        assert held == []

    def test_the_cup_taken_into_the_gripper_rests_on_the_counter_no_more(
        self, pouring_scene_with_held_cup
    ):
        scene = pouring_scene_with_held_cup
        resting = relations_of(scene).things_resting_on(
            support=scene.counter, kind=PouringCup
        )
        assert resting == []
