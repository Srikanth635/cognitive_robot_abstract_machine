"""
Tests of the pouring scene the belief state is developed on: what it holds and where its
objects stand.
"""

from __future__ import annotations

import pytest
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Cereal,
    Milk,
    PouringCup,
)
from semantic_digital_twin.world import World

from .pouring_scene import ApartmentBodyName, PouringScene, PouringSceneSetup


# %% what the scene holds
def test_the_scene_holds_the_robot_and_the_four_objects_on_the_counter(
    pouring_scene: PouringScene,
):
    assert isinstance(pouring_scene.robot, PR2)
    assert [type(scene_object) for scene_object in pouring_scene.objects] == [
        Milk,
        Cereal,
        PouringCup,
        Bowl,
    ]


def test_every_object_is_annotated_in_the_scenes_world(pouring_scene: PouringScene):
    for scene_object in pouring_scene.objects:
        annotations = pouring_scene.world.get_semantic_annotations_by_type(
            type(scene_object)
        )
        assert [
            annotation
            for annotation in annotations
            if annotation.root is scene_object.root
        ] == [scene_object]


def test_the_cup_weighs_what_the_setup_states(pouring_scene: PouringScene):
    assert pouring_scene.cup.root.inertial.mass == PouringSceneSetup().cup_mass


# %% where the objects stand
@pytest.mark.parametrize("object_name", ["milk", "cereal", "cup", "bowl"])
def test_every_object_rests_on_the_counter(
    pouring_scene: PouringScene, object_name: str
):
    scene_object = vars(pouring_scene)[object_name]
    assert SupportedBy(supported=scene_object.root, supporting=pouring_scene.counter)()


def test_the_counter_rests_on_none_of_the_objects(pouring_scene: PouringScene):
    assert not any(
        SupportedBy(supported=pouring_scene.counter, supporting=scene_object.root)()
        for scene_object in pouring_scene.objects
    )


# %% the world the scene is built in
def test_the_apartment_given_is_left_unchanged(pr2_apartment_world: World):
    milk_height_before = pr2_apartment_world.get_body_by_name(
        ApartmentBodyName.MILK
    ).global_transform.to_np()[2, 3]
    scene = PouringSceneSetup().build_scene(apartment=pr2_apartment_world)
    milk_height_after = pr2_apartment_world.get_body_by_name(
        ApartmentBodyName.MILK
    ).global_transform.to_np()[2, 3]
    assert scene.world is not pr2_apartment_world
    assert milk_height_after == milk_height_before
    assert scene.milk.root.global_transform.to_np()[2, 3] == pytest.approx(
        milk_height_before - PouringSceneSetup().milk_drop
    )
