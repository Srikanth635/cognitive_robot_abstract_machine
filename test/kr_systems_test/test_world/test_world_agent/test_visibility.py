"""
What the camera of a robot has in view, with one thing behind another.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from krrood.entity_query_language.factories import entity, variable
from semantic_digital_twin.reasoning.robot_predicates import VisibleTo
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import Camera
from semantic_digital_twin.semantic_annotations.semantic_annotations import Mug
from semantic_digital_twin.world_description.geometry import Scale

from kr_systems import NOT_KNOWN
from kr_systems.world.world_agent import (
    BodiesInViewOf,
    HiddenBy,
    IsVisible,
    WorldAgent,
    visibility,
)

from .test_reach import put, robot_in_a_room, thing_at

SMALL, LARGE = Scale(x=0.06, y=0.06, z=0.1), Scale(x=0.1, y=1.0, z=1.0)


@pytest.fixture(scope="module")
def scene() -> SimpleNamespace:
    """
    A robot before a large mug, with a small one behind it and one behind the robot.
    """
    robot = robot_in_a_room(kind=HSRB)
    (camera, *_) = [each for each in robot.all_sensors if isinstance(each, Camera)]
    height = float(camera.root.global_transform.to_np()[2, 3])
    places = {
        "before": (2.0, LARGE),
        "behind": (3.0, SMALL),
        "at the back": (-2.0, SMALL),
    }
    mugs = {}
    for number, (name, (x, scale)) in enumerate(places.items()):
        at = height + number * 0.001
        put(world=robot._world, kind=Mug, scale=scale, height=at, x=x)
        mugs[name] = thing_at(robot=robot, kind=Mug, height=at)
    world = WorldAgent(world=robot._world)
    world.prepare()
    return SimpleNamespace(robot=robot, camera=camera, mugs=mugs, world=world)


def test_only_what_nothing_hides_is_visible(scene):
    mug = variable(Mug, domain=[*scene.mugs.values()])
    query = entity(mug).where(IsVisible(thing=mug, robot=scene.robot))
    assert scene.world.ask(query).holds == [scene.mugs["before"]]


def test_it_says_the_same_as_cram(scene):
    in_view = scene.world.ask(BodiesInViewOf(camera=scene.camera)).holds
    for each in scene.mugs.values():
        by_cram = VisibleTo(entity=each.root, camera=scene.camera)()
        assert (each.root in in_view) is by_cram


def test_what_hides_something_is_told(scene):
    hiding = scene.world.ask(HiddenBy(thing=scene.mugs["behind"], camera=scene.camera))
    assert hiding.holds == [scene.mugs["before"].root]


def test_one_image_is_enough_for_all_things(scene, monkeypatch):
    drawn = []
    draw = visibility.get_visible_bodies
    monkeypatch.setattr(
        visibility,
        "get_visible_bodies",
        lambda camera: drawn.append(camera) or draw(camera),
    )
    visibility.bodies_in.cache_clear()
    for each in scene.mugs.values():
        IsVisible(thing=each, robot=scene.robot)()
    cameras = [each for each in scene.robot.all_sensors if isinstance(each, Camera)]
    assert drawn == cameras


def test_nobody_knows_what_a_robot_without_a_camera_sees(scene, monkeypatch):
    monkeypatch.setattr(type(scene.robot), "all_sensors", [])
    seen = IsVisible(thing=scene.mugs["before"], robot=scene.robot)
    assert seen.said is NOT_KNOWN
