"""
Words for where something goes, such as "right of the vase", are asked of the digital
twin.

Nothing here moves the robot, and no model is asked.
"""

import numpy as np
import pytest

pytest.importorskip("coraplex")
pytest.importorskip("kr_systems.coordinator.cram")
from kr_systems.coordinator.cram.exceptions import (  # noqa: E402
    NobodyLooksThere,
    NoPredicateForThat,
)
from kr_systems.coordinator.cram.action.left_to_coraplex import WhereItStood  # noqa: E402
from kr_systems.coordinator.cram.placing.places import PlacesFromCoordinator, free_places  # noqa: E402
from kr_systems.coordinator.cram.placing.spots import Side, SpotInWords  # noqa: E402
from kr_systems.world.world_agent import WorldAgent  # noqa: E402


@pytest.fixture(scope="module")
def kitchen():
    """
    The robot looks along the first axis of the world, so its right is where the second
    one is smaller.
    """
    from . import small_scene

    return small_scene.make(with_floor=True, with_vase=True)


@pytest.fixture(scope="module")
def world(kitchen):
    agent = WorldAgent(world=kitchen.world)
    agent.prepare()
    return agent


def points_on(world, surface, thing, spot):
    found = free_places(world=world, furniture=surface, thing=thing, spot=spot)
    return [each.to_np()[:3] for each in found]


@pytest.fixture(scope="module")
def island(kitchen):
    return WhereItStood.from_thing(thing=kitchen.milk).surface


@pytest.mark.parametrize(
    ("side", "axis", "sign"),
    [
        (Side.RIGHT_OF, 1, -1),
        (Side.LEFT_OF, 1, 1),
        (Side.IN_FRONT_OF, 0, -1),
        (Side.BEHIND, 0, 1),
    ],
)
def test_the_points_are_on_the_side_that_was_said(kitchen, world, island, side, axis, sign):
    spot = SpotInWords.from_robot(side=side, other=kitchen.vase, robot=kitchen.robot)
    points = points_on(world, island, kitchen.milk, spot)
    vase = kitchen.vase.root.global_transform.to_np()[:3, 3]
    assert 1 <= len(points) <= 20
    assert all(sign * (point - vase)[axis] > 0 for point in points)


def test_near_means_the_closest_first(kitchen, world, island):
    near, anywhere = (
        points_on(world, island, kitchen.milk, spot)
        for spot in (
            SpotInWords.from_robot(
                side=Side.NEAR, other=kitchen.vase, robot=kitchen.robot
            ),
            None,
        )
    )
    vase = kitchen.vase.root.global_transform.to_np()[:2, 3]
    far = [
        np.mean([np.linalg.norm(point[:2] - vase) for point in points])
        for points in (near, anywhere)
    ]
    assert far[0] < far[1]


def test_right_of_the_vase_is_nowhere_where_there_is_no_vase(kitchen, world, island):
    spot = SpotInWords.from_robot(
        side=Side.RIGHT_OF, other=kitchen.vase, robot=kitchen.robot
    )
    places = PlacesFromCoordinator(
        world=world,
        graspable=kitchen.milk,
        spot=spot,
    )
    facts = {
        fact.option: fact
        for option in places.options()
        if option.name.startswith("CounterTop")
        for fact in option.look()
    }
    assert facts["CounterTop island_countertop"].holds is True
    assert "right of vase" in facts["CounterTop island_countertop"].words
    assert facts["CounterTop countertop"].holds is False


def test_what_the_digital_twin_has_no_predicate_for_is_said():
    assert Side.from_words(words="right of") is Side.RIGHT_OF
    with pytest.raises(NoPredicateForThat, match="near the edge"):
        Side.from_words(words="near the edge of")


def test_behind_the_robot_nobody_knows_what_is_right(kitchen):
    behind = next(
        each
        for each in kitchen.world.semantic_annotations
        if type(each).__name__ == "Door"
        and each.root.global_transform.to_np()[0, 3]
        < kitchen.robot.root.global_transform.to_np()[0, 3]
    )
    with pytest.raises(NobodyLooksThere):
        SpotInWords.from_robot(side=Side.RIGHT_OF, other=behind, robot=kitchen.robot)
