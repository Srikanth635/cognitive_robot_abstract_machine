"""
The mirror's ready world of the PR2 in the apartment written out as data and rebuilt, as
it is sent to another process, and an action read back against the rebuilt world.
"""

from __future__ import annotations

import pickle

import pytest

pytest.importorskip("pxr")

from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from semantic_digital_twin.adapters.multi_sim import MujocoGeom
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World

from llm_reasoner.inner_world.entity_referencing_pickle import EntityReferencingPickle
from llm_reasoner.inner_world.exceptions import ReferencedEntityMissing
from llm_reasoner.inner_world.isaac_mirror import IsaacMirror
from llm_reasoner.inner_world.serialized_world import SerializedWorld
from llm_reasoner.world_source.pr2_apartment import (
    ApartmentWithBowlAndCup,
    FurnishedApartment,
    Pr2InApartmentWithBowlAndCup,
)

from .scene_names import StructurePartName


# %% the ready world, sent and rebuilt
@pytest.fixture(scope="module")
def believed_world() -> World:
    """
    :return: The PR2 in the apartment with its objects, created once.
    """
    return Pr2InApartmentWithBowlAndCup().create_world()


@pytest.fixture(scope="module")
def ready_world(
    believed_world: World, tmp_path_factory: pytest.TempPathFactory
) -> World:
    """
    :return: The ready world of the believed world's mirror.
    """
    mirror = IsaacMirror(
        believed_world=believed_world,
        scene_directory=tmp_path_factory.mktemp("isaac_mirror"),
    )
    world = mirror.world
    mirror.stop()
    return world


@pytest.fixture(scope="module")
def rebuilt_world(ready_world: World) -> World:
    """
    :return: The ready world written out, sent as a pickle is, and rebuilt.
    """
    sent = pickle.dumps(SerializedWorld.from_world(world=ready_world))
    return pickle.loads(sent).to_world()


def test_the_rebuilt_world_has_the_entities_of_the_world_written_out(
    ready_world: World, rebuilt_world: World
) -> None:
    def entity_ids(world: World) -> tuple[list[str], list[str], list[tuple]]:
        return (
            sorted(str(body.id) for body in world.bodies),
            sorted(str(dof.id) for dof in world.degrees_of_freedom),
            sorted(
                (type(connection).__name__, str(connection.child.id))
                for connection in world.connections
            ),
        )

    assert entity_ids(rebuilt_world) == entity_ids(ready_world)


def test_the_rebuilt_world_is_in_the_state_of_the_world_written_out(
    ready_world: World, rebuilt_world: World
) -> None:
    def positions(world: World) -> dict[str, float]:
        return {
            str(dof.id): float(world.state[dof.id].position)
            for dof in world.degrees_of_freedom
        }

    assert positions(rebuilt_world) == pytest.approx(positions(ready_world))


def test_the_rebuilt_world_keeps_what_readiness_gave_the_objects(
    ready_world: World, rebuilt_world: World
) -> None:
    def weights_and_parts(world: World) -> list[tuple[float, int]]:
        apartment = ApartmentWithBowlAndCup()
        return [
            (
                float(world.get_body_by_name(placed.body_name).inertial.mass),
                len(world.get_body_by_name(placed.body_name).collision.shapes),
            )
            for placed in (FurnishedApartment().milk, apartment.bowl, apartment.cup)
        ]

    assert weights_and_parts(rebuilt_world) == pytest.approx(
        weights_and_parts(ready_world)
    )


def test_writing_a_world_out_leaves_its_contact_categories_in_it(
    ready_world: World, rebuilt_world: World
) -> None:
    def categorised_shapes(world: World) -> int:
        counter = world.get_body_by_name(StructurePartName.COUNTERTOP)
        return sum(
            shape.get_simulator_property_of_type(MujocoGeom) is not None
            for shape in counter.collision
        )

    assert (categorised_shapes(ready_world), categorised_shapes(rebuilt_world)) == (
        1,
        0,
    )


# %% an action read against the rebuilt world
def test_an_action_written_out_is_read_back_on_the_entities_of_the_rebuilt_world(
    believed_world: World, rebuilt_world: World
) -> None:
    (robot,) = believed_world.get_semantic_annotations_by_type(PR2)
    (rebuilt_robot,) = rebuilt_world.get_semantic_annotations_by_type(PR2)
    written = pickle.dumps(
        EntityReferencingPickle.from_object(written=ParkArmsAction(arms=robot.all_arms))
    )

    read = pickle.loads(written).to_object(world=rebuilt_world)

    assert [id(arm) for arm in read.arms] == [id(arm) for arm in rebuilt_robot.all_arms]


def test_an_action_naming_what_a_world_does_not_hold_is_refused(
    believed_world: World,
) -> None:
    (robot,) = believed_world.get_semantic_annotations_by_type(PR2)
    written = EntityReferencingPickle.from_object(
        written=ParkArmsAction(arms=robot.all_arms)
    )

    with pytest.raises(ReferencedEntityMissing):
        written.to_object(world=World())
