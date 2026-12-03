"""
The mirror of the PR2 in the apartment for Isaac Sim: a copy made ready for physics and
the scene written from it, with everything where the believed world has it, also once
the believed world has changed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pxr")

from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from semantic_digital_twin.adapters.usd.builder import UsdBuilder
from semantic_digital_twin.adapters.usd.stage import (
    UsdCustomDataKey,
    UsdMaterialPurpose,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.contact import ContactParameters
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Iterator

from llm_reasoner.inner_world.isaac_mirror import IsaacMirror
from llm_reasoner.inner_world.physics_readiness import PhysicsReadiness
from llm_reasoner.world_source.pr2_apartment import (
    ApartmentWithBowlAndCup,
    Pr2InApartmentWithBowlAndCup,
)

from .scene_names import JointName, LooseStructureName, RobotBodyName


# %% the believed world and its mirror
@dataclass(frozen=True, kw_only=True)
class WorldOutline:
    """
    What a test compares two states of a world by.
    """

    connections: list[tuple[str, str, str]]
    """
    The kind of each connection with the names of the bodies it joins.
    """

    positions: list[float]
    """
    The position of every degree of freedom.
    """

    @classmethod
    def from_world(cls, *, world: World) -> WorldOutline:
        """
        :return: The outline of the world as it is now.
        """
        return cls(
            connections=[
                (
                    type(connection).__name__,
                    connection.parent.name.name,
                    connection.child.name.name,
                )
                for connection in world.connections
            ],
            positions=world.state.positions.tolist(),
        )


@pytest.fixture(scope="module")
def believed_world() -> World:
    """
    :return: The PR2 in the apartment with its objects, created once.
    """
    return Pr2InApartmentWithBowlAndCup().create_world()


@pytest.fixture(scope="module")
def outline_before_mirroring(believed_world: World) -> WorldOutline:
    """
    :return: The outline of the believed world before it is mirrored.
    """
    return WorldOutline.from_world(world=believed_world)


@pytest.fixture(scope="module")
def scene_directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    :return: A directory of its own for the mirror's scene.
    """
    return tmp_path_factory.mktemp("isaac_mirror")


@pytest.fixture(scope="module")
def mirror(
    believed_world: World,
    outline_before_mirroring: WorldOutline,
    scene_directory: Path,
) -> IsaacMirror:
    """
    :return: The mirror of the believed world, built once for the tests that read it.
    """
    return IsaacMirror(believed_world=believed_world, scene_directory=scene_directory)


# %% the mirror's world
def test_the_mirror_holds_every_entity_of_the_believed_world_below_its_scenes_root(
    mirror: IsaacMirror, believed_world: World
) -> None:
    believed = {body.id for body in believed_world.bodies}
    mirrored = {body.id for body in mirror.world.bodies}

    assert (believed - mirrored, mirrored - believed) == (set(), {mirror.world.root.id})


def test_everything_in_the_mirror_stands_where_the_believed_world_has_it(
    mirror: IsaacMirror, believed_world: World
) -> None:
    assert np.array(
        [
            mirror.world.get_kinematic_structure_entity_by_id(
                body.id
            ).global_pose.to_np()
            for body in believed_world.bodies
        ]
    ) == pytest.approx(
        np.array([body.global_pose.to_np() for body in believed_world.bodies])
    )


def test_the_mirrors_world_is_made_ready_for_physics(mirror: IsaacMirror) -> None:
    readiness = PhysicsReadiness(world=mirror.world)

    assert readiness.loose_structures() == []
    assert [body.inertial is not None for body in readiness.free_objects()] == [
        True,
        True,
        True,
        True,
    ]


def test_mirroring_leaves_the_believed_world_as_it_was(
    mirror: IsaacMirror, believed_world: World, outline_before_mirroring: WorldOutline
) -> None:
    assert WorldOutline.from_world(world=believed_world) == outline_before_mirroring


# %% the mirror's scene
def test_the_scene_is_written_into_the_mirrors_directory(
    mirror: IsaacMirror, scene_directory: Path
) -> None:
    assert (mirror.scene_file.parent, mirror.scene_file.is_file()) == (
        scene_directory,
        True,
    )


def places_in_the_scene(*, mirror: IsaacMirror, bodies: list[Body]) -> np.ndarray:
    """
    :return: Where the file of the mirror's scene puts each of the bodies, by the
        bodies' ids.
    """
    stage = Usd.Stage.Open(Sdf.Layer.OpenAsAnonymous(str(mirror.scene_file)))
    transforms = UsdGeom.XformCache()
    placed = {
        prim.GetCustomDataByKey(UsdCustomDataKey.ID): list(
            transforms.GetLocalToWorldTransform(prim).ExtractTranslation()
        )
        for prim in stage.Traverse()
        if prim.GetCustomDataByKey(UsdCustomDataKey.ID) is not None
    }
    return np.array([placed[str(body.id)] for body in bodies])


def places_in_the_world(*, bodies: list[Body]) -> np.ndarray:
    """
    :return: Where each of the bodies is in its world.
    """
    return np.array([body.global_pose.to_np()[:3, 3] for body in bodies])


def test_the_scene_places_every_body_where_the_believed_world_has_it(
    mirror: IsaacMirror, believed_world: World
) -> None:
    assert places_in_the_scene(
        mirror=mirror, bodies=believed_world.bodies
    ) == pytest.approx(places_in_the_world(bodies=believed_world.bodies), abs=1e-6)


def frictions_in_the_scene(*, mirror: IsaacMirror, body: Body) -> list[float]:
    """
    :return: The friction the file of the mirror's scene states for each collision
        shape of the body.
    """
    stage = Usd.Stage.Open(Sdf.Layer.OpenAsAnonymous(str(mirror.scene_file)))
    [body_prim] = [
        prim
        for prim in stage.Traverse()
        if prim.GetCustomDataByKey(UsdCustomDataKey.ID) == str(body.id)
    ]
    materials = [
        UsdShade.MaterialBindingAPI(shape).ComputeBoundMaterial(
            UsdMaterialPurpose.PHYSICS
        )[0]
        for shape in Usd.PrimRange(body_prim)
        if shape.HasAPI(UsdPhysics.CollisionAPI)
    ]
    return [
        UsdPhysics.MaterialAPI(material.GetPrim()).GetStaticFrictionAttr().Get()
        for material in materials
    ]


def test_the_scene_states_the_friction_the_mirrors_world_states(
    mirror: IsaacMirror,
) -> None:
    finger_tip = mirror.world.get_body_by_name(RobotBodyName.RIGHT_FINGER_TIP)
    stated = [
        shape.get_simulator_property_of_type(ContactParameters).friction.sliding
        for shape in finger_tip.collision.shapes
    ]

    assert frictions_in_the_scene(mirror=mirror, body=finger_tip) == pytest.approx(
        stated
    )


# %% following the believed world
@pytest.fixture
def changing_world() -> World:
    """
    :return: The PR2 in the apartment with its objects, created for one test to change.
    """
    return Pr2InApartmentWithBowlAndCup().create_world()


@pytest.fixture
def following(changing_world: World, tmp_path: Path) -> Iterator[IsaacMirror]:
    """
    :return: The mirror of the world a test changes, already built and stopped after the
        test.
    """
    mirror = IsaacMirror(believed_world=changing_world, scene_directory=tmp_path)
    mirror.scene_file
    yield mirror
    mirror.stop()


def move_the_milk(*, world: World) -> Body:
    """
    Move the milk carton of the world along the counter.

    :return: The milk carton.
    """
    milk = world.get_body_by_name(ApartmentWithBowlAndCup().apartment.milk.body_name)
    parent = milk.parent_connection.parent
    milk.parent_connection.origin = HomogeneousTransformationMatrix.from_xyz_rpy(
        x=2.6, y=3.0, z=1.05, reference_frame=parent
    )
    return milk


def mirrored_places(*, mirror: IsaacMirror, bodies: list[Body]) -> np.ndarray:
    """
    :return: Where the mirror's world has the entities standing for the bodies.
    """
    return places_in_the_world(
        bodies=[
            mirror.world.get_kinematic_structure_entity_by_id(body.id)
            for body in bodies
        ]
    )


def test_a_joint_moved_in_the_believed_world_is_moved_in_the_mirror(
    following: IsaacMirror, changing_world: World
) -> None:
    torso = changing_world.get_connection_by_name(JointName.TORSO)

    torso.position = 0.2
    changing_world.notify_state_change()

    assert following.world.state[torso.dof.id].position == pytest.approx(0.2)


def test_an_object_moved_in_the_believed_world_is_moved_in_the_mirror(
    following: IsaacMirror, changing_world: World
) -> None:
    milk = move_the_milk(world=changing_world)

    assert mirrored_places(mirror=following, bodies=[milk]) == pytest.approx(
        places_in_the_world(bodies=[milk])
    )


@pytest.fixture
def scenes_written_anew(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """
    :return: The files scenes are written to from scratch during the test, in order.
    """
    written = []
    write = UsdBuilder.build_world

    def write_and_note(builder: UsdBuilder, world: World, file_path: str) -> None:
        written.append(file_path)
        write(builder, world=world, file_path=file_path)

    monkeypatch.setattr(UsdBuilder, "build_world", write_and_note)
    return written


@pytest.fixture
def scene_updates(monkeypatch: pytest.MonkeyPatch) -> list[UsdBuilder]:
    """
    :return: The writers that put their scene in their world's state during the test,
        in order.
    """
    updated = []
    update = UsdBuilder.put_stage_in_world_state

    def update_and_note(builder: UsdBuilder) -> None:
        updated.append(builder)
        update(builder)

    monkeypatch.setattr(UsdBuilder, "put_stage_in_world_state", update_and_note)
    return updated


def test_the_scene_shows_an_object_where_it_was_moved_to_in_the_believed_world(
    following: IsaacMirror, changing_world: World
) -> None:
    milk = move_the_milk(world=changing_world)

    assert places_in_the_scene(mirror=following, bodies=[milk]) == pytest.approx(
        places_in_the_world(bodies=[milk]), abs=1e-6
    )


def test_a_change_of_state_updates_the_scene_in_its_file_without_writing_it_anew(
    following: IsaacMirror,
    changing_world: World,
    scenes_written_anew: list[str],
    scene_updates: list[UsdBuilder],
) -> None:
    scene_before = following.scene_file

    move_the_milk(world=changing_world)
    scene_after = following.scene_file

    assert (scene_after, scenes_written_anew, len(scene_updates)) == (
        scene_before,
        [],
        1,
    )


def test_the_scene_is_left_alone_while_the_believed_world_stays_as_it_is(
    following: IsaacMirror,
    scenes_written_anew: list[str],
    scene_updates: list[UsdBuilder],
) -> None:
    following.scene_file
    following.scene_file

    assert (scenes_written_anew, scene_updates) == ([], [])


def test_a_structure_moved_in_the_believed_world_is_moved_in_a_mirror_built_anew(
    following: IsaacMirror, changing_world: World
) -> None:
    built_first = following.world
    apartment = changing_world.get_body_by_name(LooseStructureName.APARTMENT)

    apartment.parent_connection.origin = HomogeneousTransformationMatrix.from_xyz_rpy(
        x=0.5, reference_frame=apartment.parent_connection.parent
    )

    assert following.world is not built_first
    assert mirrored_places(
        mirror=following, bodies=changing_world.bodies
    ) == pytest.approx(places_in_the_world(bodies=changing_world.bodies))
    assert places_in_the_scene(
        mirror=following, bodies=changing_world.bodies
    ) == pytest.approx(places_in_the_world(bodies=changing_world.bodies), abs=1e-6)


def test_a_body_added_to_the_believed_world_is_in_the_mirror(
    following: IsaacMirror, changing_world: World
) -> None:
    crate = Body(name=PrefixedName("crate"))

    with changing_world.modify_world():
        changing_world.add_connection(
            FixedConnection(parent=changing_world.root, child=crate)
        )

    assert crate.id in {body.id for body in following.world.bodies}


def test_a_stopped_mirror_follows_no_longer(
    following: IsaacMirror, changing_world: World
) -> None:
    torso = changing_world.get_connection_by_name(JointName.TORSO)
    before = following.world.state[torso.dof.id].position

    following.stop()
    torso.position = 0.2
    changing_world.notify_state_change()

    assert following.world.state[torso.dof.id].position == before
