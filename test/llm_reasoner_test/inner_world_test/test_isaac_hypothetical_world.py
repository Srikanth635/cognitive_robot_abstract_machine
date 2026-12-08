"""
A hypothetical world of the PR2 in the apartment under Isaac Sim: it starts as the
mirror has the believed world, time passes in it, and what happens in it stays in it.

The tests need Isaac Sim, which starts once, headless, before its modules can be
imported, and are skipped where it is not installed.
"""

from __future__ import annotations

import shutil
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("isaacsim")

from physics_simulators.isaac_application import IsaacApplication

IsaacApplication(headless=True).start()

import carb
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from omni.physx.bindings._physx import (
    SETTING_UPDATE_TO_USD,
    SETTING_UPDATE_VELOCITIES_TO_USD,
)
from semantic_digital_twin.adapters.isaac.simulation import IsaacSim
from pxr import Usd, UsdPhysics
from semantic_digital_twin.adapters.usd.builder import UsdBuilder
from semantic_digital_twin.adapters.usd.stage import UsdCustomDataKey
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Iterator

from llm_reasoner.inner_world.isaac_hypothetical_world import IsaacHypotheticalWorld
from llm_reasoner.inner_world.isaac_liquid import IsaacLiquid, LiquidStagePath
from llm_reasoner.inner_world.isaac_mirror import IsaacMirror
from llm_reasoner.inner_world.liquid import LiquidFilling
from llm_reasoner.world_source.pr2_apartment import (
    ApartmentWithBowlAndCup,
    ApartmentWithTableware,
    Pr2InApartmentWithBowlAndCup,
    Pr2InApartmentWithTableware,
)

from .placements import lifted_milk
from .scene_names import RobotBodyName


# %% the mirror and a hypothetical world of it
@pytest.fixture(scope="module")
def apartment() -> ApartmentWithBowlAndCup:
    """
    :return: The source of the apartment with its objects, with its defaults.
    """
    return ApartmentWithBowlAndCup()


@pytest.fixture(scope="module")
def believed_world(apartment: ApartmentWithBowlAndCup) -> World:
    """
    :return: The PR2 in the apartment, created once.
    """
    return Pr2InApartmentWithBowlAndCup(apartment=apartment).create_world()


@pytest.fixture(scope="module")
def mirror(
    believed_world: World, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[IsaacMirror]:
    """
    :return: The mirror of the believed world, stopped after the tests.
    """
    mirror = IsaacMirror(
        believed_world=believed_world,
        scene_directory=tmp_path_factory.mktemp("isaac_mirror"),
    )
    yield mirror
    mirror.stop()


@pytest.fixture
def scenes_written_anew(monkeypatch: pytest.MonkeyPatch, mirror: IsaacMirror) -> list:
    """
    :return: The files scenes are written to from scratch during the test, once the
        mirror has its scene.
    """
    mirror.scene_file
    written = []
    monkeypatch.setattr(
        UsdBuilder,
        "build_world",
        lambda builder, world, file_path: written.append(file_path),
    )
    return written


@pytest.fixture
def hypothetical(
    mirror: IsaacMirror, tmp_path: Path
) -> Iterator[IsaacHypotheticalWorld]:
    """
    :return: A hypothetical world of the mirror, stopped after the test.
    """
    hypothetical = IsaacHypotheticalWorld.from_mirror(
        mirror=mirror, scene_directory=tmp_path
    )
    yield hypothetical
    hypothetical.stop()


def places(*, world: World, bodies: list[Body]) -> np.ndarray:
    """
    :return: Where the world has the entities standing for the bodies.
    """
    return np.array(
        [
            world.get_kinematic_structure_entity_by_id(body.id).global_pose.to_np()[
                :3, 3
            ]
            for body in bodies
        ]
    )


def milk_of(*, world: World, apartment: ApartmentWithBowlAndCup) -> Body:
    """
    :return: The milk carton of the world, which the apartment stands above the counter.
    """
    return world.get_body_by_name(apartment.apartment.milk.body_name)


# %% where it starts
def test_isaac_sim_holds_everything_where_the_mirror_has_it_before_time_passes(
    hypothetical: IsaacHypotheticalWorld, mirror: IsaacMirror
) -> None:
    hypothetical.simulation.synchronizer.read_back()

    assert places(
        world=hypothetical.world, bodies=mirror.world.bodies
    ) == pytest.approx(places(world=mirror.world, bodies=mirror.world.bodies), abs=1e-4)


def test_a_hypothetical_world_loads_the_scene_of_its_mirror_and_writes_none(
    scenes_written_anew: list, hypothetical: IsaacHypotheticalWorld
) -> None:
    assert scenes_written_anew == []


# %% time passing
def test_what_stands_above_the_counter_falls_onto_it_as_time_passes(
    lifted_milk: Body,
    hypothetical: IsaacHypotheticalWorld,
    apartment: ApartmentWithBowlAndCup,
) -> None:
    milk = milk_of(world=hypothetical.world, apartment=apartment)
    height_before = float(milk.global_pose.z)

    hypothetical.simulation.step_simulation(timedelta(seconds=1))

    assert height_before - float(milk.global_pose.z) == pytest.approx(0.0155, abs=0.003)


def test_physics_writes_nothing_back_to_the_scene_of_a_world_without_liquid(
    hypothetical: IsaacHypotheticalWorld,
) -> None:
    settings = carb.settings.get_settings()

    assert (
        settings.get(SETTING_UPDATE_TO_USD),
        settings.get(SETTING_UPDATE_VELOCITIES_TO_USD),
    ) == (False, False)


def test_the_robot_stays_where_it_stands_as_time_passes(
    hypothetical: IsaacHypotheticalWorld, mirror: IsaacMirror
) -> None:
    palm = [mirror.world.get_body_by_name(RobotBodyName.RIGHT_PALM)]

    hypothetical.simulation.step_simulation(timedelta(seconds=1))

    assert places(world=hypothetical.world, bodies=palm) == pytest.approx(
        places(world=mirror.world, bodies=palm), abs=0.005
    )


# %% what happens in it stays in it
def test_what_happens_in_a_hypothetical_world_reaches_neither_mirror_nor_believed_world(
    hypothetical: IsaacHypotheticalWorld,
    mirror: IsaacMirror,
    believed_world: World,
    apartment: ApartmentWithBowlAndCup,
) -> None:
    believed_before = places(world=believed_world, bodies=believed_world.bodies)
    mirrored_before = places(world=mirror.world, bodies=believed_world.bodies)

    hypothetical.simulation.step_simulation(timedelta(seconds=1))

    assert places(world=believed_world, bodies=believed_world.bodies) == pytest.approx(
        believed_before, abs=0.0
    )
    assert places(world=mirror.world, bodies=believed_world.bodies) == pytest.approx(
        mirrored_before, abs=0.0
    )


def test_a_later_change_of_the_believed_world_does_not_reach_a_hypothetical_world(
    hypothetical: IsaacHypotheticalWorld,
    mirror: IsaacMirror,
    believed_world: World,
    apartment: ApartmentWithBowlAndCup,
) -> None:
    cereal = believed_world.get_body_by_name(apartment.apartment.cereal.body_name)
    in_the_hypothetical_before = places(world=hypothetical.world, bodies=[cereal])
    origin_before = cereal.parent_connection.origin

    cereal.parent_connection.origin = HomogeneousTransformationMatrix.from_xyz_rpy(
        x=2.6, y=3.2, z=1.05, reference_frame=cereal.parent_connection.parent
    )
    mirror.scene_file
    moved_in_the_mirror = places(world=mirror.world, bodies=[cereal])
    cereal.parent_connection.origin = origin_before

    assert moved_in_the_mirror == pytest.approx(np.array([[2.6, 3.2, 1.05]]))
    assert places(world=hypothetical.world, bodies=[cereal]) == pytest.approx(
        in_the_hypothetical_before, abs=0.0
    )


# %% its liquid
@pytest.fixture
def cup_over_the_bowl(
    believed_world: World, apartment: ApartmentWithBowlAndCup
) -> Iterator[Body]:
    """
    :return: The cup of the believed world, upside down 25 cm above where the bowl
        stands, put back after the test.
    """
    cup = believed_world.get_body_by_name(apartment.cup.body_name)
    standing = cup.parent_connection.origin
    cup.parent_connection.origin = HomogeneousTransformationMatrix.from_xyz_rpy(
        x=apartment.bowl.x,
        y=apartment.bowl.y,
        z=apartment.bowl.z + 0.25,
        roll=np.pi,
        reference_frame=cup.parent_connection.parent,
    )
    yield cup
    cup.parent_connection.origin = standing


def test_liquid_falling_from_a_cup_upside_down_is_found_in_the_bowl_below(
    cup_over_the_bowl: Body,
    mirror: IsaacMirror,
    believed_world: World,
    apartment: ApartmentWithBowlAndCup,
    tmp_path: Path,
) -> None:
    bowl = believed_world.get_body_by_name(apartment.bowl.body_name)
    hypothetical = IsaacHypotheticalWorld.from_mirror(
        mirror=mirror,
        scene_directory=tmp_path,
        filling=LiquidFilling(container_id=cup_over_the_bowl.id, fill_share=0.5),
    )

    hypothetical.simulation.step_simulation(timedelta(seconds=1))
    sample = hypothetical.liquid.sample(time=1.0)
    hypothetical.stop()

    assert (
        sample.particles_in_containers[bowl.id]
        / len(hypothetical.liquid.start_positions)
        >= 0.5
    )


def test_the_robot_of_a_world_with_liquid_stays_where_it_stands_as_time_passes(
    mirror: IsaacMirror,
    believed_world: World,
    apartment: ApartmentWithBowlAndCup,
    tmp_path: Path,
) -> None:
    palm = [mirror.world.get_body_by_name(RobotBodyName.RIGHT_PALM)]
    cup = believed_world.get_body_by_name(apartment.cup.body_name)
    hypothetical = IsaacHypotheticalWorld.from_mirror(
        mirror=mirror,
        scene_directory=tmp_path,
        filling=LiquidFilling(container_id=cup.id, fill_share=0.5),
    )

    hypothetical.simulation.step_simulation(timedelta(seconds=1))
    palm_place = places(world=hypothetical.world, bodies=palm)
    hypothetical.stop()

    assert palm_place == pytest.approx(
        places(world=mirror.world, bodies=palm), abs=0.005
    )


def bodies_a_liquid_passes_through(
    *, liquid: IsaacLiquid, mirror: IsaacMirror, tmp_path: Path
) -> list[str]:
    """
    :return: The names of the bodies the particles of a liquid do not touch, once the
        liquid is written into a copy of the mirror's scene.
    """
    scene_file = tmp_path / "scene_with_liquid.usdc"
    shutil.copyfile(mirror.scene_file, scene_file)
    liquid.write_to_scene(scene_file=scene_file)
    stage = Usd.Stage.Open(str(scene_file))
    particle_system = stage.GetPrimAtPath(LiquidStagePath.SYSTEM.value)
    untouched = UsdPhysics.FilteredPairsAPI(particle_system).GetFilteredPairsRel()
    return [
        stage.GetPrimAtPath(path).GetCustomDataByKey(UsdCustomDataKey.NAME.value)
        for path in untouched.GetTargets()
    ]


def test_a_liquid_passes_through_the_bodies_of_the_grippers(
    mirror: IsaacMirror,
    believed_world: World,
    apartment: ApartmentWithBowlAndCup,
    tmp_path: Path,
) -> None:
    cup = believed_world.get_body_by_name(apartment.cup.body_name)
    liquid = IsaacLiquid(
        world=mirror.world, filling=LiquidFilling(container_id=cup.id, fill_share=0.5)
    )

    passed_through = bodies_a_liquid_passes_through(
        liquid=liquid, mirror=mirror, tmp_path=tmp_path
    )

    assert {
        RobotBodyName.RIGHT_PALM,
        RobotBodyName.RIGHT_FINGER,
        RobotBodyName.RIGHT_FINGER_TIP,
    } <= set(passed_through)


def test_a_liquid_set_to_touch_the_grippers_passes_through_nothing(
    mirror: IsaacMirror,
    believed_world: World,
    apartment: ApartmentWithBowlAndCup,
    tmp_path: Path,
) -> None:
    cup = believed_world.get_body_by_name(apartment.cup.body_name)
    liquid = IsaacLiquid(
        world=mirror.world,
        filling=LiquidFilling(container_id=cup.id, fill_share=0.5),
        passes_through_end_effectors=False,
    )

    passed_through = bodies_a_liquid_passes_through(
        liquid=liquid, mirror=mirror, tmp_path=tmp_path
    )

    assert passed_through == []


# %% how finely it is stepped
def test_a_world_without_liquid_is_stepped_as_finely_as_a_simulation_is_by_default(
    hypothetical: IsaacHypotheticalWorld, mirror: IsaacMirror
) -> None:
    simulation_by_default = IsaacSim(
        world=mirror.world, written_stage=mirror.scene_file
    )

    assert (
        hypothetical.simulation.simulator.step_size
        == simulation_by_default.simulator.step_size
    )


def test_a_world_with_liquid_is_stepped_as_finely_as_its_liquid_says(
    mirror: IsaacMirror,
    believed_world: World,
    apartment: ApartmentWithBowlAndCup,
    tmp_path: Path,
) -> None:
    cup = believed_world.get_body_by_name(apartment.cup.body_name)
    filling = LiquidFilling(container_id=cup.id, fill_share=0.5)
    hypothetical = IsaacHypotheticalWorld.from_mirror(
        mirror=mirror, scene_directory=tmp_path, filling=filling
    )
    step_size = hypothetical.simulation.simulator.step_size
    hypothetical.stop()

    assert step_size == filling.liquid.step_size


def test_a_world_with_liquid_follows_a_stopped_one_in_the_same_directory(
    mirror: IsaacMirror,
    believed_world: World,
    apartment: ApartmentWithBowlAndCup,
    tmp_path: Path,
) -> None:
    cup = believed_world.get_body_by_name(apartment.cup.body_name)
    filling = LiquidFilling(container_id=cup.id, fill_share=0.5)
    IsaacHypotheticalWorld.from_mirror(
        mirror=mirror, scene_directory=tmp_path, filling=filling
    ).stop()

    following = IsaacHypotheticalWorld.from_mirror(
        mirror=mirror, scene_directory=tmp_path, filling=filling
    )
    step_size = following.simulation.simulator.step_size
    following.stop()

    assert step_size == filling.liquid.step_size


# %% its end
def test_a_stopped_hypothetical_world_leaves_no_scene_behind(
    mirror: IsaacMirror, tmp_path: Path
) -> None:
    hypothetical = IsaacHypotheticalWorld.from_mirror(
        mirror=mirror, scene_directory=tmp_path
    )

    hypothetical.stop()

    assert list(tmp_path.iterdir()) == []


# %% what lies in drawers
@pytest.fixture(scope="module")
def apartment_with_tableware() -> ApartmentWithTableware:
    """
    :return: The source of the apartment with tableware in its drawers, with its
        defaults.
    """
    return ApartmentWithTableware()


@pytest.fixture(scope="module")
def mirror_with_tableware(
    apartment_with_tableware: ApartmentWithTableware,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[IsaacMirror]:
    """
    :return: The mirror of the PR2 in the apartment with tableware, stopped after the
        tests.
    """
    mirror = IsaacMirror(
        believed_world=Pr2InApartmentWithTableware(
            apartment=apartment_with_tableware
        ).create_world(),
        scene_directory=tmp_path_factory.mktemp("isaac_mirror_with_tableware"),
    )
    yield mirror
    mirror.stop()


def test_what_lies_free_in_a_drawer_stays_there_as_time_passes(
    mirror_with_tableware: IsaacMirror,
    apartment_with_tableware: ApartmentWithTableware,
    tmp_path: Path,
) -> None:
    lying = [
        mirror_with_tableware.world.get_body_by_name(placed.body_name)
        for placed in apartment_with_tableware.tableware
        if placed.placed_in is not None
    ]
    hypothetical = IsaacHypotheticalWorld.from_mirror(
        mirror=mirror_with_tableware, scene_directory=tmp_path
    )

    hypothetical.simulation.step_simulation(timedelta(seconds=1))
    places_after = places(world=hypothetical.world, bodies=lying)
    hypothetical.stop()

    assert places_after == pytest.approx(
        places(world=mirror_with_tableware.world, bodies=lying), abs=0.005
    )
