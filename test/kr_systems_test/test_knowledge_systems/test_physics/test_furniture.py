"""
Whether a drawer stays in a cabinet that MuJoCo takes for solid.
"""

from datetime import timedelta
from pathlib import Path

import pytest

pytest.importorskip("semantic_digital_twin")
from kr_systems.knowledge_systems.physics.mujoco import (  # noqa: E402
    FurnitureThatStaysShut,
)
from semantic_digital_twin.adapters.multi_sim import MujocoSim  # noqa: E402
from krrood_spatial_math.spatial_types import (  # noqa: E402
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.specifications.connections import (  # noqa: E402
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (  # noqa: E402
    BodySpecification,
)
from semantic_digital_twin.specifications.worlds import (  # noqa: E402
    WorldSpecification,
)
from semantic_digital_twin.world_description.geometry import Scale  # noqa: E402


@pytest.fixture
def room():
    """
    :return: A cabinet with a drawer, and a loose box on top of it.
    """
    path = Path(__file__).with_name("cabinet.urdf")
    world = WorldSpecification.from_urdf(file_path=str(path)).create_world()
    BodySpecification.box(
        name="box",
        scale=Scale(x=0.1, y=0.1, z=0.1),
        connection_specification=Connection6DoFSpecification(),
    ).spawn(world=world)
    world.get_body_by_name(
        name="box"
    ).parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            z=0.851, reference_frame=world.root
        )
    )
    return world


@pytest.fixture
def room_after_a_while(room):
    """
    :return: The same after a second in MuJoCo, with furniture that stays shut.
    """
    FurnitureThatStaysShut(world=room).keep_shut()
    simulation = MujocoSim(world=room, headless=True)
    simulation.start_stepped_simulation()
    simulation.step_simulation(duration=timedelta(seconds=1))
    return room


def test_what_is_loose_is_no_furniture(room):
    names = {each.name.name for each in FurnitureThatStaysShut(world=room).parts}
    assert {"cabinet", "drawer"} <= names and "box" not in names


def test_a_drawer_stays_inside_of_a_solid_cabinet(room_after_a_while):
    drawer = room_after_a_while.get_body_by_name(name="drawer")
    assert drawer.parent_connection.position == pytest.approx(0.0, abs=0.001)


def test_furniture_still_carries_what_stands_on_it(room_after_a_while):
    box = room_after_a_while.get_body_by_name(name="box")
    assert box.global_transform.to_np()[2, 3] == pytest.approx(0.85, abs=0.002)
