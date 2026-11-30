"""
The small worlds and the mirrors the inner world is tested on.
"""

from __future__ import annotations

import shutil
from pathlib import Path

# %% ORM interfaces

# Built before the imports below, which read a mapped datastructure: pytest imports every
# conftest of a run before calling any hook, so a hook would fire too late. The build runs
# once per process and never on an xdist worker.
from cognitive_robot_abstract_machine.orm_interfaces import OrmPackage

from ...orm_interface_build import regenerate_orm_interfaces

regenerate_orm_interfaces(OrmPackage.LLM_REASONER)


import pytest
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Iterator

from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.inner_world.mirror import PhysicsMirror
from llm_reasoner.inner_world.monitors import SituationMonitor
from llm_reasoner.inner_world.neems import NeemStore
from llm_reasoner.inner_world.phase_reading import ProfiledPhaseReader
from llm_reasoner.ontology.files import OntologyRegistry

from ..development_world.pouring_scene import PouringScene
from .box_worlds import BoxOnATable


# %% a box on a table
@pytest.fixture
def box_on_a_table() -> BoxOnATable:
    """
    :return: A box standing on a table, in a world of its own for each test.
    """
    return BoxOnATable.build()


@pytest.fixture
def mirror(box_on_a_table: BoxOnATable) -> Iterator[PhysicsMirror]:
    """
    :return: The mirror of the box on the table, stopped after the test.
    """
    mirror = PhysicsMirror(believed_world=box_on_a_table.world)
    yield mirror
    mirror.stop()


@pytest.fixture
def monitor(box_on_a_table: BoxOnATable) -> SituationMonitor:
    """
    :return: A monitor of the box, in the believed world itself.
    """
    return SituationMonitor(world=box_on_a_table.world, bodies=[box_on_a_table.box])


# %% the pouring scene
@pytest.fixture
def scene_mirror(pouring_scene: PouringScene) -> Iterator[PhysicsMirror]:
    """
    :return: The mirror of the pouring scene, stopped after the test.
    """
    mirror = PhysicsMirror(believed_world=pouring_scene.world)
    yield mirror
    mirror.stop()


# %% the PR2 alone
@pytest.fixture
def lone_robot(pr2_world_copy: World) -> PR2:
    """
    :return: The PR2 in a world of its own.
    """
    (robot,) = pr2_world_copy.get_semantic_annotations_by_type(PR2)
    return robot


@pytest.fixture
def lone_robot_mirror(pr2_world_copy: World) -> Iterator[PhysicsMirror]:
    """
    :return: The mirror of the PR2's world, stopped after the test.
    """
    mirror = PhysicsMirror(believed_world=pr2_world_copy)
    yield mirror
    mirror.stop()


@pytest.fixture
def slab_above_the_lone_robot(pr2_world_copy: World, lone_robot: PR2) -> Body:
    """
    :return: A slab fixed 0.1 m above the highest point of the robot, lower than its
        raised torso would lift its head.
    """
    highest = max(
        body.collision.as_bounding_box_collection_in_frame(pr2_world_copy.root)
        .bounding_box()
        .max_z
        for body in lone_robot.bodies_with_collision
    )
    slab = BoxOnATable.body_of(
        name="slab", shapes=[Box(scale=Scale(x=2.0, y=2.0, z=0.05))]
    )
    with pr2_world_copy.modify_world():
        pr2_world_copy.add_connection(
            FixedConnection(
                parent=pr2_world_copy.root,
                child=slab,
                parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                    z=highest + 0.125, reference_frame=pr2_world_copy.root
                ),
            )
        )
    return slab


# %% the phases of profiled actions
@pytest.fixture(scope="session")
def profiled_phase_reader() -> ProfiledPhaseReader:
    """
    :return: A reader of the phases of the actions the shipped ontologies profile,
        built once for every test.
    """
    return ProfiledPhaseReader(
        profiles=ActionProfiles(registry=OntologyRegistry.from_shipped_files())
    )


# %% the database of the NEEMs
@pytest.fixture(scope="session")
def empty_neem_database(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    :return: A database file holding the tables of the NEEMs and nothing else, created
        once for every test.
    """
    path = tmp_path_factory.mktemp("neem_database") / "empty.sqlite"
    NeemStore(database_url=f"sqlite:///{path}").create_tables()
    return path


@pytest.fixture
def neem_store(empty_neem_database: Path, tmp_path: Path) -> NeemStore:
    """
    :return: A store of NEEMs in a database of its own, holding none yet.
    """
    path = tmp_path / "neems.sqlite"
    shutil.copyfile(empty_neem_database, path)
    return NeemStore(database_url=f"sqlite:///{path}")
