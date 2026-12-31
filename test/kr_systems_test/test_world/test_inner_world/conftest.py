from dataclasses import dataclass

from kr_systems.knowledge_systems.physics import digital_twin
import pytest
from kr_systems.world.inner_world import Facts, InnerWorld, RecordedMotion, Setting
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world import World
from .table_scene import GlassOnTheTable


@pytest.fixture(scope="session")
def motion() -> RecordedMotion:
    """
    How the HSR puts the glass on the table, without forces.
    """
    run = GlassOnTheTable(headless=True)
    world = run.run()
    return run.recorder.motion(thing=run.glass(world=world).root)


@dataclass(kw_only=True)
class Table:
    """
    The world before the action.
    """

    world: World
    robot: AbstractRobot


@pytest.fixture
def table_with_vase():
    """
    :return: Makes a world with a vase at a place from the goal.
    """

    def make(*, beside_goal: tuple[float, float]) -> Table:
        world = GlassOnTheTable(vase_beside_goal=beside_goal).build_simulated_world()
        [robot] = world.get_semantic_annotations_by_type(semantic_annotation_type=HSRB)
        return Table(world=world, robot=robot)

    return make


@pytest.fixture
def inner_world(tmp_path) -> InnerWorld:
    """
    One that keeps its trials in a folder of the test.
    """
    return InnerWorld(
        folder=tmp_path / "trials", facts=Facts(physics=digital_twin.PhysicsInWorld())
    )


@pytest.fixture
def usual_vase() -> Setting:
    """
    The vase of the earlier runs with the whole robot.
    """
    return Setting(frictions={"vase": 0.4}, weights={"vase": 0.6, "glass": 0.45})
