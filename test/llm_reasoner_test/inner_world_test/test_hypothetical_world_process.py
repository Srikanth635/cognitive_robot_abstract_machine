"""
The process of hypothetical worlds started from this process: it spawns a hypothetical
world of the mirror of the PR2 in the apartment and runs actions in it.

The tests that start the process are skipped unless a Python interpreter that runs Isaac
Sim is named.
"""

from __future__ import annotations

from pathlib import Path
import os

import pytest

pytest.importorskip("pxr")

from coraplex.plans.failures import MotionMadeNoProgress
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from krrood_spatial_math.spatial_types import Pose2D
from segmind.datastructures.events import SupportEvent
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World
from typing_extensions import Iterator

from llm_reasoner.inner_world.exceptions import (
    HypotheticalWorldProcessExited,
    IsaacInterpreterNotNamed,
    NoHypotheticalWorldSpawned,
)
from llm_reasoner.inner_world.hypothetical_world_process import (
    HypotheticalWorldProcess,
    IsaacInterpreter,
    ProcessEnvironmentVariable,
)
from llm_reasoner.inner_world.failure_details import StalledTasks
from llm_reasoner.inner_world.liquid import LiquidFilling
from llm_reasoner.inner_world.recorded_runs import RunStore
from llm_reasoner.inner_world.physics_readiness import PhysicsReadiness
from llm_reasoner.inner_world.isaac_mirror import IsaacMirror
from llm_reasoner.world_source.pr2_apartment import (
    ApartmentWithBowlAndCup,
    Pr2InApartmentWithBowlAndCup,
)

needs_isaac_sim = pytest.mark.skipif(
    not os.environ.get(ProcessEnvironmentVariable.ISAAC_INTERPRETER),
    reason="no Python interpreter that runs Isaac Sim is named",
)


# %% the believed world, its mirror and the process
@pytest.fixture(scope="module")
def believed_world() -> World:
    """
    :return: The PR2 in the apartment with its objects, created once.
    """
    return Pr2InApartmentWithBowlAndCup().create_world()


@pytest.fixture(scope="module")
def believed_robot(believed_world: World) -> PR2:
    """
    :return: The robot of the believed world.
    """
    (robot,) = believed_world.get_semantic_annotations_by_type(PR2)
    return robot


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


@pytest.fixture(scope="module")
def process() -> Iterator[HypotheticalWorldProcess]:
    """
    :return: The process of hypothetical worlds, ready and stopped after the tests.
    """
    process = HypotheticalWorldProcess.launch(
        interpreter=IsaacInterpreter.from_environment()
    )
    process.wait_until_ready()
    yield process
    process.stop()


@pytest.fixture
def spawned(
    process: HypotheticalWorldProcess, mirror: IsaacMirror
) -> HypotheticalWorldProcess:
    """
    :return: The process, holding a hypothetical world spawned for the test.
    """
    process.spawn_hypothetical_world(mirror=mirror)
    return process


def driving_to(*, world: World, x: float, y: float) -> NavigateAction:
    """
    :return: An action driving the robot to the place in the world, facing as it starts.
    """
    return NavigateAction(
        planar_goal_pose=Pose2D.from_xy_yaw(
            x=x, y=y, yaw=0.0, reference_frame=world.root
        )
    )


def robot_place(*, world: World, robot: PR2) -> list[float]:
    """
    :return: Where the world has the base of the entity standing for the robot.
    """
    base = world.get_kinematic_structure_entity_by_id(robot.root.id)
    return base.global_pose.to_np()[:2, 3].tolist()


# %% the interpreter
def test_an_interpreter_that_is_not_named_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ProcessEnvironmentVariable.ISAAC_INTERPRETER, raising=False)

    with pytest.raises(IsaacInterpreterNotNamed):
        IsaacInterpreter.from_environment()


# %% actions run in the process
@needs_isaac_sim
def test_an_action_sent_to_the_process_is_run_and_reported_as_succeeded(
    spawned: HypotheticalWorldProcess, believed_world: World, believed_robot: PR2
) -> None:
    report = spawned.run_action(
        robot=believed_robot, action=driving_to(world=believed_world, x=1.2, y=2.3)
    )

    assert (report.succeeded, report.failure) == (True, None)
    assert 0.5 < report.duration < 10.0


@needs_isaac_sim
def test_the_report_of_an_action_holds_where_everything_was_while_it_ran(
    spawned: HypotheticalWorldProcess, believed_world: World, believed_robot: PR2
) -> None:
    report = spawned.run_action(
        robot=believed_robot, action=driving_to(world=believed_world, x=1.2, y=2.3)
    )

    sideways = report.trajectory.degree_of_freedom_positions(
        degree_of_freedom=believed_robot.drive.y
    )
    assert (report.trajectory.times[0], report.trajectory.times[-1]) == (
        0.0,
        report.duration,
    )
    assert (sideways[0], sideways[-1]) == pytest.approx((2.0, 2.3), abs=0.01)


@needs_isaac_sim
def test_the_report_of_an_action_holds_what_happened_while_it_ran(
    spawned: HypotheticalWorldProcess, believed_world: World, believed_robot: PR2
) -> None:
    report = spawned.run_action(
        robot=believed_robot, action=driving_to(world=believed_world, x=1.2, y=2.3)
    )

    supported_at_the_start = {
        event.body_id
        for event in report.detected_events
        if event.event_type is SupportEvent and event.time == 0.0
    }
    assert supported_at_the_start == {
        body.id for body in PhysicsReadiness(world=believed_world).free_objects()
    }


@needs_isaac_sim
def test_the_report_of_an_action_holds_where_the_liquid_was(
    process: HypotheticalWorldProcess,
    mirror: IsaacMirror,
    believed_world: World,
    believed_robot: PR2,
) -> None:
    cup = believed_world.get_body_by_name(ApartmentWithBowlAndCup().cup.body_name)
    process.spawn_hypothetical_world(
        mirror=mirror, filling=LiquidFilling(container_id=cup.id, fill_share=0.5)
    )

    report = process.run_action(
        robot=believed_robot, action=driving_to(world=believed_world, x=1.2, y=2.3)
    )

    flow = report.liquid_flow
    assert (
        flow.samples[-1].particles_in_containers[cup.id] / flow.particle_count >= 0.99
    )


@pytest.fixture
def recording(process: HypotheticalWorldProcess, tmp_path: Path) -> Iterator[RunStore]:
    """
    :return: A store of runs in an SQLite file of its own, which the process keeps its
        runs in during the test.
    """
    store = RunStore(database_url=f"sqlite:///{tmp_path / 'runs.sqlite'}")
    process.run_store = store
    yield store
    process.run_store = None


@needs_isaac_sim
def test_a_run_of_a_process_with_a_store_is_kept_there(
    recording: RunStore,
    process: HypotheticalWorldProcess,
    mirror: IsaacMirror,
    believed_world: World,
    believed_robot: PR2,
) -> None:
    process.spawn_hypothetical_world(mirror=mirror)
    drive = driving_to(world=believed_world, x=1.2, y=2.3)

    report = process.run_action(robot=believed_robot, action=drive)

    (kept,) = recording.read_recorded_runs()
    goal = kept.action.planar_goal_pose
    assert (kept.report.duration, kept.filling, (float(goal.x), float(goal.y))) == (
        report.duration,
        None,
        pytest.approx((1.2, 2.3)),
    )
    assert goal.reference_frame.id == believed_world.root.id


@needs_isaac_sim
def test_an_action_the_robot_cannot_carry_out_is_reported_with_its_kind_of_failure(
    spawned: HypotheticalWorldProcess, believed_world: World, believed_robot: PR2
) -> None:
    report = spawned.run_action(
        robot=believed_robot, action=driving_to(world=believed_world, x=2.6, y=2.0)
    )

    assert (report.succeeded, report.failure.failure_type) == (
        False,
        MotionMadeNoProgress,
    )
    assert type(report.failure.cause) is StalledTasks


@needs_isaac_sim
def test_an_action_run_in_the_process_moves_nothing_in_believed_world_or_mirror(
    spawned: HypotheticalWorldProcess,
    mirror: IsaacMirror,
    believed_world: World,
    believed_robot: PR2,
) -> None:
    believed_before = robot_place(world=believed_world, robot=believed_robot)
    mirrored_before = robot_place(world=mirror.world, robot=believed_robot)

    spawned.run_action(
        robot=believed_robot, action=driving_to(world=believed_world, x=1.2, y=2.3)
    )

    assert (
        robot_place(world=believed_world, robot=believed_robot),
        robot_place(world=mirror.world, robot=believed_robot),
    ) == (believed_before, mirrored_before)


@needs_isaac_sim
def test_a_hypothetical_world_spawned_anew_starts_as_the_mirror_is_again(
    spawned: HypotheticalWorldProcess,
    mirror: IsaacMirror,
    believed_world: World,
    believed_robot: PR2,
) -> None:
    drive = driving_to(world=believed_world, x=1.2, y=2.3)
    first = spawned.run_action(robot=believed_robot, action=drive)

    spawned.spawn_hypothetical_world(mirror=mirror)
    again = spawned.run_action(robot=believed_robot, action=drive)

    assert again.duration == pytest.approx(first.duration, abs=0.2)


# %% the process ending
@needs_isaac_sim
def test_an_action_sent_before_a_hypothetical_world_was_spawned_ends_the_process(
    believed_world: World, believed_robot: PR2
) -> None:
    process = HypotheticalWorldProcess.launch(
        interpreter=IsaacInterpreter.from_environment()
    )
    process.wait_until_ready()

    with pytest.raises(HypotheticalWorldProcessExited):
        process.run_action(
            robot=believed_robot, action=driving_to(world=believed_world, x=1.2, y=2.3)
        )
    assert NoHypotheticalWorldSpawned.__name__ in process.log_path.read_text()
    process.log_path.unlink()


@needs_isaac_sim
def test_a_stopped_process_ends_cleanly_and_leaves_no_output_behind() -> None:
    process = HypotheticalWorldProcess.launch(
        interpreter=IsaacInterpreter.from_environment()
    )
    process.wait_until_ready()

    process.stop()

    assert (process.process.returncode, process.log_path.exists()) == (0, False)
