"""
Actions of the PR2 run in a hypothetical world of the apartment under Isaac Sim: the
robot carries them out there, the run says how it went, and the believed world stays as
it is.

The tests need Isaac Sim, which starts once, headless, before its modules can be
imported, and are skipped where it is not installed.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("isaacsim")

from physics_simulators.isaac_application import IsaacApplication

IsaacApplication(headless=True).start()

from coraplex.plans.failures import MotionMadeNoProgress
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction
from cramph.data_types import LifeCycleValue
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Pose2D
from segmind.datastructures.events import (
    StopTranslationEvent,
    SupportEvent,
    TranslationEvent,
)
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Iterator

from llm_reasoner.inner_world.action_runs import ActionRunner
from llm_reasoner.inner_world.failure_details import NodeEnding, StalledTasks
from llm_reasoner.inner_world.isaac_hypothetical_world import IsaacHypotheticalWorld
from llm_reasoner.inner_world.isaac_mirror import IsaacMirror
from llm_reasoner.inner_world.liquid import LiquidFilling, LiquidFlow
from llm_reasoner.inner_world.physics_readiness import PhysicsReadiness
from llm_reasoner.world_source.pr2_apartment import (
    ApartmentWithBowlAndCup,
    Pr2InApartmentWithBowlAndCup,
)

from .placements import lifted_milk


# %% the robot acting in a hypothetical world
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


@pytest.fixture
def runner(hypothetical: IsaacHypotheticalWorld, believed_robot: PR2) -> ActionRunner:
    """
    :return: What runs actions of the robot in the hypothetical world.
    """
    return ActionRunner(hypothetical=hypothetical, robot=believed_robot)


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


# %% an action that succeeds
def test_the_robot_drives_where_a_navigation_sends_it(
    runner: ActionRunner, hypothetical: IsaacHypotheticalWorld, believed_world: World
) -> None:
    run = runner.run_action(action=driving_to(world=believed_world, x=1.2, y=2.3))

    assert run.outcome.succeeded
    assert robot_place(world=hypothetical.world, robot=runner.robot) == pytest.approx(
        [1.2, 2.3], abs=0.01
    )


def test_a_run_says_how_long_its_action_took(
    runner: ActionRunner, believed_world: World
) -> None:
    run = runner.run_action(action=driving_to(world=believed_world, x=1.2, y=2.3))

    assert 0.5 < run.duration < 10.0


def test_the_action_given_is_left_as_it_is_and_a_copy_of_it_is_run(
    runner: ActionRunner, believed_world: World
) -> None:
    given = driving_to(world=believed_world, x=1.2, y=2.3)

    run = runner.run_action(action=given)

    assert run.action is not given
    assert (type(run.action), run.action.planar_goal_pose.to_np().tolist()) == (
        type(given),
        given.planar_goal_pose.to_np().tolist(),
    )


def test_an_action_run_in_a_hypothetical_world_moves_nothing_in_believed_world_or_mirror(
    runner: ActionRunner, mirror: IsaacMirror, believed_world: World
) -> None:
    believed_before = robot_place(world=believed_world, robot=runner.robot)
    mirrored_before = robot_place(world=mirror.world, robot=runner.robot)

    runner.run_action(action=driving_to(world=believed_world, x=1.2, y=2.3))

    assert (
        robot_place(world=believed_world, robot=runner.robot),
        robot_place(world=mirror.world, robot=runner.robot),
    ) == (believed_before, mirrored_before)


# %% where everything was
def test_the_trajectory_of_a_run_spans_the_action_from_its_start_to_its_end(
    runner: ActionRunner, hypothetical: IsaacHypotheticalWorld, believed_world: World
) -> None:
    run = runner.run_action(action=driving_to(world=believed_world, x=1.2, y=2.3))

    world = hypothetical.world
    assert (run.trajectory.times[0], run.trajectory.times[-1]) == (0.0, run.duration)
    assert run.trajectory.positions[-1] == pytest.approx(
        [
            world.state[dof_id].position
            for dof_id in run.trajectory.degree_of_freedom_ids
        ]
    )


def test_the_trajectory_of_a_drive_holds_the_way_the_base_went(
    runner: ActionRunner, believed_world: World
) -> None:
    run = runner.run_action(action=driving_to(world=believed_world, x=1.2, y=2.3))

    sideways = run.trajectory.degree_of_freedom_positions(
        degree_of_freedom=runner.robot.drive.y
    )
    assert (sideways[0], sideways[-1]) == pytest.approx((2.0, 2.3), abs=0.01)
    assert (sideways[1:] >= sideways[:-1] - 0.001).all()


# %% the world settling first
def test_the_world_is_left_to_settle_before_an_action_starts(
    lifted_milk: Body,
    runner: ActionRunner,
    hypothetical: IsaacHypotheticalWorld,
    apartment: ApartmentWithBowlAndCup,
) -> None:
    milk = hypothetical.world.get_body_by_name(apartment.apartment.milk.body_name)
    height_before = float(milk.global_pose.z)

    run = runner.run_action(action=MoveTorsoAction(torso_state=TorsoState.LOW))

    assert run.outcome.succeeded
    assert height_before - float(milk.global_pose.z) == pytest.approx(0.0155, abs=0.003)


# %% actions one after the other
def test_an_action_starts_where_the_one_before_left_the_robot(
    runner: ActionRunner, hypothetical: IsaacHypotheticalWorld, believed_world: World
) -> None:
    first = runner.run_action(action=driving_to(world=believed_world, x=1.2, y=2.3))
    second = runner.run_action(action=driving_to(world=believed_world, x=1.2, y=2.1))

    assert (first.outcome.succeeded, second.outcome.succeeded) == (True, True)
    assert robot_place(world=hypothetical.world, robot=runner.robot) == pytest.approx(
        [1.2, 2.1], abs=0.01
    )


# %% what happened during a run
@pytest.fixture
def lifted_cup(
    believed_world: World, apartment: ApartmentWithBowlAndCup
) -> Iterator[Body]:
    """
    :return: The cup of the believed world, held 10 cm above where it rests and put
        back after the test.
    """
    cup = believed_world.get_body_by_name(apartment.cup.body_name)
    resting = cup.parent_connection.origin
    cup.parent_connection.origin = HomogeneousTransformationMatrix.from_xyz_rpy(
        x=apartment.cup.x,
        y=apartment.cup.y,
        z=apartment.cup.z + 0.1,
        reference_frame=cup.parent_connection.parent,
    )
    yield cup
    cup.parent_connection.origin = resting


def test_objects_resting_at_the_start_of_a_run_are_reported_as_supported(
    runner: ActionRunner, believed_world: World
) -> None:
    run = runner.run_action(action=driving_to(world=believed_world, x=1.2, y=2.3))

    supported_at_the_start = {
        event.body_id
        for event in run.detected_events
        if event.event_type is SupportEvent and event.time == 0.0
    }
    assert supported_at_the_start == {
        body.id for body in PhysicsReadiness(world=believed_world).free_objects()
    }


def test_a_cup_falling_during_a_run_is_reported_as_moving_and_then_stopping(
    lifted_cup: Body,
    mirror: IsaacMirror,
    believed_robot: PR2,
    believed_world: World,
    tmp_path: Path,
) -> None:
    hypothetical = IsaacHypotheticalWorld.from_mirror(
        mirror=mirror, scene_directory=tmp_path
    )
    runner = ActionRunner(
        hypothetical=hypothetical, robot=believed_robot, settling_time=timedelta(0)
    )

    run = runner.run_action(action=driving_to(world=believed_world, x=1.2, y=2.3))
    hypothetical.stop()

    motions_of_the_cup = [
        event.event_type
        for event in run.detected_events
        if event.body_id == lifted_cup.id
        and event.event_type in (TranslationEvent, StopTranslationEvent)
    ]
    assert motions_of_the_cup == [TranslationEvent, StopTranslationEvent]


def test_every_event_of_a_run_happens_within_it(
    runner: ActionRunner, believed_world: World
) -> None:
    run = runner.run_action(action=driving_to(world=believed_world, x=1.2, y=2.3))

    assert all(0.0 <= event.time <= run.duration for event in run.detected_events)


# %% where the liquid was during a run
def liquid_run_flow(
    *, mirror: IsaacMirror, robot: PR2, world: World, cup: Body, scene_directory: Path
) -> tuple[LiquidFlow, float]:
    """
    :return: Where the liquid of a hypothetical world whose cup is filled to half went
        while the robot drove, and how long the drive took.
    """
    hypothetical = IsaacHypotheticalWorld.from_mirror(
        mirror=mirror,
        scene_directory=scene_directory,
        filling=LiquidFilling(container_id=cup.id, fill_share=0.5),
    )
    run = ActionRunner(hypothetical=hypothetical, robot=robot).run_action(
        action=driving_to(world=world, x=1.2, y=2.3)
    )
    hypothetical.stop()
    return run.liquid_flow, run.duration


@pytest.fixture
def tipped_cup(
    believed_world: World, apartment: ApartmentWithBowlAndCup
) -> Iterator[Body]:
    """
    :return: The cup of the believed world, turned three quarters over with its opening
        facing down, above where it stands, put back after the test.
    """
    cup = believed_world.get_body_by_name(apartment.cup.body_name)
    standing = cup.parent_connection.origin
    cup.parent_connection.origin = HomogeneousTransformationMatrix.from_xyz_rpy(
        x=apartment.cup.x,
        y=apartment.cup.y,
        z=apartment.cup.z + 0.06,
        roll=3 * np.pi / 4,
        reference_frame=cup.parent_connection.parent,
    )
    yield cup
    cup.parent_connection.origin = standing


def test_liquid_in_the_cup_stays_there_while_the_robot_drives(
    mirror: IsaacMirror,
    believed_robot: PR2,
    believed_world: World,
    apartment: ApartmentWithBowlAndCup,
    tmp_path: Path,
) -> None:
    cup = believed_world.get_body_by_name(apartment.cup.body_name)

    flow, duration = liquid_run_flow(
        mirror=mirror,
        robot=believed_robot,
        world=believed_world,
        cup=cup,
        scene_directory=tmp_path,
    )

    last = flow.samples[-1]
    assert (flow.samples[0].time, last.time) == (0.0, duration)
    assert last.particles_in_containers[cup.id] / flow.particle_count >= 0.99


def test_liquid_of_a_cup_turned_over_is_reported_as_spilled(
    tipped_cup: Body,
    mirror: IsaacMirror,
    believed_robot: PR2,
    believed_world: World,
    tmp_path: Path,
) -> None:
    flow, _ = liquid_run_flow(
        mirror=mirror,
        robot=believed_robot,
        world=believed_world,
        cup=tipped_cup,
        scene_directory=tmp_path,
    )

    assert flow.samples[-1].spilled_particles / flow.particle_count >= 0.5


def test_a_run_in_a_world_without_liquid_has_no_liquid_flow(
    runner: ActionRunner, believed_world: World
) -> None:
    run = runner.run_action(action=driving_to(world=believed_world, x=1.2, y=2.3))

    assert run.liquid_flow is None


# %% an action that fails
def test_a_drive_into_the_counter_is_reported_as_making_no_progress(
    runner: ActionRunner, hypothetical: IsaacHypotheticalWorld, believed_world: World
) -> None:
    into_the_counter = driving_to(world=believed_world, x=2.6, y=2.0)

    run = runner.run_action(action=into_the_counter)

    assert not run.outcome.succeeded
    assert type(run.outcome.failure) is MotionMadeNoProgress
    assert robot_place(world=hypothetical.world, robot=runner.robot)[0] < 2.0


def test_a_drive_that_made_no_progress_names_the_tasks_that_stalled(
    runner: ActionRunner, believed_world: World
) -> None:
    run = runner.run_action(action=driving_to(world=believed_world, x=2.6, y=2.0))

    stalled = run.outcome.failure.no_progress.stalled_tasks
    assert run.failure_detail.cause == StalledTasks(
        task_names=[task.unique_name for task in stalled]
    )
    assert run.failure_detail.failure_type is MotionMadeNoProgress


def test_a_failed_run_names_the_action_that_did_not_finish(
    runner: ActionRunner, believed_world: World
) -> None:
    run = runner.run_action(action=driving_to(world=believed_world, x=2.6, y=2.0))

    assert run.failure_detail.unfinished_actions == [
        NodeEnding(
            node_name=run.action.unique_name,
            life_cycle_state=run.action.life_cycle_state,
        )
    ]
    assert run.action.life_cycle_state != LifeCycleValue.SUCCEEDED


def test_a_run_that_succeeded_has_no_failure_detail(
    runner: ActionRunner, believed_world: World
) -> None:
    run = runner.run_action(action=driving_to(world=believed_world, x=1.2, y=2.3))

    assert run.failure_detail is None
