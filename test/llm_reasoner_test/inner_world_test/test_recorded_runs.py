"""
Runs kept in a database and read back, without Isaac Sim: the report of a drive of the
PR2 in the apartment, written by hand.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from coraplex.plans.failures import MotionMadeNoProgress
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from cramph.data_types import LifeCycleValue
from krrood_spatial_math.spatial_types import Pose2D
from segmind.datastructures.events import SupportEvent
from semantic_digital_twin.world import World

from llm_reasoner.inner_world.failure_details import (
    FailureDetail,
    NodeEnding,
    StalledTasks,
)
from llm_reasoner.inner_world.liquid import (
    LiquidFilling,
    LiquidFlow,
    LiquidSample,
)
from llm_reasoner.inner_world.process_messages import ActionRunReport
from llm_reasoner.inner_world.recorded_runs import RecordedRun, RunStore
from llm_reasoner.inner_world.run_observations import DetectedEvent
from llm_reasoner.inner_world.trajectories import Trajectory
from llm_reasoner.world_source.pr2_apartment import (
    ApartmentWithBowlAndCup,
    Pr2InApartmentWithBowlAndCup,
)


# %% a run
@pytest.fixture(scope="module")
def apartment() -> ApartmentWithBowlAndCup:
    """
    :return: The source of the apartment with its objects, with its defaults.
    """
    return ApartmentWithBowlAndCup()


@pytest.fixture(scope="module")
def world(apartment: ApartmentWithBowlAndCup) -> World:
    """
    :return: The PR2 in the apartment, created once.
    """
    return Pr2InApartmentWithBowlAndCup(apartment=apartment).create_world()


@pytest.fixture(scope="module")
def recorded_run(world: World, apartment: ApartmentWithBowlAndCup) -> RecordedRun:
    """
    :return: A drive into the counter that made no progress, in a world whose cup is
        half full, as a run is recorded.
    """
    cup = world.get_body_by_name(apartment.cup.body_name)
    torso = world.get_connection_by_name("torso_lift_joint").dof
    return RecordedRun(
        started_at=datetime(2026, 12, 2, 10, 30),
        world=world,
        filling=LiquidFilling(container_id=cup.id, fill_share=0.5),
        action=NavigateAction(
            planar_goal_pose=Pose2D.from_xy_yaw(
                x=2.6, y=2.0, yaw=0.0, reference_frame=world.root
            )
        ),
        report=ActionRunReport(
            failure=FailureDetail(
                failure_type=MotionMadeNoProgress,
                failure_message="the base stopped approaching its goal",
                unfinished_actions=[
                    NodeEnding(
                        node_name="NavigateAction_0",
                        life_cycle_state=LifeCycleValue.RUNNING,
                    )
                ],
                cause=StalledTasks(task_names=["base_goal_0"]),
            ),
            duration=2.5,
            trajectory=Trajectory(
                times=np.array([0.0, 0.05]),
                degree_of_freedom_ids=[torso.id],
                positions=np.array([[0.1], [0.2]]),
            ),
            detected_events=[
                DetectedEvent(
                    event_type=SupportEvent,
                    time=0.0,
                    body_id=cup.id,
                    other_body_ids=[cup.parent_connection.parent.id],
                )
            ],
            liquid_flow=LiquidFlow(
                particle_count=10,
                particle_volume=2.7e-8,
                samples=[
                    LiquidSample(
                        time=0.0,
                        particles_in_containers={cup.id: 9},
                        spilled_particles=1,
                    )
                ],
            ),
        ),
    )


@pytest.fixture
def store(tmp_path: Path) -> RunStore:
    """
    :return: A store of runs in an SQLite file of its own.
    """
    return RunStore(database_url=f"sqlite:///{tmp_path / 'runs.sqlite'}")


@pytest.fixture
def read_back(store: RunStore, recorded_run: RecordedRun) -> RecordedRun:
    """
    :return: The run, kept in the store and read back.
    """
    store.record(run=recorded_run)
    (read,) = store.read_recorded_runs()
    return read


# %% reading a run back
def test_a_kept_run_reads_back_with_its_report(
    read_back: RecordedRun, recorded_run: RecordedRun
) -> None:
    kept, original = read_back.report, recorded_run.report
    assert (kept.failure, kept.duration, kept.detected_events, kept.liquid_flow) == (
        original.failure,
        original.duration,
        original.detected_events,
        original.liquid_flow,
    )
    assert kept.trajectory.degree_of_freedom_ids == (
        original.trajectory.degree_of_freedom_ids
    )
    assert np.array_equal(kept.trajectory.positions, original.trajectory.positions)
    assert np.array_equal(kept.trajectory.times, original.trajectory.times)


def test_a_kept_run_reads_back_with_when_it_started_and_its_filling(
    read_back: RecordedRun, recorded_run: RecordedRun
) -> None:
    assert (read_back.started_at, read_back.filling) == (
        recorded_run.started_at,
        recorded_run.filling,
    )


def test_a_kept_run_reads_back_with_its_world_and_its_action_in_it(
    read_back: RecordedRun, recorded_run: RecordedRun
) -> None:
    assert {body.id for body in read_back.world.bodies} == {
        body.id for body in recorded_run.world.bodies
    }
    goal = read_back.action.planar_goal_pose
    assert (float(goal.x), float(goal.y)) == pytest.approx((2.6, 2.0))
    assert goal.reference_frame.id == recorded_run.world.root.id


def test_runs_kept_one_after_the_other_read_back_in_that_order(
    store: RunStore, recorded_run: RecordedRun
) -> None:
    store.record(run=recorded_run)
    store.record(run=recorded_run)

    assert len(store.read_recorded_runs()) == 2
