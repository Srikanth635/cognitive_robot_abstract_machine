"""
Plans of the lone PR2 tried by worker processes of their own: in MuJoCo under this
interpreter, and under Isaac Sim where an interpreter that runs it is named.
"""

from __future__ import annotations

import os

import pytest
from coraplex.plans.failures import MotionMadeNoProgress
from coraplex.robot_plans.actions.base import Action
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Iterator

from llm_reasoner.inner_world.action_trials import TriedPlan
from llm_reasoner.inner_world.entity_referencing_pickle import EntityReferencingPickle
from llm_reasoner.inner_world.exceptions import (
    ReferencedEntityMissing,
    TrialWorkerBusy,
    TrialWorkerExited,
    TrialWorkerNotReady,
)
from llm_reasoner.inner_world.monitors import WatchedBodies
from llm_reasoner.inner_world.physics_settings import (
    IsaacPhysicsSettings,
    MujocoPhysicsSettings,
    PhysicsSettings,
)
from llm_reasoner.inner_world.serialized_world import SerializedWorld
from llm_reasoner.inner_world.trial_messages import PlansToTry, PlanTrialJob
from llm_reasoner.inner_world.trial_worker_modules import TrialWorkerModule
from llm_reasoner.inner_world.trial_workers import (
    TrialWorkerEnvironmentVariable,
    TrialWorkerProcess,
    WorkerInterpreter,
)

from .box_worlds import BoxOnATable
from .test_action_trials import torso_targets


# %% jobs and their outcomes
def job_of(
    *,
    world: World,
    robot: PR2,
    plans: list[list[Action]],
    watched: list[Body],
    physics_settings: PhysicsSettings,
) -> PlanTrialJob:
    """
    :return: A job trying the plans of the robot in the world, watching the bodies.
    """
    return PlanTrialJob(
        believed_world=SerializedWorld.from_world(world=world),
        physics_settings=physics_settings,
        plans_to_try=EntityReferencingPickle.from_object(
            written=PlansToTry(
                robot=robot,
                watched=WatchedBodies(bodies=watched),
                self_collisions_avoided=False,
                plans=plans,
            )
        ),
    )


def final_torso_positions(
    *, tried: TriedPlan, robot: PR2, world: World
) -> dict[str, float]:
    """
    :return: Where the torso's joints of the robot of the world were at the end of the
        plan, by joint name.
    """
    return {
        name: float(
            tried.tried_actions[-1].trajectory.degree_of_freedom_positions(
                name=str(world.get_connection_by_name(name).dof.name)
            )[-1]
        )
        for name in torso_targets(robot=robot, state=TorsoState.HIGH)
    }


def raising_the_torso() -> list[Action]:
    """
    :return: A plan raising the torso.
    """
    return [MoveTorsoAction(torso_state=TorsoState.HIGH)]


# %% a worker in MuJoCo
@pytest.fixture(scope="module")
def mujoco_worker() -> Iterator[TrialWorkerProcess]:
    """
    :return: A worker trying plans in MuJoCo under this interpreter, stopped after the
        tests.
    """
    worker = TrialWorkerProcess.launch(
        interpreter=WorkerInterpreter.from_this_process(),
        module=TrialWorkerModule.MUJOCO,
    )
    worker.wait_until_ready()
    yield worker
    worker.stop()


def test_a_worker_raises_the_torso_of_the_lone_robot(
    mujoco_worker: TrialWorkerProcess, pr2_world_copy: World, lone_robot: PR2
) -> None:
    mujoco_worker.send(
        job=job_of(
            world=pr2_world_copy,
            robot=lone_robot,
            plans=[raising_the_torso()],
            watched=[],
            physics_settings=MujocoPhysicsSettings(),
        )
    )

    (tried,) = mujoco_worker.receive_tried_plans(believed_world=pr2_world_copy)

    assert tried.evidence is None
    assert final_torso_positions(
        tried=tried, robot=lone_robot, world=pr2_world_copy
    ) == pytest.approx(torso_targets(robot=lone_robot, state=TorsoState.HIGH), abs=0.02)


def test_a_plan_kept_from_what_is_in_its_way_fails_in_a_worker(
    mujoco_worker: TrialWorkerProcess,
    pr2_world_copy: World,
    lone_robot: PR2,
    slab_above_the_lone_robot: Body,
) -> None:
    mujoco_worker.send(
        job=job_of(
            world=pr2_world_copy,
            robot=lone_robot,
            plans=[
                [
                    MoveTorsoAction(torso_state=TorsoState.HIGH),
                    MoveTorsoAction(torso_state=TorsoState.LOW),
                ]
            ],
            watched=[slab_above_the_lone_robot],
            physics_settings=MujocoPhysicsSettings(),
        )
    )

    (tried,) = mujoco_worker.receive_tried_plans(believed_world=pr2_world_copy)

    assert len(tried.tried_actions) == 1
    assert tried.evidence.failure_kind == MotionMadeNoProgress.__name__


def test_a_worker_sends_how_every_plan_of_a_job_went_in_their_order(
    mujoco_worker: TrialWorkerProcess,
    pr2_world_copy: World,
    lone_robot: PR2,
    slab_above_the_lone_robot: Body,
) -> None:
    mujoco_worker.send(
        job=job_of(
            world=pr2_world_copy,
            robot=lone_robot,
            plans=[
                [MoveTorsoAction(torso_state=TorsoState.LOW)],
                [
                    MoveTorsoAction(torso_state=TorsoState.HIGH),
                    MoveTorsoAction(torso_state=TorsoState.LOW),
                ],
            ],
            watched=[slab_above_the_lone_robot],
            physics_settings=MujocoPhysicsSettings(),
        )
    )

    tried_plans = mujoco_worker.receive_tried_plans(believed_world=pr2_world_copy)

    assert [
        (len(tried.tried_actions), tried.evidence is None) for tried in tried_plans
    ] == [(1, True), (1, False)]


def test_a_job_sent_before_the_results_of_the_one_before_is_refused(
    mujoco_worker: TrialWorkerProcess, pr2_world_copy: World, lone_robot: PR2
) -> None:
    job = job_of(
        world=pr2_world_copy,
        robot=lone_robot,
        plans=[raising_the_torso()],
        watched=[],
        physics_settings=MujocoPhysicsSettings(),
    )
    mujoco_worker.send(job=job)

    with pytest.raises(TrialWorkerBusy):
        mujoco_worker.send(job=job)
    mujoco_worker.receive_tried_plans(believed_world=pr2_world_copy)


# %% a worker ending
@pytest.fixture
def worker_of_one_test() -> TrialWorkerProcess:
    """
    :return: A worker trying plans in MuJoCo under this interpreter, ready for jobs.
    """
    worker = TrialWorkerProcess.launch(
        interpreter=WorkerInterpreter.from_this_process(),
        module=TrialWorkerModule.MUJOCO,
    )
    worker.wait_until_ready()
    return worker


def test_a_worker_ending_before_sending_how_a_plan_went_is_reported(
    worker_of_one_test: TrialWorkerProcess, pr2_world_copy: World, lone_robot: PR2
) -> None:
    box_world = BoxOnATable.build().world
    job = job_of(
        world=pr2_world_copy,
        robot=lone_robot,
        plans=[raising_the_torso()],
        watched=[],
        physics_settings=MujocoPhysicsSettings(),
    )
    worker_of_one_test.send(
        job=PlanTrialJob(
            believed_world=SerializedWorld.from_world(world=box_world),
            physics_settings=job.physics_settings,
            plans_to_try=job.plans_to_try,
        )
    )

    with pytest.raises(TrialWorkerExited):
        worker_of_one_test.receive_tried_plans(believed_world=pr2_world_copy)
    assert ReferencedEntityMissing.__name__ in worker_of_one_test.log_path.read_text()
    worker_of_one_test.log_path.unlink()


def test_a_job_sent_before_the_worker_is_ready_is_refused(
    pr2_world_copy: World, lone_robot: PR2
) -> None:
    worker = TrialWorkerProcess.launch(
        interpreter=WorkerInterpreter.from_this_process(),
        module=TrialWorkerModule.MUJOCO,
    )

    with pytest.raises(TrialWorkerNotReady):
        worker.send(
            job=job_of(
                world=pr2_world_copy,
                robot=lone_robot,
                plans=[raising_the_torso()],
                watched=[],
                physics_settings=MujocoPhysicsSettings(),
            )
        )
    worker.wait_until_ready()
    worker.stop()


def test_a_stopped_worker_ends_cleanly(worker_of_one_test: TrialWorkerProcess) -> None:
    worker_of_one_test.stop()

    assert worker_of_one_test.process.returncode == 0


# %% a worker under Isaac Sim
@pytest.mark.skipif(
    not os.environ.get(TrialWorkerEnvironmentVariable.ISAAC_INTERPRETER),
    reason="no Python interpreter that runs Isaac Sim is named",
)
def test_a_worker_under_isaac_sim_raises_the_torso_of_the_lone_robot(
    pr2_world_copy: World, lone_robot: PR2
) -> None:
    worker = TrialWorkerProcess.launch(
        interpreter=WorkerInterpreter.from_environment(),
        module=TrialWorkerModule.ISAAC,
    )
    worker.wait_until_ready()
    worker.send(
        job=job_of(
            world=pr2_world_copy,
            robot=lone_robot,
            plans=[raising_the_torso()],
            watched=[],
            physics_settings=IsaacPhysicsSettings(),
        )
    )

    (tried,) = worker.receive_tried_plans(believed_world=pr2_world_copy)
    worker.stop()

    assert tried.evidence is None
    assert final_torso_positions(
        tried=tried, robot=lone_robot, world=pr2_world_copy
    ) == pytest.approx(torso_targets(robot=lone_robot, state=TorsoState.HIGH), abs=0.02)


@pytest.mark.skipif(
    not os.environ.get(TrialWorkerEnvironmentVariable.ISAAC_INTERPRETER),
    reason="no Python interpreter that runs Isaac Sim is named",
)
def test_a_worker_under_isaac_sim_tries_a_job_again_as_it_did_first(
    pr2_world_copy: World, lone_robot: PR2
) -> None:
    worker = TrialWorkerProcess.launch(
        interpreter=WorkerInterpreter.from_environment(),
        module=TrialWorkerModule.ISAAC,
    )
    worker.wait_until_ready()
    job = job_of(
        world=pr2_world_copy,
        robot=lone_robot,
        plans=[raising_the_torso()],
        watched=[],
        physics_settings=IsaacPhysicsSettings(),
    )
    tried_each_time = []
    for _ in range(2):
        worker.send(job=job)
        (tried,) = worker.receive_tried_plans(believed_world=pr2_world_copy)
        tried_each_time.append(tried)
    worker.stop()

    first, again = tried_each_time
    assert again.evidence == first.evidence
    assert (
        again.tried_actions[-1].trajectory.first_divergence(
            other=first.tried_actions[-1].trajectory
        )
        is None
    )
