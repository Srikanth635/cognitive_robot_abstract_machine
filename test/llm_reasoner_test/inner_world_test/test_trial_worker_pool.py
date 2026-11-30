"""
A pool of MuJoCo workers trying batches of the lone PR2's plans below a slab: the plans
come back in their order, and the workers stay running from one batch to the next until
they grow too large.
"""

from __future__ import annotations

import os

import pytest
from coraplex.robot_plans.actions.base import Action
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction
from krrood_compute_resources.exceptions import NotEnoughMemoryForWorkers
from krrood_compute_resources.memory import BudgetedMemory, HostMemory
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Iterator

from llm_reasoner.inner_world.action_trials import TriedPlan
from llm_reasoner.inner_world.monitors import WatchedBodies
from llm_reasoner.inner_world.physics_settings import (
    IsaacPhysicsSettings,
    MujocoPhysicsSettings,
)
from llm_reasoner.inner_world.trial_messages import PlansToTry
from llm_reasoner.inner_world.trial_worker_modules import TrialWorkerModule
from llm_reasoner.inner_world.trial_worker_pool import TrialWorkerPool
from llm_reasoner.inner_world.trial_workers import (
    TrialWorkerEnvironmentVariable,
    WorkerInterpreter,
)


# %% the pool and its batches
def pool_of_mujoco_workers(**settings: float | BudgetedMemory) -> TrialWorkerPool:
    """
    :return: A pool of at most two MuJoCo workers under this interpreter, with the other
        settings given.
    """
    return TrialWorkerPool(
        interpreter=WorkerInterpreter.from_this_process(),
        module=TrialWorkerModule.MUJOCO,
        physics_settings=MujocoPhysicsSettings(),
        max_workers=2,
        **settings,
    )


@pytest.fixture
def pool() -> Iterator[TrialWorkerPool]:
    """
    :return: A pool of at most two MuJoCo workers, stopped after the test.
    """
    pool = pool_of_mujoco_workers()
    yield pool
    pool.stop()


def try_below_the_slab(
    *,
    pool: TrialWorkerPool,
    world: World,
    robot: PR2,
    slab: Body,
    plans: list[list[Action]],
) -> list[TriedPlan]:
    """
    :return: How the plans of the robot went, watching the slab.
    """
    return pool.try_plans(
        believed_world=world,
        plans_to_try=PlansToTry(
            robot=robot,
            watched=WatchedBodies(bodies=[slab]),
            self_collisions_avoided=False,
            plans=plans,
        ),
    )


def worker_process_ids(*, pool: TrialWorkerPool) -> list[int]:
    """
    :return: The process ids of the pool's running workers.
    """
    return [worker.process.pid for worker in pool.workers]


# %% batches of plans
def test_the_plans_of_a_batch_come_back_in_their_order(
    pool: TrialWorkerPool,
    pr2_world_copy: World,
    lone_robot: PR2,
    slab_above_the_lone_robot: Body,
) -> None:
    tried_plans = try_below_the_slab(
        pool=pool,
        world=pr2_world_copy,
        robot=lone_robot,
        slab=slab_above_the_lone_robot,
        plans=[
            [MoveTorsoAction(torso_state=TorsoState.LOW)],
            [
                MoveTorsoAction(torso_state=TorsoState.HIGH),
                MoveTorsoAction(torso_state=TorsoState.LOW),
            ],
            [
                MoveTorsoAction(torso_state=TorsoState.LOW),
                MoveTorsoAction(torso_state=TorsoState.LOW),
            ],
        ],
    )

    assert len(pool.workers) == pool.max_workers
    assert [
        (len(tried.tried_actions), tried.evidence is None) for tried in tried_plans
    ] == [(1, True), (1, False), (2, True)]


def test_the_workers_stay_running_from_one_batch_to_the_next(
    pool: TrialWorkerPool,
    pr2_world_copy: World,
    lone_robot: PR2,
    slab_above_the_lone_robot: Body,
) -> None:
    lowering_twice = [
        [MoveTorsoAction(torso_state=TorsoState.LOW)],
        [MoveTorsoAction(torso_state=TorsoState.LOW)],
    ]
    try_below_the_slab(
        pool=pool,
        world=pr2_world_copy,
        robot=lone_robot,
        slab=slab_above_the_lone_robot,
        plans=lowering_twice,
    )
    first_batch_workers = worker_process_ids(pool=pool)

    try_below_the_slab(
        pool=pool,
        world=pr2_world_copy,
        robot=lone_robot,
        slab=slab_above_the_lone_robot,
        plans=lowering_twice,
    )

    assert worker_process_ids(pool=pool) == first_batch_workers


def test_a_pool_tries_no_plans_without_starting_workers(
    pool: TrialWorkerPool, pr2_world_copy: World, lone_robot: PR2
) -> None:
    assert (
        pool.try_plans(
            believed_world=pr2_world_copy,
            plans_to_try=PlansToTry(
                robot=lone_robot,
                watched=WatchedBodies(bodies=[]),
                self_collisions_avoided=False,
                plans=[],
            ),
        ),
        pool.workers,
    ) == ([], [])


# %% the memory of the workers
def test_a_worker_grown_beyond_its_limit_is_stopped_after_the_batch(
    pr2_world_copy: World, lone_robot: PR2, slab_above_the_lone_robot: Body
) -> None:
    # below one, every worker counts as grown once its first job is done
    pool = pool_of_mujoco_workers(restart_growth_ratio=0.5)
    lowering = [[MoveTorsoAction(torso_state=TorsoState.LOW)]]
    try_below_the_slab(
        pool=pool,
        world=pr2_world_copy,
        robot=lone_robot,
        slab=slab_above_the_lone_robot,
        plans=lowering,
    )
    workers_after_the_first_batch = list(pool.workers)

    second_batch = try_below_the_slab(
        pool=pool,
        world=pr2_world_copy,
        robot=lone_robot,
        slab=slab_above_the_lone_robot,
        plans=lowering,
    )
    pool.stop()

    assert (workers_after_the_first_batch, second_batch[0].evidence) == ([], None)


def test_a_pool_without_memory_for_one_worker_is_refused(
    pr2_world_copy: World, lone_robot: PR2, slab_above_the_lone_robot: Body
) -> None:
    pool = pool_of_mujoco_workers(
        memory=BudgetedMemory(memory=HostMemory(), budget_bytes=0)
    )

    with pytest.raises(NotEnoughMemoryForWorkers):
        try_below_the_slab(
            pool=pool,
            world=pr2_world_copy,
            robot=lone_robot,
            slab=slab_above_the_lone_robot,
            plans=[[MoveTorsoAction(torso_state=TorsoState.LOW)]],
        )
    pool.stop()


def test_a_stopped_pool_ends_every_worker_cleanly(
    pool: TrialWorkerPool,
    pr2_world_copy: World,
    lone_robot: PR2,
    slab_above_the_lone_robot: Body,
) -> None:
    try_below_the_slab(
        pool=pool,
        world=pr2_world_copy,
        robot=lone_robot,
        slab=slab_above_the_lone_robot,
        plans=[
            [MoveTorsoAction(torso_state=TorsoState.LOW)],
            [MoveTorsoAction(torso_state=TorsoState.LOW)],
        ],
    )
    workers = list(pool.workers)

    pool.stop()

    assert ([worker.process.returncode for worker in workers], pool.workers) == (
        [0, 0],
        [],
    )


# %% a pool under Isaac Sim
@pytest.mark.skipif(
    not os.environ.get(TrialWorkerEnvironmentVariable.ISAAC_INTERPRETER),
    reason="no Python interpreter that runs Isaac Sim is named",
)
def test_a_worker_under_isaac_sim_stays_running_from_one_batch_to_the_next(
    pr2_world_copy: World, lone_robot: PR2, slab_above_the_lone_robot: Body
) -> None:
    pool = TrialWorkerPool(
        interpreter=WorkerInterpreter.from_environment(),
        module=TrialWorkerModule.ISAAC,
        physics_settings=IsaacPhysicsSettings(),
        max_workers=1,
    )
    lowering = [[MoveTorsoAction(torso_state=TorsoState.LOW)]]
    batches = []
    workers_after_each_batch = []
    for _ in range(2):
        batches.append(
            try_below_the_slab(
                pool=pool,
                world=pr2_world_copy,
                robot=lone_robot,
                slab=slab_above_the_lone_robot,
                plans=lowering,
            )
        )
        workers_after_each_batch.append(worker_process_ids(pool=pool))
    pool.stop()

    assert [batch[0].evidence for batch in batches] == [None, None]
    assert workers_after_each_batch[0] == workers_after_each_batch[1]
