"""
Plans tried side by side, each in a hypothetical world of its own in a worker process:

the PR2 moving its torso to each of its states below a slab in its way.
"""

from __future__ import annotations

import pytest
from coraplex.robot_plans.actions.base import Action
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction
from krrood_compute_resources.exceptions import NotEnoughMemoryForWorkers
from krrood_compute_resources.memory import BudgetedMemory, HostMemory
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.inner_world.action_trials import ActionTrial
from llm_reasoner.inner_world.mirror import PhysicsMirror
from llm_reasoner.inner_world.monitors import WatchedBodies
from llm_reasoner.inner_world.plan_batches import PlanBatch
from llm_reasoner.inner_world.trial_messages import PlansToTry


# %% plans below the slab
@pytest.fixture
def torso_plans() -> list[list[Action]]:
    """
    :return: Plans moving the torso to its raised, its lowered and its middle state, the
        last lowering it afterwards.
    """
    return [
        [MoveTorsoAction(torso_state=TorsoState.HIGH)],
        [MoveTorsoAction(torso_state=TorsoState.LOW)],
        [
            MoveTorsoAction(torso_state=TorsoState.MID),
            MoveTorsoAction(torso_state=TorsoState.LOW),
        ],
    ]


def budget_for_workers(*, workers: float) -> BudgetedMemory:
    """
    :return: The host's memory, of which as much may be used as this process takes up
        now, as many times as given.
    """
    return BudgetedMemory(
        memory=HostMemory(), budget_bytes=int(workers * HostMemory().in_use_bytes())
    )


def test_each_plan_of_a_batch_goes_as_it_goes_alone(
    lone_robot: PR2,
    lone_robot_mirror: PhysicsMirror,
    slab_above_the_lone_robot: Body,
    torso_plans: list[list[Action]],
):
    watched = WatchedBodies(bodies=[])
    batch = PlanBatch(mirror=lone_robot_mirror, memory=budget_for_workers(workers=10))

    tried_together = batch.try_plans(
        plans_to_try=PlansToTry(
            robot=lone_robot,
            watched=watched,
            self_collisions_avoided=False,
            plans=torso_plans,
        )
    )
    tried_alone = []
    for plan in torso_plans:
        with lone_robot_mirror.hypothetical_world() as hypothetical:
            tried_alone.append(
                ActionTrial(
                    hypothetical=hypothetical, robot=lone_robot, watched=watched
                ).try_plan(actions=plan)
            )

    assert [tried.evidence for tried in tried_together] == [
        tried.evidence for tried in tried_alone
    ]
    assert [len(tried.tried_actions) for tried in tried_together] == [
        len(tried.tried_actions) for tried in tried_alone
    ]


def test_no_plans_are_tried_by_no_worker(lone_robot, lone_robot_mirror):
    batch = PlanBatch(mirror=lone_robot_mirror)

    assert (
        batch.try_plans(
            plans_to_try=PlansToTry(
                robot=lone_robot,
                watched=WatchedBodies(bodies=[]),
                self_collisions_avoided=False,
                plans=[],
            )
        )
        == []
    )


# %% how many workers try them
def test_a_worker_tries_plans_for_as_much_memory_as_this_process_takes_up(
    lone_robot, lone_robot_mirror
):
    batch = PlanBatch(
        mirror=lone_robot_mirror,
        memory=budget_for_workers(workers=2.5),
    )

    assert batch.count_workers(number_of_plans=3) == 2


def test_no_more_workers_try_plans_than_allowed(lone_robot, lone_robot_mirror):
    batch = PlanBatch(
        mirror=lone_robot_mirror,
        memory=budget_for_workers(workers=10),
        max_workers=2,
    )

    assert batch.count_workers(number_of_plans=3) == batch.max_workers


def test_no_more_workers_try_plans_than_there_are_plans(lone_robot, lone_robot_mirror):
    batch = PlanBatch(
        mirror=lone_robot_mirror,
        memory=budget_for_workers(workers=10),
    )

    assert batch.count_workers(number_of_plans=1) == 1


def test_plans_are_not_tried_without_memory_for_one_worker(
    lone_robot, lone_robot_mirror
):
    batch = PlanBatch(
        mirror=lone_robot_mirror,
        memory=budget_for_workers(workers=0.5),
    )

    with pytest.raises(NotEnoughMemoryForWorkers):
        batch.count_workers(number_of_plans=3)
