"""
The NEEMs of a query to the inner world, stored and read back: the believed world of the
query and a NEEM for every plan tried for it, the PR2 moving its torso below a slab.
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import pytest
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction
from krrood_compute_resources.memory import BudgetedMemory, HostMemory
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.inner_world.mirror import PhysicsMirror
from llm_reasoner.inner_world.monitors import WatchedBodies
from llm_reasoner.inner_world.neems import NeemStore, QueryNeem, TrialNeem
from llm_reasoner.inner_world.plan_batches import PlanBatch


# %% the database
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


# %% a recorded query
@pytest.fixture
def query_neem(
    pr2_world_copy: World,
    lone_robot: PR2,
    lone_robot_mirror: PhysicsMirror,
    slab_above_the_lone_robot: Body,
) -> QueryNeem:
    """
    :return: The NEEM of a query for which raising the torso and lowering it were tried
        in two rounds.
    """
    plans = [
        [MoveTorsoAction(torso_state=TorsoState.HIGH)],
        [MoveTorsoAction(torso_state=TorsoState.LOW)],
    ]
    tried_plans = PlanBatch(
        mirror=lone_robot_mirror,
        robot=lone_robot,
        watched=WatchedBodies(bodies=[slab_above_the_lone_robot]),
        memory=BudgetedMemory(
            memory=HostMemory(), budget_bytes=10 * HostMemory().in_use_bytes()
        ),
    ).try_plans(plans=plans)
    return QueryNeem(
        started_at=datetime(year=2026, month=11, day=30, hour=12),
        believed_world=pr2_world_copy,
        trials=[
            TrialNeem(
                trial_round=trial_round,
                actions=plan,
                reason=f"move the torso to {plan[0].torso_state.name}",
                tried_plan=tried_plan,
            )
            for trial_round, plan, tried_plan in zip(
                [1, 2], plans, tried_plans, strict=True
            )
        ],
    )


@pytest.fixture
def read_back(query_neem: QueryNeem, neem_store: NeemStore) -> QueryNeem:
    """
    :return: The NEEM of the query as read back after it was recorded.
    """
    neem_store.record(neem=query_neem)
    (read,) = neem_store.read_query_neems()
    return read


# %% what is read back
def test_a_query_is_read_back_with_when_it_started(query_neem, read_back):
    assert read_back.started_at == query_neem.started_at


def test_every_plan_tried_is_read_back_with_its_round_and_reason(query_neem, read_back):
    assert [(trial.trial_round, trial.reason) for trial in read_back.trials] == [
        (trial.trial_round, trial.reason) for trial in query_neem.trials
    ]


def test_the_actions_of_a_plan_are_read_back_with_their_parameters(
    query_neem, read_back
):
    assert [
        [action.torso_state for action in trial.actions] for trial in read_back.trials
    ] == [
        [action.torso_state for action in trial.actions] for trial in query_neem.trials
    ]


def test_how_a_plan_went_is_read_back_as_it_was_tried(query_neem, read_back):
    assert [trial.tried_plan for trial in read_back.trials] == [
        trial.tried_plan for trial in query_neem.trials
    ]


def test_the_believed_world_of_the_query_is_read_back(query_neem, read_back):
    assert {body.name for body in read_back.believed_world.bodies} == {
        body.name for body in query_neem.believed_world.bodies
    }
