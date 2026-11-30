"""
The NEEMs of a query to the inner world, stored and read back: the believed world of the
query and a NEEM for every plan tried for it, the PR2 moving its torso below a slab.
"""

from __future__ import annotations

import shutil
import socket
from datetime import datetime
from pathlib import Path

import pytest
import trimesh
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction
from krrood_compute_resources.memory import BudgetedMemory, HostMemory
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Mesh
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.inner_world.mirror import PhysicsMirror
from llm_reasoner.inner_world.monitors import WatchedBodies
from llm_reasoner.inner_world.physics_settings import (
    IsaacPhysicsSettings,
    MujocoPhysicsSettings,
)
from llm_reasoner.neems.code_versions import CodeVersion
from llm_reasoner.neems.query_neems import QueryNeem, TrialNeem
from llm_reasoner.neems.store import NeemStore
from llm_reasoner.inner_world.plan_batches import PlanBatch
from llm_reasoner.inner_world.trial_messages import PlansToTry
from llm_reasoner.inner_world.settling import (
    SettlingCheck,
    SettlingReport,
    UncommandedMotion,
)

from .box_worlds import BoxOnATable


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
        memory=BudgetedMemory(
            memory=HostMemory(), budget_bytes=10 * HostMemory().in_use_bytes()
        ),
    ).try_plans(
        plans_to_try=PlansToTry(
            robot=lone_robot,
            watched=WatchedBodies(bodies=[slab_above_the_lone_robot]),
            self_collisions_avoided=False,
            plans=plans,
        )
    )
    return QueryNeem(
        started_at=datetime(year=2026, month=11, day=30, hour=12),
        ended_at=datetime(year=2026, month=11, day=30, hour=12, minute=5),
        host_name=socket.gethostname(),
        code_version=CodeVersion.from_checkout(),
        mirror_physics_settings=lone_robot_mirror.physics_settings,
        trial_physics_settings=lone_robot_mirror.physics_settings,
        settling_report=SettlingReport(
            check=SettlingCheck(),
            uncommanded_motions=[
                UncommandedMotion(
                    degree_of_freedom_name=str(
                        pr2_world_copy.degrees_of_freedom[0].name
                    ),
                    displacement=0.2,
                )
            ],
        ),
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


def test_how_a_query_was_set_up_is_read_back(query_neem, read_back):
    assert (
        read_back.ended_at,
        read_back.host_name,
        read_back.code_version,
        read_back.mirror_physics_settings,
        read_back.trial_physics_settings,
    ) == (
        query_neem.ended_at,
        query_neem.host_name,
        query_neem.code_version,
        query_neem.mirror_physics_settings,
        query_neem.trial_physics_settings,
    )


def test_what_moved_while_nothing_was_commanded_is_read_back(query_neem, read_back):
    assert read_back.settling_report == query_neem.settling_report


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


# %% meshes exported by the recording process
def test_a_mesh_exported_by_the_recording_process_is_read_back_once_it_is_gone(
    box_on_a_table: BoxOnATable, neem_store: NeemStore
):
    """
    A mesh exported without a directory of its own lives only as long as the process
    that exported it, as SDT's meshes of decomposed or generated shapes do.
    """
    mesh = Mesh.from_trimesh(mesh=trimesh.creation.box(extents=(0.1, 0.2, 0.3)))
    exported_vertices = mesh.stored_mesh.vertices.copy()
    world = box_on_a_table.world
    with world.modify_world():
        world.add_connection(
            FixedConnection(
                parent=world.root,
                child=Body(
                    name=PrefixedName("exported"),
                    collision=ShapeCollection([mesh]),
                ),
            )
        )
    neem_store.record(
        neem=QueryNeem(
            started_at=datetime(year=2026, month=11, day=30, hour=12),
            ended_at=datetime(year=2026, month=11, day=30, hour=12, minute=5),
            host_name=socket.gethostname(),
            code_version=None,
            mirror_physics_settings=MujocoPhysicsSettings(),
            trial_physics_settings=MujocoPhysicsSettings(),
            settling_report=SettlingReport(check=SettlingCheck()),
            believed_world=world,
        )
    )
    # the exporting process ends
    shutil.rmtree(Path(mesh.filename).parent)

    (read,) = neem_store.read_query_neems()

    (read_mesh,) = read.believed_world.get_body_by_name("exported").collision
    assert read_mesh.stored_mesh.vertices == pytest.approx(exported_vertices)


# %% settings of another simulator
def test_the_settings_of_plans_tried_in_isaac_sim_are_read_back_as_isaac_sims(
    box_on_a_table: BoxOnATable, neem_store: NeemStore
):
    isaac_settings = IsaacPhysicsSettings()
    neem_store.record(
        neem=QueryNeem(
            started_at=datetime(year=2026, month=11, day=30, hour=12),
            ended_at=datetime(year=2026, month=11, day=30, hour=12, minute=5),
            host_name=socket.gethostname(),
            code_version=None,
            mirror_physics_settings=MujocoPhysicsSettings(),
            trial_physics_settings=isaac_settings,
            settling_report=SettlingReport(check=SettlingCheck()),
            believed_world=box_on_a_table.world,
        )
    )

    (read,) = neem_store.read_query_neems()

    assert read.trial_physics_settings == isaac_settings
