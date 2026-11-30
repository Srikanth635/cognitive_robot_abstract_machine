"""
A hypothetical world rebuilt from a sent world and stepped by Isaac Sim's PhysX: the
lone PR2 parks its arms in it.

They need Isaac Sim, which starts once, headless, before its modules can be imported,
and are skipped where it is not installed.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("isaacsim")

from physics_simulators.isaac_application import IsaacApplication

IsaacApplication(headless=True).start()

from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from semantic_digital_twin.datastructures.definitions import StaticJointState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom
from typing_extensions import Iterator

from llm_reasoner.inner_world.action_trials import ActionTrial, TriedAction
from llm_reasoner.inner_world.isaac_hypothetical_world import IsaacHypotheticalWorld
from llm_reasoner.inner_world.monitors import WatchedBodies
from llm_reasoner.inner_world.physics_settings import IsaacPhysicsSettings
from llm_reasoner.inner_world.serialized_world import SerializedWorld

from ...conftest import world_with_urdf_factory
from .joint_limits import ranges_beyond_limits


# %% the lone robot, sent to Isaac Sim
@pytest.fixture(scope="module")
def sent_world() -> World:
    """
    :return: The PR2 in a world of its own, the world that is sent.
    """
    return world_with_urdf_factory(PR2)


@pytest.fixture(scope="module")
def lone_robot(sent_world: World) -> PR2:
    """
    :return: The PR2 of the sent world.
    """
    (robot,) = sent_world.get_semantic_annotations_by_type(PR2)
    return robot


@pytest.fixture(scope="module")
def isaac_world(sent_world: World) -> Iterator[IsaacHypotheticalWorld]:
    """
    :return: The sent world rebuilt under Isaac Sim, stopped after the tests.
    """
    hypothetical = IsaacHypotheticalWorld.from_serialized_world(
        serialized_world=SerializedWorld.from_world(world=sent_world),
        physics_settings=IsaacPhysicsSettings(),
    )
    yield hypothetical
    hypothetical.stop()


@pytest.fixture(scope="module")
def sent_positions(sent_world: World) -> list[float]:
    """
    :return: The positions of the sent world before anything was tried.
    """
    return list(sent_world.state.positions)


@pytest.fixture(scope="module")
def parking_the_arms(
    isaac_world: IsaacHypotheticalWorld, lone_robot: PR2, sent_positions: list[float]
) -> TriedAction:
    """
    :return: How parking both arms of the lone robot went under Isaac Sim.
    """
    return ActionTrial(
        hypothetical=isaac_world, robot=lone_robot, watched=WatchedBodies(bodies=[])
    ).try_action(action=ParkArmsAction(arms=lone_robot.all_arms))


# %% the rebuilt world
def test_the_world_under_isaac_sim_has_the_bodies_of_the_sent_world_and_its_root(
    isaac_world: IsaacHypotheticalWorld, sent_world: World
) -> None:
    assert {body.id for body in isaac_world.world.bodies} == {
        body.id for body in sent_world.bodies
    } | {isaac_world.world.root.id}


# %% parking the arms
def reachable_target(
    *, degree_of_freedom: DegreeOfFreedom, target: float, reached: float
) -> float:
    """
    :return: The target held within the limits of the degree of freedom; for one that
        turns without limits, the turn equal to the target nearest the reached position.
    """
    lower = degree_of_freedom.limits.lower.position
    upper = degree_of_freedom.limits.upper.position
    if lower is None or upper is None:
        return target + math.tau * round((reached - target) / math.tau)
    return min(max(target, lower), upper)


def test_the_arms_park_as_far_as_their_limits_allow_under_isaac_sim(
    parking_the_arms: TriedAction, lone_robot: PR2
) -> None:
    reachable_targets = {}
    final_positions = {}
    for arm in lone_robot.all_arms:
        park_state = arm.get_joint_state_by_type(StaticJointState.PARK)
        for connection, target in zip(park_state.connections, park_state.target_values):
            name = str(connection.dof.name)
            final_positions[name] = float(
                parking_the_arms.trajectory.degree_of_freedom_positions(name=name)[-1]
            )
            reachable_targets[name] = reachable_target(
                degree_of_freedom=connection.dof,
                target=target,
                reached=final_positions[name],
            )

    assert parking_the_arms.evidence is None
    assert final_positions == pytest.approx(reachable_targets, abs=0.02)


def test_the_arms_park_in_the_world_under_isaac_sim_alone(
    parking_the_arms: TriedAction, sent_world: World, sent_positions: list[float]
) -> None:
    assert list(sent_world.state.positions) == sent_positions


def test_every_joint_stays_within_its_limits_while_the_arms_park_under_isaac_sim(
    parking_the_arms: TriedAction, sent_world: World
) -> None:
    # the tolerance the MuJoCo trials allow
    assert (
        ranges_beyond_limits(
            trajectory=parking_the_arms.trajectory, world=sent_world, tolerance=0.01
        )
        == {}
    )
