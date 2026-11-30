"""
A hypothetical world rebuilt from a sent world and stepped by Isaac Sim's PhysX: the
lone PR2 parks its arms in it, and again once the world is rewound.

They need Isaac Sim, which starts once, headless, before its modules can be imported,
and are skipped where it is not installed.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta

import pytest

pytest.importorskip("isaacsim")

from physics_simulators.isaac_application import IsaacApplication

IsaacApplication(headless=True).start()

from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from semantic_digital_twin.datastructures.definitions import StaticJointState
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom
from typing_extensions import Iterator

from llm_reasoner.inner_world.action_trials import ActionTrial, TriedAction
from llm_reasoner.inner_world.isaac_hypothetical_world import IsaacHypotheticalWorld
from llm_reasoner.inner_world.monitors import WatchedBodies
from llm_reasoner.inner_world.physics_settings import IsaacPhysicsSettings
from llm_reasoner.inner_world.serialized_world import ReceivedWorld, SerializedWorld
from llm_reasoner.inner_world.world_correspondence import WorldCorrespondence

from ...conftest import world_with_urdf_factory
from .box_worlds import BoxOnATable
from .container_openings import is_closed
from .joint_limits import ranges_beyond_limits
from .unservoed_joints import unservoed_joint_travel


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


def test_the_joints_no_servo_drives_stay_put_while_the_arms_park_under_isaac_sim(
    parking_the_arms: TriedAction, sent_world: World
) -> None:
    travel = unservoed_joint_travel(
        trajectory=parking_the_arms.trajectory, world=sent_world
    )

    # the tolerance the MuJoCo trials allow
    assert travel == pytest.approx(dict.fromkeys(travel, 0.0), abs=0.01)


# %% rewinding
def received(*, world: World) -> ReceivedWorld:
    """
    :return: The world as another process receives it.
    """
    return ReceivedWorld.from_sent(sent=SerializedWorld.from_world(world=world))


def parking_tried_in(
    *, hypothetical: IsaacHypotheticalWorld, robot: PR2
) -> TriedAction:
    """
    :return: How parking both arms of the robot went in the hypothetical world.
    """
    return ActionTrial(
        hypothetical=hypothetical, robot=robot, watched=WatchedBodies(bodies=[])
    ).try_action(action=ParkArmsAction(arms=robot.all_arms))


@pytest.fixture
def world_built_anew(sent_world: World) -> Iterator[IsaacHypotheticalWorld]:
    """
    :return: The sent world rebuilt under Isaac Sim for one test, stopped after it.
    """
    hypothetical = IsaacHypotheticalWorld.from_serialized_world(
        serialized_world=SerializedWorld.from_world(world=sent_world),
        physics_settings=IsaacPhysicsSettings(),
    )
    yield hypothetical
    hypothetical.stop()


def test_the_arms_park_in_a_rewound_world_as_in_the_world_built_anew(
    world_built_anew: IsaacHypotheticalWorld, sent_world: World, lone_robot: PR2
) -> None:
    built_anew = parking_tried_in(hypothetical=world_built_anew, robot=lone_robot)
    world_built_anew.rewind_to(believed_world=sent_world)

    rewound = parking_tried_in(hypothetical=world_built_anew, robot=lone_robot)

    assert rewound.trajectory.first_divergence(other=built_anew.trajectory) is None


def test_a_rewound_world_rests_where_the_believed_world_is(
    world_built_anew: IsaacHypotheticalWorld, sent_world: World, lone_robot: PR2
) -> None:
    parking_tried_in(hypothetical=world_built_anew, robot=lone_robot)

    world_built_anew.rewind_to(believed_world=sent_world)

    shared = WorldCorrespondence(
        believed_world=sent_world, copied_world=world_built_anew.world
    ).shared_degrees_of_freedom
    state = world_built_anew.world.state
    assert [
        float(state[degree_of_freedom.id].position) for degree_of_freedom in shared
    ] == pytest.approx(
        [
            float(sent_world.state[degree_of_freedom.id].position)
            for degree_of_freedom in shared
        ]
    )
    assert not state.velocities.any()


def test_the_world_it_was_built_from_can_be_rewound_to(
    isaac_world: IsaacHypotheticalWorld, sent_world: World
) -> None:
    assert isaac_world.can_rewind_to(
        believed_world=received(world=sent_world),
        physics_settings=isaac_world.physics_settings,
    )


def test_a_world_of_another_structure_cannot_be_rewound_to(
    isaac_world: IsaacHypotheticalWorld, sent_world: World
) -> None:
    other_structure = deepcopy(sent_world)
    with other_structure.modify_world():
        other_structure.add_connection(
            FixedConnection(
                parent=other_structure.root,
                child=BoxOnATable.body_of(
                    name="slab", shapes=[Box(scale=Scale(x=1.0, y=1.0, z=0.05))]
                ),
            )
        )

    assert not isaac_world.can_rewind_to(
        believed_world=received(world=other_structure),
        physics_settings=isaac_world.physics_settings,
    )


def test_a_world_stepped_otherwise_cannot_be_rewound_to(
    isaac_world: IsaacHypotheticalWorld, sent_world: World
) -> None:
    settings = isaac_world.physics_settings

    assert not isaac_world.can_rewind_to(
        believed_world=received(world=sent_world),
        physics_settings=replace(settings, step_size=settings.step_size / 2),
    )


# %% a container under Isaac Sim
def test_a_bowl_stands_on_the_table_with_its_opening_free_under_isaac_sim() -> None:
    box_on_a_table = BoxOnATable.build()
    believed = box_on_a_table.add_bowl().root
    hypothetical = IsaacHypotheticalWorld.from_serialized_world(
        serialized_world=SerializedWorld.from_world(world=box_on_a_table.world),
        physics_settings=IsaacPhysicsSettings(),
    )
    bowl = hypothetical.world.get_kinematic_structure_entity_by_id(believed.id)

    hypothetical.simulation.step_simulation(timedelta(seconds=1))
    height = float(bowl.global_transform.to_np()[2, 3])
    hypothetical.stop()

    assert is_closed(container=believed)
    assert not is_closed(container=bowl)
    # it was put on the table, where it settles by less than a centimetre
    assert height == pytest.approx(
        float(believed.global_transform.to_np()[2, 3]), abs=0.01
    )
