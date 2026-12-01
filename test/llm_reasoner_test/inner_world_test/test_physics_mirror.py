"""
The MuJoCo mirror of the believed world and the hypothetical worlds set from its state,
on a box standing on a table.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale

from llm_reasoner.inner_world.exceptions import MirrorIsStopped
from llm_reasoner.inner_world.mirror import PhysicsMirror

from .box_worlds import BoxOnATable, put_body
from .commanded_joints import CommandedJoint
from .scene_names import JointName


# %% reading the worlds
def box_height(*, world: World) -> float:
    """
    :return: How high the middle of the box is in the world, in metres.
    """
    return float(world.get_body_by_name("box").global_pose.z)


def simulated_height(*, mirror: PhysicsMirror) -> float:
    """
    :return: How high the middle of the box is in the mirror's MuJoCo model, in metres.
    """
    simulation = mirror.simulation
    box = mirror.world.get_body_by_name("box")
    name = simulation.synchronizer.element_names.of(box)
    return float(simulation.simulator.get_body_position(name).result[2])


def body_names(*, world: World) -> set[str]:
    """
    :return: The names of the bodies of the world.
    """
    return {body.name.name for body in world.bodies}


def believed_names_and_root(*, mirror: PhysicsMirror) -> set[str]:
    """
    :return: The names of the bodies of the believed world and of the root MuJoCo adds
        above them in the copy.
    """
    return body_names(world=mirror.believed_world) | {mirror.world.root.name.name}


# %% a change of state
def test_the_mirror_holds_another_body_with_the_same_identity(mirror, box_on_a_table):
    """
    The mirror's box is a body of its own world, found by the believed box's id.
    """
    mirrored = mirror.world.get_kinematic_structure_entity_by_id(box_on_a_table.box.id)

    assert mirrored is not box_on_a_table.box
    assert mirrored.name == box_on_a_table.box.name


def test_a_moved_object_is_moved_in_the_mirror(mirror, box_on_a_table):
    """
    The box lifted in the believed world is lifted in the mirror's world and its model.
    """
    box_on_a_table.put_box(z=0.6)

    assert box_height(world=mirror.world) == pytest.approx(0.6)
    assert simulated_height(mirror=mirror) == pytest.approx(0.6)


def test_no_time_passes_in_the_mirror(mirror, box_on_a_table):
    """
    A box put in the air stays there, however often the believed world changes.
    """
    box_on_a_table.put_box(z=0.6)
    box_on_a_table.world.notify_state_change()

    assert box_height(world=mirror.world) == pytest.approx(0.6)


# %% a change of the model
def test_an_added_body_is_in_the_mirror(mirror, box_on_a_table):
    """
    A bin set beside the box is in the mirror's world and in its model.
    """
    box_on_a_table.add_bin()

    assert body_names(world=mirror.world) == believed_names_and_root(mirror=mirror)
    name = mirror.simulation.synchronizer.element_names.of(
        mirror.world.get_body_by_name("bin")
    )
    assert name in mirror.simulation.simulator.get_all_body_names().result


def test_a_body_taken_away_is_gone_from_the_mirror(mirror, box_on_a_table):
    """
    A box taken out of the believed world is in neither the mirror's world nor its
    model.
    """
    name = mirror.simulation.synchronizer.element_names.of(
        mirror.world.get_body_by_name("box")
    )
    with box_on_a_table.world.modify_world():
        box_on_a_table.world.remove_connection(box_on_a_table.box.parent_connection)
        box_on_a_table.world.remove_kinematic_structure_entity(box_on_a_table.box)

    assert body_names(world=mirror.world) == believed_names_and_root(mirror=mirror)
    assert name not in mirror.simulation.simulator.get_all_body_names().result


def test_the_mirror_follows_after_its_model_was_built_again(mirror, box_on_a_table):
    """
    A box moved after a body was added is moved in the mirror.
    """
    box_on_a_table.add_bin()

    box_on_a_table.put_box(z=0.6)

    assert box_height(world=mirror.world) == pytest.approx(0.6)
    assert simulated_height(mirror=mirror) == pytest.approx(0.6)


# %% one way only
def test_a_change_in_the_mirror_leaves_the_believed_world(mirror, box_on_a_table):
    """
    The box lifted in the mirror stands on the table in the believed world.
    """
    put_body(body=mirror.world.get_body_by_name("box"), z=0.6)

    assert box_height(world=box_on_a_table.world) == pytest.approx(
        box_on_a_table.standing_height
    )


def test_the_next_change_puts_the_mirror_right(mirror, box_on_a_table):
    """
    The box lifted in the mirror is where the believed world has it after the next
    change there.
    """
    put_body(body=mirror.world.get_body_by_name("box"), z=0.6)

    box_on_a_table.world.notify_state_change()

    assert box_height(world=mirror.world) == pytest.approx(
        box_on_a_table.standing_height
    )


def test_a_stopped_mirror_follows_no_longer(mirror, box_on_a_table):
    """
    What changes in the believed world after the mirror stopped is not in it.
    """
    mirror.stop()

    box_on_a_table.put_box(z=0.6)

    assert box_height(world=mirror.world) == pytest.approx(
        box_on_a_table.standing_height
    )


# %% hypothetical worlds
def test_a_hypothetical_world_falls_and_nothing_else_does(mirror, box_on_a_table):
    """
    A box in the air falls onto the table in the hypothetical world, and stays in the
    air in the mirror and in the believed world.
    """
    box_on_a_table.put_box(z=0.6)

    with mirror.hypothetical_world() as hypothetical:
        started_at = box_height(world=hypothetical.world)
        hypothetical.simulation.step_simulation(timedelta(seconds=1))
        ended_at = box_height(world=hypothetical.world)

    assert started_at == pytest.approx(0.6)
    assert ended_at == pytest.approx(box_on_a_table.standing_height, abs=0.005)
    assert box_height(world=mirror.world) == pytest.approx(0.6)
    assert box_height(world=box_on_a_table.world) == pytest.approx(0.6)


def test_a_hypothetical_world_starts_where_the_mirror_is_each_time(
    mirror, box_on_a_table
):
    """
    After a fall, and with the box moved in between, the next hypothetical world starts
    where the mirror is then, at rest.
    """
    box_on_a_table.put_box(z=0.6)
    with mirror.hypothetical_world() as hypothetical:
        hypothetical.simulation.step_simulation(timedelta(seconds=0.2))
    box_on_a_table.put_box(z=0.8)

    with mirror.hypothetical_world() as hypothetical:
        started_at = box_height(world=hypothetical.world)
        hypothetical.simulation.step_simulation(timedelta(seconds=0.1))
        fallen = started_at - box_height(world=hypothetical.world)

    assert started_at == pytest.approx(0.8)
    assert fallen == pytest.approx(0.5 * 9.81 * 0.1**2, rel=0.05)


def test_a_hypothetical_world_is_built_once_for_a_model(mirror, box_on_a_table):
    """
    A second hypothetical world is the first one put back, and another one is built only
    after a body was added.
    """
    with mirror.hypothetical_world() as first:
        pass
    box_on_a_table.put_box(z=0.6)
    with mirror.hypothetical_world() as second:
        pass
    box_on_a_table.add_bin()
    with mirror.hypothetical_world() as third:
        pass

    assert second.simulation is first.simulation
    assert third.simulation is not first.simulation
    assert body_names(world=third.world) == body_names(world=mirror.world)


def test_a_world_whose_model_was_changed_is_not_used_again(mirror):
    """
    A body added in a hypothetical world is not in the next one.
    """
    with mirror.hypothetical_world() as changed:
        with changed.world.modify_world():
            changed.world.add_connection(
                FixedConnection(
                    parent=changed.world.root,
                    child=BoxOnATable.body_of(
                        name="stone", shapes=[Box(scale=Scale(x=0.1, y=0.1, z=0.1))]
                    ),
                )
            )

    with mirror.hypothetical_world() as hypothetical:
        assert body_names(world=hypothetical.world) == body_names(world=mirror.world)


def test_hypothetical_worlds_used_at_once_are_apart(mirror, box_on_a_table):
    """
    The box falls in one of two hypothetical worlds used at the same time.
    """
    box_on_a_table.put_box(z=0.6)

    with (
        mirror.hypothetical_world() as falling,
        mirror.hypothetical_world() as waiting,
    ):
        falling.simulation.step_simulation(timedelta(seconds=0.2))

        assert box_height(world=falling.world) < 0.5
        assert box_height(world=waiting.world) == pytest.approx(0.6)


def test_a_world_in_use_while_the_model_changes_is_not_used_again(
    mirror, box_on_a_table
):
    """
    A bin set beside the box while a hypothetical world is in use is in the next one,
    and not in the one in use.
    """
    with mirror.hypothetical_world() as before:
        box_on_a_table.add_bin()

        assert "bin" not in body_names(world=before.world)

    with mirror.hypothetical_world() as after:
        assert "bin" in body_names(world=after.world)


def test_a_world_is_given_back_when_its_use_fails(mirror):
    """
    A hypothetical world whose use ended with an error is the next one used.
    """
    with pytest.raises(ZeroDivisionError), mirror.hypothetical_world() as failed:
        _ = 1 / 0

    with mirror.hypothetical_world() as next_one:
        assert next_one.simulation is failed.simulation


def test_a_stopped_mirror_simulates_nothing(mirror):
    """
    Neither the mirror's model nor a hypothetical world is had from a mirror that was
    stopped.
    """
    mirror.stop()

    with pytest.raises(MirrorIsStopped):
        mirror.simulation.take_snapshot()
    with pytest.raises(MirrorIsStopped), mirror.hypothetical_world():
        pass


def test_a_hypothetical_world_is_read_back_once_per_step(mirror):
    """
    The world of the box is told of one change per step, whatever the physics steps in
    it.
    """
    with mirror.hypothetical_world() as hypothetical:
        before = hypothetical.world.state.version
        hypothetical.simulation.step_simulation(timedelta(milliseconds=20))

        assert hypothetical.world.state.version == before + 1


# %% the servos of a hypothetical world
def test_a_restarted_servo_follows_again_after_pressing_against_its_joint_limit(
    lone_robot_mirror: PhysicsMirror,
) -> None:
    with lone_robot_mirror.hypothetical_world() as hypothetical:
        head_tilt = CommandedJoint(
            hypothetical=hypothetical, joint_name=JointName.HEAD_TILT
        )
        head_tilt.press_against_lower_limit(commanded_beyond=1.0)

        hypothetical.restart_servo_set_points()
        head_tilt.command_move(distance=0.2)

        assert head_tilt.settled_position() == pytest.approx(
            head_tilt.lower_limit + 0.2, abs=0.01
        )
