"""
What a thing weighs, by the forces of the hand that carries it.
"""

import mujoco
import pytest
from kr_systems.knowledge_systems.physics.mujoco import CarriedWeight

MASS = 0.35
"""
What the block weighs, in kilograms.
"""


def carried(*, rises_at, stands_on_hand=True):
    """
    Lets a flat hand carry a block for a second, starting at rest.

    :param rises_at: How fast the hand is told to go up, in m/s.
    :param stands_on_hand: Whether the block is on the hand and not on a table.
    :return: Who has looked on, once every 20 ms.
    """
    scene = mujoco.MjSpec()
    scene.option.timestep = 0.001
    hand = scene.worldbody.add_body(name="hand", pos=[0, 0, 0.5])
    hand.add_joint(name="up", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
    hand.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.01], mass=1.0)
    motor = scene.add_actuator(
        target="up",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
        gaintype=mujoco.mjtGain.mjGAIN_FIXED,
    )
    motor.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    motor.gainprm[0], motor.biasprm[2] = 200, -200
    table = scene.worldbody.add_body(name="table", pos=[1, 0, 0.5])
    table.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.01])
    block = scene.worldbody.add_body(
        name="block", pos=[0 if stands_on_hand else 1, 0, 0.535]
    )
    block.add_freejoint()
    block.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.025] * 3, mass=MASS)
    model = scene.compile()
    data = mujoco.MjData(model)
    weight = CarriedWeight(
        model=model, data=data, thing_name="block", robot_names=frozenset({"hand"})
    )
    data.ctrl[0] = rises_at
    for step in range(1000):
        mujoco.mj_step(model, data)
        if step % 20 == 0:
            weight.look()
    return weight


@pytest.mark.parametrize("rises_at", [0.0, 0.3])
def test_it_is_weighed_while_it_is_carried(rises_at):
    assert carried(rises_at=rises_at).mass == pytest.approx(MASS, rel=0.03)


def test_what_stands_on_something_else_is_not_weighed():
    assert carried(rises_at=0.0, stands_on_hand=False).mass is None


def test_a_moment_in_the_hand_does_not_tell():
    weight = carried(rises_at=0.0)
    weight.shortest = 2.0
    assert weight.mass is None
