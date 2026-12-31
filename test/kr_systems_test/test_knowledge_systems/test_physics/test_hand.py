"""
How hard a simulated hand presses, with the HSR and the PR2 of CRAM.
"""

from datetime import timedelta

import mujoco
import numpy as np
import pytest

pytest.importorskip("semantic_digital_twin")
from kr_systems.knowledge_systems.physics.mujoco import SimulatedHand  # noqa: E402
from kr_systems.knowledge_systems.physics.mujoco.hand import SLIDES_AND_TURNS  # noqa: E402
from semantic_digital_twin.adapters.multi_sim import MujocoSim  # noqa: E402
from semantic_digital_twin.robots.hsrb import HSRB  # noqa: E402
from semantic_digital_twin.robots.pr2 import PR2  # noqa: E402
from semantic_digital_twin.specifications.robots import (  # noqa: E402
    RobotSpecification,
)
from semantic_digital_twin.specifications.worlds import (  # noqa: E402
    WorldSpecification,
)


@pytest.fixture(scope="module", params=[HSRB, PR2])
def hand(request):
    world = WorldSpecification(objects=[]).create_world()
    RobotSpecification(semantic_annotation_type=request.param).spawn(world=world)
    (robot,) = world.get_semantic_annotations_by_type(
        semantic_annotation_type=request.param
    )
    simulation = MujocoSim(world=world, headless=True)
    simulation.start_stepped_simulation()
    simulation.step_simulation(duration=timedelta(milliseconds=100))
    return SimulatedHand(hand=robot.all_arms[0].end_effector, simulation=simulation)


def limits(hand):
    model = hand.simulation.simulator._mj_model
    return model.actuator(f"{hand.motor.name.name}_servo").forcerange.tolist()


def test_a_press_twice_as_hard_takes_twice_the_torque(hand):
    once, twice = (hand.torque_for(press=each) for each in (10.0, 20.0))
    assert twice == pytest.approx(2 * once) and once != 0


def test_only_closing_is_limited_and_it_can_be_undone(hand):
    before = limits(hand)
    hand.press_at_most(press=10.0)
    torque = hand.torque_for(press=10.0)
    assert torque in [pytest.approx(each) for each in limits(hand)]
    assert len({*before} & {*limits(hand)}) == 1
    hand.press_as_before()
    assert limits(hand) == before


def test_it_presses_no_harder_than_the_motor_can(hand):
    before = limits(hand)
    hand.press_at_most(press=1e6)
    assert limits(hand) == before
    hand.press_as_before()


def test_the_twin_is_left_as_it_was(hand):
    position = hand.motor.position
    hand.torque_for(press=10.0)
    assert hand.motor.position == position


@pytest.mark.parametrize("press", [10.0, 5.0])
def test_it_is_not_told_to_go_much_further_than_it_gets(hand, press):
    told, motor = hand.simulation.synchronizer._position_set_points, hand.motor
    closing = np.sign(hand.torque_for(press=press))
    told[motor.raw_dof.id] = motor.position + closing * 4.0
    hand.press_at_most(press=press)
    ahead = (told[motor.raw_dof.id] - motor.position) * closing
    gains = hand.hand.drive_of_each_joint[motor.name.name].gains
    assert ahead * gains.stiffness > abs(hand.torque_for(press=press))
    assert ahead < 0.3
    told[motor.raw_dof.id] = motor.position - closing * 0.5
    hand.press_at_most(press=press)
    assert told[motor.raw_dof.id] == motor.position - closing * 0.5, "it may open"
    told[motor.raw_dof.id] = motor.position
    hand.press_as_before()


def test_the_fingers_touch_with_a_patch_that_resists_turning(hand):
    model = hand.simulation.simulator._mj_model
    kept = (
        model.geom_condim.copy(),
        model.geom_friction.copy(),
        model.geom_priority.copy(),
    )
    hand.touch_with_pads(friction=0.6)
    tip = model.body(hand.hand.fingers[0].tip.name.name).id
    is_tip = model.geom_bodyid == tip
    assert is_tip.any() and (model.geom_condim[is_tip] == SLIDES_AND_TURNS).all()
    assert model.geom_friction[is_tip, 1] == pytest.approx(
        0.6 * hand.pad_radius * 2 / 3
    )
    changed = (model.geom_condim != kept[0]) | (model.geom_priority != kept[2])
    names = {each.name.name for finger in hand.hand.fingers for each in finger.bodies}
    assert {model.body(each).name for each in model.geom_bodyid[changed]} <= names
    model.geom_condim[:], model.geom_friction[:], model.geom_priority[:] = kept


def leans_after(*, turning_friction, dimensions, half_height=0.1, mass=0.6):
    """
    :return: How far a box leans, in degrees, that two pads hold for 2 s, 3 cm below its
        centre of mass and 1 mm beside it.
    """
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.001
    spec.option.cone, spec.option.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10
    box = spec.worldbody.add_body(name="box")
    box.add_freejoint()
    box.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.035, 0.035, half_height], mass=mass
    )
    for side in (-1, 1):
        pad = spec.worldbody.add_body(pos=[0.001, side * 0.0449, -0.03])
        pad.add_joint(type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, -side, 0], damping=5)
        geom = pad.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0])
        geom.mass, geom.priority, geom.condim = 0.5, 1, dimensions
        geom.friction = [0.77, turning_friction, 0.0001]
        geom.solref, geom.solimp[:2] = [0.008, 1], [0.96, 0.99]
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qfrc_applied[-2:] = 13.0
    while data.time < 2.0:
        mujoco.mj_step(model, data)
    return np.degrees(np.arccos(np.clip(data.body("box").xmat[8], -1, 1)))


@pytest.mark.parametrize("half_height, mass", [(0.1, 0.6), (0.05, 0.2), (0.15, 1.0)])
def test_points_let_a_thing_tip_and_pads_do_not(half_height, mass):
    thing = {"half_height": half_height, "mass": mass}
    pads = 2 / 3 * 0.77 * SimulatedHand.pad_radius
    assert leans_after(turning_friction=pads, dimensions=3, **thing) > 30
    kept = leans_after(turning_friction=pads, dimensions=SLIDES_AND_TURNS, **thing)
    assert kept < 5


def test_pads_that_hardly_hold_let_it_tip_as_well():
    pads = 2 / 3 * 0.77 * SimulatedHand.pad_radius
    leans = leans_after(turning_friction=pads / 100, dimensions=SLIDES_AND_TURNS)
    assert leans > 30
