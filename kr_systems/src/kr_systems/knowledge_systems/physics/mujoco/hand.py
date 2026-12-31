"""
Sets how hard the hand of a robot presses in MuJoCo.

CRAM closes a simulated hand with all the torque that its motor has. Neither the action
nor the world has a place for a press in newtons, but the running simulation has a limit
for the torque of each motor. How much torque a press takes follows from the shape of
the hand alone, so it holds for any hand with two fingers and one motor.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.robots.robot_part_mixins import HasTwoFingers
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF
from semantic_digital_twin.world_description.world_entity import Body

from kr_systems.knowledge_systems.physics.exceptions import NoSingleMotor

SLIDES_AND_TURNS = 4
"""
The number of dimensions in which a contact of MuJoCo resists: pressing, sliding in two
directions, and turning.
"""


@dataclass(kw_only=True)
class SimulatedHand:
    r"""
    A hand with two fingers that one motor closes.

    If the motor turns by :math:`d\theta` and the fingers come closer by :math:`ds`, both
    do the same work, :math:`\tau\, d\theta = P\, ds`. So the press :math:`P` of each
    finger takes the torque :math:`\tau = P\, ds / d\theta`.
    """

    hand: HasTwoFingers
    """
    The hand in the digital twin.
    """

    simulation: MujocoSim
    """
    The running simulation.
    """

    small_turn: float = 1e-4
    """
    How far the motor is turned to see how the fingers follow, in radians or metres.
    """

    spare_lead: float = 3.0
    """
    How many times further than its torque takes the motor may be told to go.
    """

    pad_radius: float = 0.005
    """
    How large the round patch is on which a fingertip lies against a thing, in metres.

    It is an estimate on the small side. The pads of common hands are 1 to 3 cm wide.
    """

    @property
    def motor(self) -> ActiveConnection1DOF:
        """
        The joint that moves both fingertips.

        :raises NoSingleMotor: If there is none, or more than one.
        """
        world = self.hand._world
        ways = [
            {
                connection.raw_dof
                for connection in world.compute_chain_of_connections(
                    root=self.hand.root, tip=tip
                )
                if isinstance(connection, ActiveConnection1DOF)
            }
            for tip in self.hand.fingertips.both
        ]
        shared = set.intersection(*ways)
        found = [
            each
            for each in world.get_connections_by_type(
                connection_type=ActiveConnection1DOF
            )
            if each.raw_dof in shared and self._servo_id(connection=each) >= 0
        ]
        if len(found) != 1:
            raise NoSingleMotor(hand_name=str(self.hand.name), found=len(found))
        return found[0]

    def _servo_id(self, *, connection: ActiveConnection1DOF) -> int:
        """
        :return: The number of the motor in MuJoCo, or -1.
        """
        return mujoco.mj_name2id(
            self.simulation.simulator._mj_model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            f"{connection.name.name}_servo",
        )

    def torque_for(self, *, press: float) -> float:
        """
        :param press: How hard each finger is to press, in newtons.
        :return: The torque of the motor for that as the fingers stand now. Its sign is
            the direction in which they close.
        """
        world, motor, tips = self.hand._world, self.motor, self.hand.fingertips
        with world.reset_state_context():
            before = tips.separation
            motor.position += self.small_turn
            world.notify_state_change()
            opening = (tips.separation - before) / self.small_turn
        return -press * opening

    def press_at_most(self, *, press: float) -> None:
        """
        The hand can still open with all its torque, and begins to as soon as it is told.

        :param press: How hard each finger may press from now on, in newtons.
        """
        torque = self.torque_for(press=press)
        limits = self._all_torque()
        end = 0 if torque < 0 else 1
        limits[end] = np.clip(torque, *limits)
        self._set_limits(limits=limits)
        self._stay_close(torque=limits[end])

    def _stay_close(self, *, torque: float) -> None:
        """
        Fingers that are told to close on do not get any further at a thing, but the
        place that the motor is told to go to does.

        Before the hand could open, the motor would have to be told all the way back.

        :param torque: The torque with which the motor closes the fingers.
        """
        motor = self.motor
        told = self.simulation.synchronizer._position_set_points
        place = told.get(motor.raw_dof.id)
        if place is None:
            return
        stiffness = self.hand.drive_of_each_joint[motor.name.name].gains.stiffness
        furthest = motor.position + self.spare_lead * torque / stiffness
        nearer = min if torque > 0 else max
        told[motor.raw_dof.id] = nearer(place, furthest)

    def touch_with_pads(self, *, friction: float) -> None:
        r"""
        Lets the fingers touch things with a patch rather than with single points.

        A point holds a thing against sliding but not against turning, so a thing that
        is held below its centre of mass would tip over between two fingers. A round
        patch of radius :math:`r` resists turning by :math:`\frac{2}{3} \mu r P`.

        :param friction: The friction between the fingers and what they hold.
        """
        model = self.simulation.simulator._mj_model
        names = {each.name.name for part in self.hand.fingers for each in part.bodies}
        is_finger = np.array(
            [model.body(body).name in names for body in model.geom_bodyid]
        )
        # What a thing is made of itself says how it slides on what it stands on.
        model.geom_priority[is_finger] = model.geom_priority[~is_finger].max() + 1
        model.geom_condim[is_finger] = SLIDES_AND_TURNS
        model.geom_friction[is_finger, 0] = friction
        model.geom_friction[is_finger, 1] = 2 / 3 * friction * self.pad_radius

    def press_as_before(self) -> None:
        """
        Gives the motor all its torque back.
        """
        self._set_limits(limits=self._all_torque())

    def _all_torque(self) -> np.ndarray:
        """
        :return: The lowest and the highest torque that the motor of the robot has.
        """
        most = self.hand.drive_of_each_joint[self.motor.name.name].gains.torque_limit
        return np.array([-most, most])

    def _set_limits(self, *, limits: np.ndarray) -> None:
        """
        :param limits: The lowest and the highest torque from now on.
        """
        model = self.simulation.simulator._mj_model
        model.actuator_forcerange[self._servo_id(connection=self.motor)] = limits

    def measured_press(self, *, thing: Body) -> float:
        """
        :return: How hard each finger presses on a thing just now, on average, in
            newtons.
        """
        simulator = self.simulation.simulator
        model, data = simulator._mj_model, simulator._mj_data
        fingers = {
            each.name.name for finger in self.hand.fingers for each in finger.bodies
        }
        total, force = 0.0, np.zeros(6)
        for number in range(data.ncon):
            bodies = model.geom_bodyid[data.contact[number].geom]
            names = {model.body(body).name for body in bodies}
            if thing.name.name in names and names & fingers:
                mujoco.mj_contactForce(model, data, number, force)
                total += force[0]
        return total / 2
