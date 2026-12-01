"""
The names of the bodies and joints of the pouring scene the inner world's tests refer to.
"""

from __future__ import annotations

from enum import StrEnum


# %% names
class LooseStructureName(StrEnum):
    """
    The bodies of the pouring scene whose connection to the root lets several bodies
    move freely.
    """

    APARTMENT = "apartment_root"
    """
    The apartment.
    """

    ODOMETRY = "odom_combined"
    """
    The robot's odometry.
    """


class JointName(StrEnum):
    """
    The joints of the pouring scene's robot the tests move or look at.
    """

    TORSO = "torso_lift_joint"
    """
    The joint lifting the robot's torso.
    """

    FINGER_TIP = "r_gripper_r_finger_tip_joint"
    """
    A joint of the right gripper that moves with the finger joint a servo drives.
    """

    HEAD_TILT = "head_tilt_joint"
    """
    The joint nodding the robot's head.
    """


class UnservoedJointName(StrEnum):
    """
    Joints of the pouring scene's robot that no servo drives and that move with no joint
    a servo drives.
    """

    GRIPPER_MOTOR_SLIDER = "r_gripper_motor_slider_joint"
    """
    The slider of the right gripper's motor, which declares no dynamics.
    """

    LASER_TILT_MOUNT = "laser_tilt_mount_joint"
    """
    The joint tilting the laser scanner, which declares damping.
    """


class StructureJointName(StrEnum):
    """
    The joints of the pouring scene's apartment that swing under the weight of what they
    carry when nothing resists their motion.
    """

    CABINET_DOOR = "cabinet7_door_bottom_left_joint"
    """
    The hinge of a cabinet door.
    """

    TAP_HANDLE = "tap_handle_open_joint"
    """
    The joint of the handle that opens the tap.
    """


class BesideTheHeldCupName(StrEnum):
    """
    The bodies of the pouring scene the cup in the robot's right gripper touches,
    besides the gripper, with the robot where the apartment stands it.
    """

    DRAWER = "cabinet11_drawer_top"
    """
    The front of the drawer below the counter.
    """

    COUNTERTOP = "island_countertop"
    """
    The top of the kitchen island, which the cup stands on before it is held.
    """


class RobotBodyName(StrEnum):
    """
    The bodies of the robot the tests watch.
    """

    RIGHT_PALM = "r_gripper_palm_link"
    """
    The palm of the right gripper.
    """


class StructurePartName(StrEnum):
    """
    The bodies of the apartment the tests refer to as parts of a structure.
    """

    CABINET = "cabinet10"
    """
    The cabinet of the kitchen island its drawers slide in.
    """

    CABINET_DRAWER = "cabinet10_drawer_middle"
    """
    The middle drawer of :attr:`CABINET`.
    """
