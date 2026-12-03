"""
The names of the bodies and joints of the PR2 in the apartment the inner world's tests
refer to.
"""

from __future__ import annotations

from enum import StrEnum


# %% names
class LooseStructureName(StrEnum):
    """
    The bodies whose connection to the root lets several bodies move freely.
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
    The joints of the robot the tests look at.
    """

    TORSO = "torso_lift_joint"
    """
    The joint lifting the robot's torso, which a servo drives.
    """

    FINGER_TIP = "r_gripper_r_finger_tip_joint"
    """
    A joint of the right gripper that no servo drives but that moves with one a servo
    drives.
    """


class UnservoedJointName(StrEnum):
    """
    Joints of the robot that no servo drives and that move with no joint a servo drives.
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
    The joints of the apartment that swing under the weight of what they carry when
    nothing resists their motion.
    """

    CABINET_DOOR = "cabinet7_door_bottom_left_joint"
    """
    The hinge of a cabinet door.
    """

    TAP_HANDLE = "tap_handle_open_joint"
    """
    The joint of the handle that opens the tap.
    """


class RobotBodyName(StrEnum):
    """
    The bodies of the robot the tests refer to.
    """

    RIGHT_PALM = "r_gripper_palm_link"
    """
    The palm of the right gripper.
    """

    RIGHT_TOOL_FRAME = "r_gripper_tool_frame"
    """
    The frame between the fingers of the right gripper, where it holds things.
    """

    RIGHT_FINGER = "r_gripper_r_finger_link"
    """
    The link of one finger of the right gripper that its tip hangs from.
    """

    RIGHT_FINGER_TIP = "r_gripper_r_finger_tip_link"
    """
    The tip of that finger, which presses on what the gripper holds.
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

    COUNTERTOP = "island_countertop"
    """
    The top of the kitchen island, which the objects stand on.
    """
