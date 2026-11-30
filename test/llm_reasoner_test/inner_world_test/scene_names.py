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


class BesideTheHeldCupName(StrEnum):
    """
    The bodies of the pouring scene the cup in the robot's right gripper touches,
    besides the gripper, where it is held or once the robot's torso rises.
    """

    DRAWER = "cabinet11_drawer_top"
    """
    The front of the drawer below the counter.
    """

    COUNTERTOP = "island_countertop"
    """
    The top of the kitchen island, below which the cup is held.
    """


class RobotBodyName(StrEnum):
    """
    The bodies of the robot the tests watch.
    """

    RIGHT_PALM = "r_gripper_palm_link"
    """
    The palm of the right gripper.
    """
