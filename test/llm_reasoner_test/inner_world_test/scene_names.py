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
