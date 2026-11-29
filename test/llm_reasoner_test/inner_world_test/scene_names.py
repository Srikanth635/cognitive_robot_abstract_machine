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
