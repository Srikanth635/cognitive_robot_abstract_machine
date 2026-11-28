"""
The units the quantities a subsystem answers with are given in, each named by its QUDT
IRI.
"""

from __future__ import annotations

from enum import StrEnum


# %% units
class Unit(StrEnum):
    """
    The units of the quantities answered, each the base unit of its dimension.
    """

    METRE = "http://qudt.org/vocab/unit/M"
    """
    Metres, for a length.
    """

    CUBIC_METRE = "http://qudt.org/vocab/unit/M3"
    """
    Cubic metres, for a volume.
    """

    KILOGRAM = "http://qudt.org/vocab/unit/KiloGM"
    """
    Kilograms, for a mass.
    """

    RADIAN = "http://qudt.org/vocab/unit/RAD"
    """
    Radians, for an angle.
    """

    NEWTON = "http://qudt.org/vocab/unit/N"
    """
    Newtons, for a force.
    """

    NEWTON_METRE = "http://qudt.org/vocab/unit/N-M"
    """
    Newton metres, for a torque.
    """
