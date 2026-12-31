"""
The units that frames keep volumes, masses and short lengths in.  Conditions compare bare numbers, so one
litre must not be taken for one millilitre.
"""

from __future__ import annotations

KEPT_IN: dict[str, tuple[str, float]] = {
    "l": ("ml", 1000.0),
    "L": ("ml", 1000.0),
    "litre": ("ml", 1000.0),
    "litres": ("ml", 1000.0),
    "liter": ("ml", 1000.0),
    "liters": ("ml", 1000.0),
    "dl": ("ml", 100.0),
    "cl": ("ml", 10.0),
    "mL": ("ml", 1.0),
    "g": ("kg", 0.001),
    "cm": ("mm", 10.0),
}
"""For every other unit, the one that is used instead, and how many of that it is."""


OF_MOVING = ("N", "Nm", "Pa", "deg", "deg/s", "rad", "rad/s", "m/s", "mm/s", "cm/s")
"""Units of forces, angles and speeds.  Those are for whoever carries an action out, and no part of what is typical."""


def kept_in(unit: str | None) -> tuple[str | None, float]:
    """The unit that a quantity is kept in, and what its number has to be multiplied by."""
    return KEPT_IN.get(unit or "", (unit, 1.0))


def unit_problem(name: str, unit: str | None) -> str | None:
    """Why a frame cannot have a number in such a unit, or None if it can."""
    if unit in OF_MOVING:
        return f"{name} is a force, an angle or a speed. That is up to whoever does it, so leave it out."
    kept, _ = kept_in(unit)
    return None if kept == unit else f"{name} must be in {kept}, and not in {unit}."
