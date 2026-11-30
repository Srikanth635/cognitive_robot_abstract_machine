"""
The degrees of freedom of a world whose positions in a trajectory left their limits.
"""

from __future__ import annotations

from dataclasses import dataclass

from semantic_digital_twin.world import World

from llm_reasoner.neems.trajectories import Trajectory


# %% positions beyond the limits
@dataclass(frozen=True, kw_only=True)
class PositionRange:
    """
    The lowest and the highest position a degree of freedom passed through.
    """

    lowest: float
    """
    The lowest position.
    """

    highest: float
    """
    The highest position.
    """


def ranges_beyond_limits(
    *, trajectory: Trajectory, world: World, tolerance: float
) -> dict[str, PositionRange]:
    """
    :param trajectory: The positions the degrees of freedom passed through.
    :param world: The world whose degrees of freedom have the limits.
    :param tolerance: How far a position may pass a limit without leaving it.
    :return: The range of every limited degree of freedom whose positions left its
        limits by more than the tolerance, by the degree of freedom's name.
    """
    beyond_limits = {}
    for degree_of_freedom in world.degrees_of_freedom:
        lower = degree_of_freedom.limits.lower.position
        upper = degree_of_freedom.limits.upper.position
        if lower is None or upper is None:
            continue
        positions = trajectory.degree_of_freedom_positions(
            name=str(degree_of_freedom.name)
        )
        if positions.min() < lower - tolerance or positions.max() > upper + tolerance:
            beyond_limits[str(degree_of_freedom.name)] = PositionRange(
                lowest=float(positions.min()), highest=float(positions.max())
            )
    return beyond_limits
