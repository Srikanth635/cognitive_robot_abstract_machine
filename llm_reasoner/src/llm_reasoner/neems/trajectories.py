"""
The trajectory of a run: where every degree of freedom of its world was at every control
tick.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# %% where two trajectories part
@dataclass(frozen=True, kw_only=True)
class TrajectoryDivergence:
    """
    The first tick at which two trajectories are apart.
    """

    tick: int
    """
    The row of the tick, counted from zero.
    """

    time: float
    """
    The second of the run of the tick, in the first trajectory.
    """

    degree_of_freedom_name: str
    """
    The degree of freedom furthest apart at the tick.
    """

    difference: float
    """
    How far apart its two positions are.
    """


# %% a trajectory
@dataclass(kw_only=True, eq=False)
class Trajectory:
    """
    Where every degree of freedom of a world was at the ticks of a run, its first row at
    the start of the run.
    """

    times: np.ndarray
    """
    The second of the run each row of :attr:`positions` holds, counted from its start.
    """

    degree_of_freedom_names: list[str]
    """
    The names of the degrees of freedom, one for each column of :attr:`positions`.
    """

    positions: np.ndarray
    """
    The positions, one row per tick and one column per degree of freedom.
    """

    def degree_of_freedom_positions(self, *, name: str) -> np.ndarray:
        """
        :param name: The name of a degree of freedom of the world.
        :return: Its position at each tick.
        """
        return self.positions[:, self.degree_of_freedom_names.index(name)]

    def first_divergence(
        self, *, other: Trajectory, tolerance: float = 0.0
    ) -> TrajectoryDivergence | None:
        """
        Compares the ticks both trajectories have, in the degrees of freedom both have.

        :param other: The trajectory to compare with.
        :param tolerance: How far apart two positions may be and still count as one.
        :return: The first tick at which a position of one is further than the tolerance
            from that of the other, ``None`` when there is none.
        """
        names = [
            name
            for name in self.degree_of_freedom_names
            if name in other.degree_of_freedom_names
        ]
        ticks = min(len(self.times), len(other.times))
        differences = np.abs(
            self.positions[
                :ticks, [self.degree_of_freedom_names.index(name) for name in names]
            ]
            - other.positions[
                :ticks, [other.degree_of_freedom_names.index(name) for name in names]
            ]
        )
        apart = np.flatnonzero(differences.max(axis=1, initial=0.0) > tolerance)
        if len(apart) == 0:
            return None
        tick = int(apart[0])
        furthest = int(np.argmax(differences[tick]))
        return TrajectoryDivergence(
            tick=tick,
            time=float(self.times[tick]),
            degree_of_freedom_name=names[furthest],
            difference=float(differences[tick, furthest]),
        )

    def __eq__(self, other: object) -> bool:
        """
        :return: Whether the other is a trajectory through the same positions of the
            same degrees of freedom at the same seconds.
        """
        return (
            isinstance(other, Trajectory)
            and self.degree_of_freedom_names == other.degree_of_freedom_names
            and np.array_equal(self.times, other.times)
            and np.array_equal(self.positions, other.positions)
        )
