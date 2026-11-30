"""
Trajectories of runs, read column by column and compared tick by tick.
"""

from __future__ import annotations

import numpy as np
import pytest

from llm_reasoner.neems.trajectories import Trajectory, TrajectoryDivergence


# %% two runs of a world of two degrees of freedom
@pytest.fixture
def trajectory() -> Trajectory:
    """
    :return: Three ticks of a world whose second degree of freedom moves.
    """
    return Trajectory(
        times=np.array([0.0, 0.01, 0.02]),
        degree_of_freedom_names=["shoulder", "elbow"],
        positions=np.array([[0.0, 0.0], [0.0, 0.1], [0.0, 0.2]]),
    )


def moved(*, trajectory: Trajectory, tick: int, column: int, by: float) -> Trajectory:
    """
    :return: The trajectory with one position moved.
    """
    positions = trajectory.positions.copy()
    positions[tick, column] += by
    return Trajectory(
        times=trajectory.times,
        degree_of_freedom_names=trajectory.degree_of_freedom_names,
        positions=positions,
    )


# %% reading
def test_the_positions_of_a_degree_of_freedom_are_its_column(trajectory):
    assert np.array_equal(
        trajectory.degree_of_freedom_positions(name="elbow"), trajectory.positions[:, 1]
    )


# %% comparing
def test_a_trajectory_does_not_part_from_itself(trajectory):
    assert trajectory.first_divergence(other=trajectory) is None


def test_two_trajectories_part_at_the_first_tick_they_are_apart(trajectory):
    other = moved(trajectory=trajectory, tick=1, column=1, by=0.5)

    assert trajectory.first_divergence(other=other) == TrajectoryDivergence(
        tick=1,
        time=trajectory.times[1],
        degree_of_freedom_name="elbow",
        difference=pytest.approx(0.5),
    )


def test_positions_within_the_tolerance_count_as_one(trajectory):
    other = moved(trajectory=trajectory, tick=1, column=1, by=0.001)

    assert trajectory.first_divergence(other=other, tolerance=0.01) is None


def test_only_the_ticks_and_degrees_of_freedom_both_have_are_compared(trajectory):
    longer_and_wider = Trajectory(
        times=np.append(trajectory.times, 0.03),
        degree_of_freedom_names=[*trajectory.degree_of_freedom_names, "wrist"],
        positions=np.vstack(
            [
                np.column_stack([trajectory.positions, [9.0, 9.0, 9.0]]),
                [5.0, 5.0, 5.0],
            ]
        ),
    )

    assert trajectory.first_divergence(other=longer_and_wider) is None
