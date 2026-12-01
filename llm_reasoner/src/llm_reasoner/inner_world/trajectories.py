"""
The trajectory of a run: where every degree of freedom of its world was at every control
tick.
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

import numpy as np
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom

from llm_reasoner.inner_world.exceptions import DegreeOfFreedomNotRecorded


# %% a trajectory
@dataclass(kw_only=True, eq=False)
class Trajectory:
    """
    Where every degree of freedom of a world was while an action ran, its first row at
    the start of the action and its last where the action left the world.
    """

    times: np.ndarray
    """
    The second of the run each row of :attr:`positions` holds, counted from its start.
    """

    degree_of_freedom_ids: list[UUID]
    """
    The ids of the degrees of freedom, one for each column of :attr:`positions`.
    """

    positions: np.ndarray
    """
    The positions, one row per second in :attr:`times` and one column per degree of
    freedom.
    """

    def degree_of_freedom_positions(
        self, *, degree_of_freedom: DegreeOfFreedom
    ) -> np.ndarray:
        """
        :param degree_of_freedom: A degree of freedom of the world of the run, or the
            one standing for it in a copy of that world.
        :return: Its position at each second in :attr:`times`.
        :raises DegreeOfFreedomNotRecorded: If the trajectory does not hold it.
        """
        if degree_of_freedom.id not in self.degree_of_freedom_ids:
            raise DegreeOfFreedomNotRecorded(degree_of_freedom_id=degree_of_freedom.id)
        return self.positions[:, self.degree_of_freedom_ids.index(degree_of_freedom.id)]
