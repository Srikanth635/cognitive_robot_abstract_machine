"""
Whether what a container collides with leaves its opening free.
"""

from __future__ import annotations

import numpy as np
from semantic_digital_twin.world_description.world_entity import Body


# %% the opening of a container
def is_closed(*, container: Body) -> bool:
    """
    :return: Whether a collision shape, taken as its convex hull as a simulator takes
        the mesh of a moving body, fills the middle of the container's opening.
    """
    (shape,) = container.visual
    lowest, highest = shape.mesh.bounds
    middle = [*(lowest + highest)[:2] / 2, highest[2]]
    below_the_rim = np.array([middle]) - [0.0, 0.0, 0.005]
    return any(
        collision.mesh.convex_hull.contains(below_the_rim).any()
        for collision in container.collision
    )
