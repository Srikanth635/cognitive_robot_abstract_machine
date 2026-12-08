"""
Whether what a container collides with leaves its opening and its inside free.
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


# %% the inside of what holds objects
def is_filled_above_its_floor(*, holder: Body) -> bool:
    """
    :return: Whether a collision shape, taken as its convex hull as a simulator takes
        the mesh of a moving body, fills the space a centimetre above what the body
        shows from above at its middle.
    """
    shown = holder.visual.combined_mesh
    lowest, highest = shown.bounds
    above_the_middle = [*(lowest + highest)[:2] / 2, highest[2] + 0.1]
    floor, _, _ = shown.ray.intersects_location(
        [above_the_middle], [[0.0, 0.0, -1.0]], multiple_hits=False
    )
    above_the_floor = floor + [0.0, 0.0, 0.01]
    return any(
        collision.mesh.copy()
        .apply_transform(collision.origin.to_np())
        .convex_hull.contains(above_the_floor)
        .any()
        for collision in holder.collision
    )
