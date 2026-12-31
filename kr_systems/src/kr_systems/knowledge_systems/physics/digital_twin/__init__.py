"""
Asks the physics system about things of the digital twin.

Whatever the world says of a thing, such as its weight, comes from the world agent and
counts more than an estimate.
"""

from __future__ import annotations

from kr_systems.knowledge_systems.physics.digital_twin.reading import (
    BaseRadiusOf,
    HasOpenTop,
    KnownMassOf,
    MassByDensityOf,
    PhysicsInWorld,
    SlidingFrictionOf,
)
