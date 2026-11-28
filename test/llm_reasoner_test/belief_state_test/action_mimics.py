"""
Actions a query is resolved for on the pouring scene, each named for the pattern of
slots it exercises.

Their slots ask for things of the semantic digital twin.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.entity_query_language.predicate import Symbol
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Container,
    PouringCup,
)


# %% one individual of each kind in the scene
@dataclass(eq=False)
class ActionOnACupAndABowl(Symbol):
    """
    Pour from a cup into a bowl.
    """

    source: PouringCup
    """
    The cup poured from.
    """

    destination: Bowl
    """
    The bowl poured into.
    """


# %% several individuals of the kind in the scene
@dataclass(eq=False)
class ActionOnAContainer(Symbol):
    """
    Fetch a container.
    """

    container: Container
    """
    The container to fetch.
    """


# %% an individual and a value
@dataclass(eq=False)
class ActionOnACupWithAnAngle(Symbol):
    """
    Tilt a cup.
    """

    source: PouringCup
    """
    The cup tilted.
    """

    angle: float = 0.5
    """
    The angle to tilt the cup to, in radians.
    """
