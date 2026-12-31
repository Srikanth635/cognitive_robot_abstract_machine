"""
Goals that describe how a table should be in the end, and not how it gets there::

    a(BreakfastTable)(people=2, table=...).from_(domain=PossibleTables(...)).first()
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field

from krrood.symbol_graph.symbol_graph import Symbol
from kr_systems.knowledge_systems.frames.digital_twin import NamedSpot
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import Table

# %% goals


@dataclass(kw_only=True, eq=False)
class Goal(Symbol, ABC):
    """
    How something should be in the end.
    """


@dataclass(kw_only=True, eq=False)
class SetTable(Goal):
    """
    A table that is set for a meal.
    """

    people: int
    """
    How many people will eat.
    """

    table: Table
    """
    The table that is to be set.
    """

    meal: str = "dinner"
    """
    What it is set for, in the word that one would use.

    The frames say what belongs to it, and have it described if they do not know it.
    """


@dataclass(kw_only=True, eq=False)
class BreakfastTable(SetTable):
    """
    A table that is set for breakfast.
    """

    meal: str = field(default="breakfast", init=False)
    """
    It is always breakfast.
    """


# %% the single things that a goal asks for


@dataclass(kw_only=True, eq=False)
class Wanted(Symbol):
    """
    One thing that should be on the table in the end.
    """

    frame_name: str
    """
    The frame for such things.
    """

    usual_type: type[HasRootBody]
    """
    What the digital twin calls such things.
    """

    accepted_type: type[HasRootBody]
    """
    What will do as well, such as anything to drink from in place of a cup.
    """

    table: Table
    """
    The table that it should stand on.
    """

    spot: NamedSpot
    """
    Where on the table it should be.
    """

    seat: int | None = None
    """
    The number of the seat that it belongs to.

    None if everybody shares it.
    """

    def __str__(self) -> str:
        """
        :return: What should be where, in words.
        """
        return f"{self.frame_name} at {self.spot.label}"


@dataclass(kw_only=True, frozen=True)
class NotKnownHere:
    """
    One thing that belongs to a meal and that nobody can look for: the digital twin has
    no class for it, or nobody can tell where on the table it belongs.
    """

    frame_name: str
    """
    The frame for such things.
    """

    seat: int | None = None
    """
    The number of the seat that it belongs to.

    None if everybody shares it.
    """

    position: str | None = None
    """
    Where the frames say that it belongs, if that is what is not understood.
    """
