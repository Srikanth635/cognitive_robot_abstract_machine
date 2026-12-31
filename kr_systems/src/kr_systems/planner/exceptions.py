"""
The errors of the planner.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException
from typing_extensions import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from kr_systems.planner.table_setting.goals import SetTable


# %% what the frames say


@dataclass(kw_only=True)
class PositionNotKnown(DataclassException):
    """
    Raised when a frame puts something at a position that has no area at a seat.
    """

    words: str
    """
    How the frame describes the position.
    """

    known_words: tuple[str, ...]
    """
    The descriptions that have an area.
    """

    def error_message(self) -> str:
        return f"No area at a seat is called {self.words!r}."

    def suggest_correction(self) -> str:
        return f"Use one of these in the frame: {', '.join(self.known_words)}."


# %% the table


@dataclass(kw_only=True)
class TableDoesNotSuit(DataclassException):
    """
    Raised when a goal names a table that is too small for it, or has no flat top.
    """

    goal: SetTable
    """
    The goal.
    """

    def error_message(self) -> str:
        name = self.goal.table.root.name.name
        return f"The table {name} has no room for {self.goal.people} people."

    def suggest_correction(self) -> str:
        return "Leave the table open, so that one with enough room is found."


@dataclass(kw_only=True)
class CannotBeStated(DataclassException):
    """
    Raised if something in the digital twin is not what an action of CRAM works with.
    """

    filler: Any
    """
    What it is.
    """

    wanted: type
    """
    What the action works with.
    """

    def error_message(self) -> str:
        """
        :return: What does not fit.
        """
        return f"{type(self.filler).__name__} is no {self.wanted.__name__}."

    def suggest_correction(self) -> str:
        """
        :return: What can be done.
        """
        return "Another action of CRAM has to be linked to the frame."
