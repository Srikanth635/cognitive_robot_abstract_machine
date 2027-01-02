"""Where the ideas are from, what sorts of variables there are, and the errors."""

from __future__ import annotations

import enum
from dataclasses import dataclass

from krrood.exceptions import DataclassException

from kr_systems import KnowledgeError, NotDescribed

PEARL_2009 = "Pearl 2009"
WOODWARD_2003 = "Woodward 2003"
HALPERN_2015 = "Halpern 2015"
HALPERN_HITCHCOCK_2015 = "Halpern and Hitchcock 2015"
MALDONADO_2025 = "Maldonado, Krumme, Zetzsche, Didelez and Schill 2025"
DIEHL_2022 = "Diehl and Ramirez-Amaro 2022"
DIEHL_2023 = "Diehl and Ramirez-Amaro 2023"
HALPERN_HITCHCOCK_2010 = "Halpern and Hitchcock 2010"
OURS = "ours"
"""What none of the papers says.  Whatever a language model said has the name of the model instead."""


class CausalError(KnowledgeError):
    """Something is wrong with what somebody asked or said."""


class NoSuchModel(CausalError, NotDescribed):
    """There is no causal model for something, and the text says why."""


@dataclass(kw_only=True)
class CannotTakePart(CausalError, DataclassException):
    """Somebody named a thing for a part that it cannot play, by what the digital twin says that it is."""

    action: str
    """What was to be done."""
    role: str
    """The part."""
    is_a: str
    """What the thing is."""

    def error_message(self) -> str:
        return f"The {self.role} of {self.action!r} cannot be a {self.is_a}."

    def suggest_correction(self) -> str:
        return f"Name another thing as the {self.role}, or correct what the digital twin says of this one."


class Mishap(enum.StrEnum):
    """What anybody can see go wrong in an action, whatever its causal model calls it."""

    LOST = "the thing is not in the hand any more"
    TOUCHED = "something was touched that was in the way"


class SourceOfNumber(enum.StrEnum):
    """Who says a number of a thing or of what is done."""

    WORLD = "the digital twin"
    PLAN = "what was decided"
    PROPERTIES = "the properties"
    """What is usual of such things, or noted of this one."""
    PHYSICS = "the physics"
    """What it worked out for this thing."""


class Role(enum.StrEnum):
    """What decides the value of a variable."""

    CHOSEN = "chosen"
    """Whoever acts can set it, such as how fast to tilt."""
    GIVEN = "given"
    """It is as it is when the action begins, such as how full the carton is."""
    FOLLOWS = "follows"
    """Other variables of the model decide it, by a mechanism."""


class Known(enum.StrEnum):
    """How the value in a situation came about."""

    OBSERVED = "observed"
    """Somebody said that it is so, or measured it."""
    ASSUMED = "assumed"
    """Nobody said anything, so it is taken to be as usual, or as it has to be to explain what was observed."""
    SET = "set"
    """It was set from outside, whatever would have decided it otherwise.  Pearl writes do(X=x)."""
    FOLLOWS = "follows"
    """A mechanism gives it."""
