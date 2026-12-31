"""
The errors of what connects the coordinator to CRAM.
"""

from __future__ import annotations

from dataclasses import dataclass

from kr_systems.coordinator_oo.exceptions import CoordinationError


@dataclass(kw_only=True)
class StandsOnNothingKnown(CoordinationError, ValueError):
    """
    Raised when it is asked where a thing stands, and the digital twin knows nothing
    under it as a surface.
    """

    thing_name: str
    """
    The name of the thing.
    """

    def error_message(self) -> str:
        return f"{self.thing_name} stands on nothing that is known as a surface."

    def suggest_correction(self) -> str:
        return "Annotate what it stands on as something with a supporting surface."


@dataclass(kw_only=True)
class FramesCannotSay(CoordinationError, LookupError):
    """
    Raised when the frames have no advice for an action.
    """

    problem: str
    """
    The reason, in the words of the frames.
    """

    def error_message(self) -> str:
        return self.problem

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NoPredicateForThat(CoordinationError, ValueError):
    """
    Raised when a spot is said in words that the digital twin has no predicate for.
    """

    words: str
    """
    The words.
    """

    known: list[str]
    """
    The words that there is one for.
    """

    def error_message(self) -> str:
        return f"The digital twin has no predicate for {self.words!r}."

    def suggest_correction(self) -> str:
        return f"Say it with one of these: {', '.join(self.known)}."


@dataclass(kw_only=True)
class NobodyLooksThere(CoordinationError, ValueError):
    """
    Raised when a side of a thing is meant as the robot sees it, and the robot looks the
    other way.
    """

    thing_name: str
    """
    The name of the thing.
    """

    def error_message(self) -> str:
        return f"{self.thing_name} is behind the robot, so its sides are not clear."

    def suggest_correction(self) -> str:
        return "Say from where it is looked at."
