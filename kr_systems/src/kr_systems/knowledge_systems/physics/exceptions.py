"""
What can go wrong when the physics system is asked.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass

from kr_systems import KnowledgeError
from krrood.exceptions import DataclassException


@dataclass(kw_only=True)
class PhysicsError(KnowledgeError, DataclassException, ABC):
    """
    Something is wrong with what somebody asked or observed.
    """


@dataclass(kw_only=True)
class NotPositive(PhysicsError):
    """
    Raised when a press, a speed, a height or a margin is zero or less.
    """

    quantity_name: str
    """
    What has to be positive.
    """

    given: float
    """
    What was given for it.
    """

    def error_message(self) -> str:
        return f"The {self.quantity_name} is {self.given:g}, and has to be positive."

    def suggest_correction(self) -> str:
        return "Give it in the units of the SI, as a number above zero."


@dataclass(kw_only=True)
class ThingNotRecognized(PhysicsError):
    """
    Raised when the system is asked about something that it cannot read.
    """

    given_type: type
    """
    The type of what was given.
    """

    def error_message(self) -> str:
        return f"A {self.given_type.__name__} is nothing that can be asked about."

    def suggest_correction(self) -> str:
        return (
            "Give the name of a sort of thing, or use the system of physics.digital_twin for "
            "annotations of the digital twin."
        )


@dataclass(kw_only=True)
class NoSuchTrait(PhysicsError):
    """
    Raised when somebody asks about or observes a trait that there is not.
    """

    given: str
    """
    The name that was given.
    """

    possible: tuple[str, ...]
    """
    The names that there are.
    """

    def error_message(self) -> str:
        return f"There is no physical trait {self.given!r}."

    def suggest_correction(self) -> str:
        return f"Use one of {', '.join(self.possible)}."


@dataclass(kw_only=True)
class ImpossibleObservation(PhysicsError):
    """
    Raised when something was observed that no thing can have.
    """

    trait_name: str
    """
    The trait.
    """

    observed: float
    """
    What was given for it.
    """

    possible: str
    """
    What it can be, in words.
    """

    def error_message(self) -> str:
        return f"{self.trait_name} cannot be {self.observed:g}."

    def suggest_correction(self) -> str:
        return f"It has to be {self.possible}, in the units of the SI."


@dataclass(kw_only=True)
class StateOfNoSingleThing(PhysicsError):
    """
    Raised when something is observed of a sort that only one thing can have at a time.
    """

    trait_name: str
    """
    The trait.
    """

    sort: str
    """
    The sort of thing that it was said of.
    """

    def error_message(self) -> str:
        return f"{self.trait_name} says how one thing is now, and nothing of every {self.sort}."

    def suggest_correction(self) -> str:
        return "Give the thing itself, or observe empty_mass or full_mass of the sort."


@dataclass(kw_only=True)
class NoSingleMotor(PhysicsError):
    """
    Raised when it is not one motor that closes both fingers of a simulated hand.
    """

    hand_name: str
    """
    The hand.
    """

    found: int
    """
    How many motors move both fingertips.
    """

    def error_message(self) -> str:
        return f"{self.found} motors move both fingertips of {self.hand_name}."

    def suggest_correction(self) -> str:
        return "Set the press only for hands whose two fingers are closed by one motor."
