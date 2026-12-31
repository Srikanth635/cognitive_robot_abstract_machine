"""
What can go wrong when the physics system is asked.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass

from kr_systems.knowledge_core import KnowledgeError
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
            "Give the name of a sort of thing, or use the system of physics_sdt for "
            "annotations of the digital twin."
        )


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
