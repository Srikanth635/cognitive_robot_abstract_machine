"""
What bodies are expected to touch and to be held by, so that anything else is told when
it happens.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from semantic_digital_twin.robots.robot_parts import EndEffector
from semantic_digital_twin.world_description.world_entity import Body

# %% policies


class ContactPolicy(ABC):
    """
    Says which contacts and which hold are expected while something is done.
    """

    @property
    @abstractmethod
    def manipulator(self) -> EndEffector:
        """
        What the contacts and the hold are of.
        """

    @abstractmethod
    def find_unexpected_body(self, *, touching: frozenset[Body]) -> Body | None:
        """
        :param touching: Two bodies that touch.
        :return: The one that should not be touched, ``None`` when the contact is
            expected.
        """

    @abstractmethod
    def is_hold_expected(self, *, manipulator: EndEffector, body: Body) -> bool:
        """
        :return: Whether the manipulator, once it holds the body, is expected to go on
            holding it.
        """


@dataclass(kw_only=True)
class HeldBodyPolicy(ContactPolicy, ABC):
    """
    A held body is to stay in the hand that holds it.
    """

    held: Body
    """
    The body held.
    """

    hand: EndEffector
    """
    The hand that holds it.
    """

    @property
    def manipulator(self) -> EndEffector:
        return self.hand

    def is_hold_expected(self, *, manipulator: EndEffector, body: Body) -> bool:
        return manipulator is self.hand and body is self.held


@dataclass(kw_only=True)
class OnlyTheHoldingHand(HeldBodyPolicy):
    """
    A held body is to touch nothing but the hand that holds it.
    """

    def find_unexpected_body(self, *, touching: frozenset[Body]) -> Body | None:
        if self.held not in touching:
            return None
        (touched,) = touching - {self.held}
        if touched in self.hand.kinematic_structure_entities:
            return None
        return touched
