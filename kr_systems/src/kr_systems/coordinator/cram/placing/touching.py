"""
What tells whether a thing stands on something.

The digital twin believes a surface to be where it was last seen. If it is really a
little higher or lower, only a sense that does not ask the twin can tell.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from krrood.entity_query_language.factories import entity, variable
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Self


@dataclass(kw_only=True, eq=False)
class SenseOfTouch(ABC):
    """
    Tells what a thing stands on.
    """

    def __deepcopy__(self, memo: dict) -> Self:
        """
        Trials share it with the plan, since there is only one robot that feels.
        """
        return self

    @abstractmethod
    def find_support(self, *, thing: Body, others: list[Body]) -> Body | None:
        """
        :param others: What it could stand on.
        :return: What the thing stands on now, if anything.
        """


@dataclass(kw_only=True, eq=False)
class SeenInTheTwin(SenseOfTouch):
    """
    Asks the digital twin, which is right as long as its heights are.
    """

    contact_tolerance: float = 0.001
    """
    How far apart two bodies may be and still touch, in m.
    """

    def find_support(self, *, thing: Body, others: list[Body]) -> Body | None:
        other = variable(Body, domain=others)
        stands = SupportedBy(
            supported=thing,
            supporting=other,
            contact_tolerance=self.contact_tolerance,
        )
        return next(iter(entity(other).where(stands).tolist()), None)
