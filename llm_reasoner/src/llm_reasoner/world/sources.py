"""
Where a belief state finds the individuals of its world.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from typing_extensions import Any


# %% sources
@dataclass(frozen=True, kw_only=True)
class WorldSource(ABC):
    """
    The individuals a world has, as an adapter of one world model gives them.
    """

    @abstractmethod
    def individuals(self) -> list[Any]:
        """
        :return: Every individual living in the world.
        """

    @abstractmethod
    def revision(self) -> str:
        """
        :return: The revision of the world's contents, which changes whenever they
            change.
        """

    def individuals_of(self, *, kind: type) -> list[Any]:
        """
        :param kind: A kind of individual.
        :return: The individuals of the kind and of the kinds specialising it, in the
            order the world lists them.
        """
        return [
            individual
            for individual in self.individuals()
            if isinstance(individual, kind)
        ]
