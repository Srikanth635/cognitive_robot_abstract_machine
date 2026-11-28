"""
Where a belief state finds the individuals of its world.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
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

    def individuals_by_kind_name(self) -> dict[str, list[Any]]:
        """
        :return: The individuals of each kind that tells individuals of the world apart,
            by the kind's name: the type of every individual and whatever it
            specialises, less what every individual is of without being its type.
        """
        individuals = self.individuals()
        types = list(dict.fromkeys(type(individual) for individual in individuals))
        kinds_by_name: dict[str, list[type]] = defaultdict(list)
        for kind in dict.fromkeys(
            kind for individual_type in types for kind in individual_type.__mro__
        ):
            if kind in types or not all(issubclass(each, kind) for each in types):
                kinds_by_name[kind.__name__].append(kind)
        return {
            kind_name: [
                individual
                for individual in individuals
                if isinstance(individual, tuple(kinds))
            ]
            for kind_name, kinds in kinds_by_name.items()
        }
