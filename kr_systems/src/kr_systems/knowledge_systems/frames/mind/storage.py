"""
How well a surface suits as the place where something is kept.  Its kind alone does not tell: a drawer is where forks
go, but not if it is a drawer of the fridge, and a shelf for mugs is one in the cupboard and not one below a table.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.entities import Surface
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Origin

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.mind.mind import Mind

SHUTS = "open"
"""The slot of whatever can be shut.  What is in a part of such furniture is in the furniture."""
FAMILY = 0.5
"""How much less it says that something is kept in a cabinet if this is a certain sort of cabinet."""


@dataclass(kw_only=True)
class Storage:
    """The places for one kind of thing."""

    mind: Mind
    usual: dict[str, float]
    """The kinds of places that are looked for, the best first, with how often such things are there."""
    known: dict[str, float]
    """The same with everything else that is known of where such things are kept."""

    def suits(self, entity: str) -> bool:
        """Whether that is what is meant by one of the usual places."""
        return self._rank(entity) is not None and not self._belongs_elsewhere(entity)

    def how_usual(self, entity: str) -> tuple[float, ...]:
        """The most usual place has the lowest.  Two with the same are equally usual."""
        rank, whole = self._rank(entity), self.mind.world.furniture_of(entity)
        return len(self.usual) if rank is None else rank, -self._support(whole or self._kind(entity))

    def order(self, entity: str) -> tuple[float, ...]:
        """In which order to name them.  Of those that are equally usual the plainest comes first."""
        return *self.how_usual(entity), bool(self.built_in(entity)), self.mind.world.furniture_of(entity) is not None

    def built_in(self, entity: str) -> tuple[str, ...]:
        """What is special about it, such as an oven or a sink that is built into it."""
        parts = dict.fromkeys(self.mind.world.built_with(entity))
        return tuple(part for part in parts if self.is_special(part))

    def why_not(self, entity: str) -> tuple[str, ...]:
        whole = self.mind.world.furniture_of(entity)
        return (f"it is a part of a {whole}",) if whole and self._belongs_elsewhere(entity) else ()

    def is_special(self, kind: str, general: str = Surface.__name__) -> bool:
        """
        Whether more is known of it than of its family, such as that a fridge is cold inside.  How it is built, which is
        all that a world model says, does not count, nor that it can be shut.
        """
        knowledge = self.mind.knowledge
        self.mind.resolver.wording.get_to_know(kind)
        if not knowledge.knows(kind):
            return False
        shared = knowledge.slots(knowledge.kind(general))
        slots = knowledge.slots(knowledge.kind(kind)).items()
        built = {SHUTS} | {name for name, slot in slots if slot.origin == Origin.WORLD_MODEL.value}
        return any(slot.is_background and name not in shared and name not in built for name, slot in slots)

    def _kind(self, entity: str) -> str:
        """Several surfaces of a kind have names of their own in the believed world."""
        name = self.mind.world.name_of(entity)
        return self.mind.world.kinds.get(name, name)

    def _rank(self, entity: str) -> int | None:
        """The first of the usual places that it is, or that it is a part of."""
        kind, whole = self._kind(entity), self.mind.world.furniture_of(entity)
        for rank, name in enumerate(self.usual):
            if self._is_a(kind, name) or whole and self._is_in(kind, whole, name):
                return rank
        return None

    def _is_a(self, kind: str, name: str) -> bool:
        knowledge = self.mind.knowledge
        self.mind.resolver.wording.get_to_know(kind)
        if not (knowledge.knows(kind) and knowledge.knows(name) and knowledge.is_kind_of(kind, name)):
            return False
        return not self.is_special(kind, name)

    def _is_in(self, kind: str, whole: str, name: str) -> bool:
        """A shelf of a fridge is in the fridge, but a drawer below a countertop is not on it."""
        if not self._is_a(whole, name) or self.is_special(kind):
            return False
        return SHUTS in self.mind.knowledge.slots(self.mind.knowledge.kind(whole))

    def _belongs_elsewhere(self, entity: str) -> bool:
        """Whether it is a part of something special where such things are not kept."""
        whole = self.mind.world.furniture_of(entity)
        return bool(whole) and self.is_special(whole) and not self._support(whole)

    def _support(self, kind: str) -> float:
        """How often such things are kept in that kind of furniture, as far as somebody said so."""
        family = (sure * FAMILY for name, sure in self.known.items() if self._is_a(kind, name))
        return self.known.get(kind) or max(family, default=0.0)
