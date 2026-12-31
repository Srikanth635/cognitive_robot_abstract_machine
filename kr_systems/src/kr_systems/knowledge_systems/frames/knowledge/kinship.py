"""
Whether a learned kind is in the right family.  The parent of a new kind is chosen before much is
known about it.  Once a few of them have been measured, they can be held against their relatives.
"""

from __future__ import annotations

import statistics
import typing
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase


@dataclass(frozen=True, kw_only=True)
class Resemblance:
    """The kind in a family that something is most like."""

    family: str
    relative: str
    distance: float
    """Mean relative difference in size and weight, plus something if only one has a handle."""


@dataclass(frozen=True, kw_only=True)
class Move:
    """A learned kind that belongs somewhere else."""

    kind: str
    before: Resemblance
    after: Resemblance

    def __str__(self) -> str:
        return (
            f"{self.kind} is now a kind of {self.after.family}, not of {self.before.family}: "
            f"it is much more like a {self.after.relative} than like a {self.before.relative}"
        )


@dataclass(kw_only=True)
class Kinship:
    knowledge: KnowledgeBase

    LOOKS: typing.ClassVar[tuple[str, ...]] = ("width", "height", "has_handle", "weight")

    def better_family(self, name: str, context: str) -> Move | None:
        """Where a kind should move to, or None if it had better stay."""
        description = self.knowledge.learned_kinds.get(name)
        if description is None or not self.knowledge.is_kind_of(name, Item.__name__):
            return None  # what people wrote stays, and only items are measured
        looks = self._measured(name)
        if looks is None:
            return None
        now = self._resemblance(name, description.parent, looks, context)
        if now is None:
            return None  # the first of its family, so nothing speaks against it
        options = [
            found
            for family in self._families(name)
            if (found := self._resemblance(name, family, looks, context))
            and found.distance
            <= min(self.knowledge.settings.family.close, self.knowledge.settings.family.clearly * now.distance)
            and self._can_leave_for(name, family)
        ]
        if not options:
            return None
        return Move(kind=name, before=now, after=min(options, key=lambda found: found.distance))

    def _measured(self, name: str) -> dict[str, Value] | None:
        """What was observed of a kind, without what was only assumed.  None if that is too little."""
        seen = {slot: [e.value for e in self.knowledge.sightings(name, slot)] for slot in self.LOOKS}
        if (
            any(len(seen[slot]) < self.knowledge.settings.family.enough for slot in ("width", "height"))
            or not seen["weight"]
        ):
            return None
        return {slot: statistics.median_low(values) for slot, values in seen.items() if values}

    def _families(self, name: str) -> list[str]:
        """Every other class of items that has classes below it, and that it has not left before."""
        formerly = self.knowledge.learned_kinds[name].formerly
        parents = dict.fromkeys(kind.__base__ for kind in self.knowledge.kinds if issubclass(kind, Item))
        return [
            parent.__name__
            for parent in parents
            if issubclass(parent, Item)
            and parent.__name__ not in formerly
            and not self.knowledge.is_kind_of(parent.__name__, name)
        ]

    def _resemblance(self, name: str, family: str, looks: dict[str, Value], context: str) -> Resemblance | None:
        """Its nearest relative directly below a class.  None if there is nobody to compare it with."""
        members = [
            kind
            for kind in self.knowledge.kinds
            if kind.__base__ is self.knowledge.kind(family)
            and kind.__name__ != name
            and not self.knowledge.is_provisional(kind.__name__)
        ]
        found = [
            Resemblance(family=family, relative=kind.__name__, distance=distance)
            for kind in members
            if (distance := self._distance(looks, kind, context)) is not None
        ]
        return min(found, key=lambda resemblance: resemblance.distance, default=None)

    def _distance(self, looks: dict[str, Value], kind: type[Entity], context: str) -> float | None:
        slots = self.knowledge.slots(kind, context)
        if slots["width"].typical is None or slots["height"].typical is None:
            return None  # a class of classes, which looks like nothing in particular
        differences, unlike = [], 0.0
        for name, value in looks.items():
            typical = slots[name].typical
            if typical is None:
                continue
            if isinstance(value, bool):
                unlike += self.knowledge.settings.family.handle * (value != typical)
            else:
                differences.append(abs(value - typical) / max(value, typical))
        return statistics.mean(differences) + unlike

    def _can_leave_for(self, name: str, family: str) -> bool:
        """
        Whether it could still do in the new family what it has been doing.  A carton that milk was
        poured from has shown that it is a vessel, whatever it looks like.
        """
        new = self.knowledge.kind(family)
        known = self.knowledge.slots(new)
        observed = self.knowledge.observed_slots(name)
        return observed <= set(known) and all(issubclass(new, role) for role in self.knowledge.roles_of(name))
