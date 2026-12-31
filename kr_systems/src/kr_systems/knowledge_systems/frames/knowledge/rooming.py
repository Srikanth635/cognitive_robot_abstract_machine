"""
Working out what sort of room this is from the surfaces in it, by the same procedure as for things and
situations.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence, Source
from kr_systems.knowledge_systems.frames.knowledge.matching import (
    Difference,
    Fit,
    Holding,
    Matcher,
    largest_first,
    left_over,
    missed,
)
from kr_systems.knowledge_systems.frames.knowledge.settings import Rooms


@dataclass(frozen=True, kw_only=True)
class RoomFit(Fit):
    because: tuple[str, ...]
    """Surfaces that such a room has."""


@dataclass(frozen=True, kw_only=True)
class RoomMatch:
    fit: RoomFit
    runners_up: tuple[RoomFit, ...]
    tried: tuple[str, ...]
    clearly: float
    """How far ahead of the others it has to be."""

    @property
    def kind(self) -> str:
        return self.fit.kind

    @property
    def is_clear(self) -> bool:
        """Whether nothing else comes close, so that what was seen can be learned as true of such rooms."""
        rival = max((other.goodness for other in self.runners_up), default=0.0)
        return self.fit.goodness - rival >= self.clearly

    def __str__(self) -> str:
        rival = self.runners_up[0] if self.runners_up else None
        rather = f", rather than {rival}" if rival and rival.because else ""
        why = " and ".join(self.fit.because)
        return f"I took the room to be a {self.kind} ({self.fit.goodness:.2f}), because it has {why}{rather}."


@dataclass(kw_only=True)
class RoomMatcher(Matcher[typing.Collection[str], RoomFit]):
    context: str

    @property
    def settings(self) -> Rooms:
        return self.knowledge.settings.rooms

    def recognise(self, surfaces: typing.Collection[str]) -> RoomMatch | None:
        """
        :param surfaces: the kinds of surface on the map, which is taken to be complete.
        """
        found = self.search([scene.__name__ for scene in self.knowledge.scenes.values()], surfaces)
        if found.best is None:
            return None
        return RoomMatch(fit=found.best, runners_up=found.runners_up, tried=found.tried, clearly=self.settings.clearly)

    def in_order(self, kinds: list[str], held: Holding[typing.Collection[str], RoomFit]) -> list[str]:
        return sorted(kinds, key=lambda kind: -len(held[kind].because))

    def closeness(self, fit: RoomFit, seen: typing.Collection[str]) -> tuple[float, ...]:
        return fit.distance, -len(fit.because)

    def is_acceptable(self, fit: RoomFit) -> bool:
        return fit.distance <= self.settings.acceptable

    def fit(self, kind: str, seen: typing.Collection[str]) -> RoomFit:
        usual = self.knowledge.expected_surfaces(self.knowledge.scene(kind), self.context)
        here = {name for name in usual if any(self._is_one(surface, name) for surface in seen)}
        support, against, differences = 0.0, 0.0, []
        for name, slot in usual.items():
            if (name in here) == slot.typical:
                support += slot.confidence if name in here else 0.0
                continue
            weight = missed(slot.confidence)
            against += weight
            if weight >= self.settings.matters:
                differences.append(Difference(slot=name, direction="yes" if name in here else "no", size=weight))
        strange = [s for s in seen if not any(self._is_one(s, name) for name in usual) and self._is_kept_to(s)]
        against += self.settings.unexpected * len(strange)
        return RoomFit(
            kind=kind,
            distance=left_over(support, against),
            differences=largest_first(differences),
            because=tuple(name for name, slot in usual.items() if name in here and slot.typical),
        )

    def learn(self, kind: str, surfaces: typing.Collection[str], source: Source, visit: str | None) -> None:
        """What a room of this sort has here."""
        usual = self.knowledge.expected_surfaces(self.knowledge.scene(kind), self.context)
        for name in dict.fromkeys([*usual, *(s for s in surfaces if self._is_kept_to(s))]):
            evidence = Evidence(
                kind=kind,
                slot=name,
                value=any(self._is_one(surface, name) for surface in surfaces),
                source=source,
                context=self.context,
                individual=self.context,
                visit=visit,
            )
            self.knowledge.record(evidence)

    def _is_one(self, surface: str, name: str) -> bool:
        return surface == name or self.knowledge.knows(name) and self.knowledge.is_kind_of(surface, name)

    def _is_kept_to(self, surface: str) -> bool:
        """Whether it tells anything.  Every room has a floor."""
        return not self.knowledge.knows(surface) or getattr(self.knowledge.kind(surface), "keeps_things", True)
