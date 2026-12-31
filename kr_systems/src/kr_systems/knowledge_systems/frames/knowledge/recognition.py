"""
Working out what a thing is from what it looks like.
"""

from __future__ import annotations

import abc
import dataclasses
from collections.abc import Iterator
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.entities import Item
from kr_systems.knowledge_systems.frames.frame_classes.fixed import contradicted
from kr_systems.knowledge_systems.frames.frame_classes.sides import OUTLINE, tells
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value
from kr_systems.knowledge_systems.frames.knowledge.excusing import Excuse, Excuser
from kr_systems.knowledge_systems.frames.knowledge.matching import Difference, Fit, Holding, Link, Matcher, Search, largest_first
from kr_systems.knowledge_systems.frames.knowledge.settings import Recognising


@dataclass(frozen=True, kw_only=True)
class Viewpoint:
    """From where something was seen, and what one is looking for."""

    seen_from: str | None = None
    wanted: frozenset[str] = frozenset()
    """Kinds that would be of use now.  Somebody who wants to drink sees a cup in what might be a flowerpot."""
    others: dict[str, dict[str, Value]] = field(default_factory=dict)
    """What was seen of it from other sides, by side."""


PLAIN = Viewpoint()


@dataclass(frozen=True, kw_only=True)
class Appearance:
    """What a thing looks like, and where one is."""

    features: dict[str, Value]
    context: str | None
    view: Viewpoint = PLAIN


@dataclass(frozen=True, kw_only=True)
class Recognition:
    kind: str
    excuse: str | None = None
    """Why it counts as one although something is unusual."""
    reasons: tuple[Excuse, ...] = ()
    """How that may have come about, and what follows from it."""
    tried: tuple[str, ...] = ()
    """The frames that were held against it, in order."""
    link: Link | None = None
    """A shortcut worth remembering, if the first frame was wrong."""

    @property
    def is_certain(self) -> bool:
        """Whether it may be learned from."""
        return self.excuse is None and self.kind != Item.__name__


class Recogniser(abc.ABC):
    @abc.abstractmethod
    def recognise(
        self, features: dict[str, Value], place: str | None, context: str, view: Viewpoint = PLAIN
    ) -> Recognition:
        """
        What a thing with these features, found at this place, is.  An ``Item`` if nothing fits.

        :param view: from where it was seen, and what for.
        """

    @abc.abstractmethod
    def is_rather(self, kind: str, than: str, features: dict[str, Value], context: str) -> bool:
        """Whether something is better described as this kind than as what it was taken for."""


@dataclass(kw_only=True)
class FrameMatcher(Matcher[Appearance, Fit], Recogniser):
    """
    For things.  The distance is the mean deviation in size and weight, plus one for every yes-or-no slot that differs.
    """

    compares_all = False

    @property
    def settings(self) -> Recognising:
        return self.knowledge.settings.recognising

    def recognise(
        self, features: dict[str, Value], place: str | None, context: str, view: Viewpoint = PLAIN
    ) -> Recognition:
        seen = Appearance(features=features, context=context, view=view)
        expected = sorted(self._expected(place, context), key=lambda name: name not in view.wanted)
        found = self.search(expected, seen)
        if found.best is None:
            return self._toy(found, seen) or Recognition(kind=Item.__name__, tried=found.tried)
        best = found.best
        return Recognition(
            kind=best.kind,
            excuse=f"{best.kind}, but {best.differences[0]}" if best.differences else None,
            reasons=self.reasons(best, seen, {}),
            tried=found.tried,
            link=found.link,
        )

    def closeness(self, fit: Fit, seen: Appearance) -> tuple[float, ...]:
        is_wanted = fit.kind in seen.view.wanted
        return len(fit.differences), fit.distance - self.settings.for_the_purpose * is_wanted

    def rivals(self, kind: str, seen: Appearance) -> list[str]:
        """What it could be just as well, by what was seen of it, the closest first."""
        taken = self.fit(kind, seen)
        fits = [self.fit(other, seen) for other in self._expected(None, seen.context) if other != kind]
        close = [
            fit
            for fit in fits
            if len(fit.differences) <= len(taken.differences)
            and self.is_acceptable(fit)
            and fit.distance <= taken.distance + self.settings.good
        ]
        return [fit.kind for fit in sorted(close, key=lambda fit: fit.distance)]

    def has_same_trouble(self, kind: str, worst: Difference, held: Holding[Appearance, Fit]) -> bool:
        """Only the one slot is looked at, which tells whether it is worth to try the frame."""
        features, others = held.seen.features, held.seen.view.others
        view = dataclasses.replace(
            held.seen.view, others={side: _only(worst.slot, seen) for side, seen in others.items()}
        )
        only = dataclasses.replace(held.seen, features=_only(worst.slot, features), view=view)
        return bool(self.fit(kind, only).differences)

    def reasons(self, fit: Fit, seen: Appearance, state: dict[str, Value]) -> tuple[Excuse, ...]:
        """
        Why something may be what it is taken for although it looks otherwise.

        :param state: what was seen of it besides, such as cracks.
        """
        slots = self.knowledge.slots(self.knowledge.kind(fit.kind), seen.context)
        excuser = Excuser(settings=self.knowledge.settings.excusing)
        found = excuser.of(fit, state, slots)
        return (*([found] if found else []), *excuser.unseen(seen.features, seen.view, slots))

    def _toy(self, found: Search[Fit], seen: Appearance) -> Recognition | None:
        """Nothing is like it as it is, but something may be if it were larger."""
        excuser = Excuser(settings=self.knowledge.settings.excusing)
        possible = [fit for fit in found.ranked if not fit.is_ruled_out]
        for fit in sorted(possible, key=lambda fit: (fit.distance, found.tried.index(fit.kind))):
            slots = self.knowledge.slots(self.knowledge.kind(fit.kind), seen.context)
            if reason := excuser.toy(seen.features, fit, slots):
                excuse = f"{fit.kind}, but far too small"
                return Recognition(kind=fit.kind, excuse=excuse, reasons=(reason,), tried=found.tried)
        return None

    def is_rather(self, kind: str, than: str, features: dict[str, Value], context: str) -> bool:
        if not self.has_looks(kind):
            return False
        seen = Appearance(features=features, context=context)
        fit = self.fit(kind, seen)
        if fit.differences:
            return False
        return not self.has_looks(than) or fit.distance < self.fit(than, seen).distance

    def fit(self, kind: str, seen: Appearance) -> Fit:
        deviations, differences, unlike = [], [], 0.0
        for slot, value in self._told(kind, seen):
            name, usual, typical = slot.name, slot.usual, slot.typical
            if typical is None:
                continue
            if isinstance(typical, str):
                surprise = 0.0 if value in usual else sum(usual.values())
                unlike += self.settings.word * surprise
                if surprise >= self.settings.always:
                    differences.append(Difference(slot=name, direction=str(value), size=surprise))
                continue
            if isinstance(value, bool):
                deviation = float(value != typical)
                unlike += deviation
                is_normal = value == typical
                direction = "yes" if value else "no"
            else:
                deviation = self._deviation(slot, value)
                is_normal = self._is_normal(slot, value)
                direction = "more" if value > typical else "less"
                deviations.append(deviation)
            if not is_normal:
                differences.append(Difference(slot=name, direction=direction, size=deviation))
        seen_at_all = {
            name: value for side in (seen.features, *seen.view.others.values()) for name, value in side.items()
        }
        is_ruled_out = bool(contradicted(self.knowledge.kind(kind), seen_at_all))
        distance = unlike + (sum(deviations) / len(deviations) if deviations else 1.0)
        return Fit(kind=kind, distance=distance, differences=largest_first(differences), is_ruled_out=is_ruled_out)

    def _told(self, kind: str, seen: Appearance) -> Iterator[tuple[Slot, Value]]:
        """
        Every terminal that something was seen for, with that.  Those that the sides share are only counted once, and
        each side has its own outline.
        """
        known: set[str] = set()
        for side, features in ((seen.view.seen_from, seen.features), *seen.view.others.items()):
            slots = self.knowledge.looks(kind, side, seen.context)
            for name, value in features.items():
                if name in slots and name not in known and tells(name, value, side):
                    known |= {name} - {OUTLINE}
                    yield slots[name], value

    def _deviation(self, slot: Slot, value: float) -> float:
        """
        How far a number is from what is typical: as a part of it, or, if it is known how much such things vary, on a
        scale on which half of the usual range is just about normal.
        """
        if (known := slot.usual_range) and known[0] < known[1]:
            return self.settings.normal_for(slot.name) * abs(value - slot.typical) / ((known[1] - known[0]) / 2)
        return abs(value - slot.typical) / max(abs(value), abs(slot.typical), 1e-9)

    def _is_normal(self, slot: Slot, value: float) -> bool:
        if known := slot.usual_range:
            return known[0] <= value <= known[1]
        return self._deviation(slot, value) <= self.settings.normal_for(slot.name)

    def is_acceptable(self, fit: Fit) -> bool:
        if fit.is_ruled_out or len(fit.differences) > 1:
            return False
        return all(
            d.direction not in ("more", "less")
            or d.size <= self.settings.excusable.get(d.slot, self.settings.usually_excusable)
            for d in fit.differences
        )

    def _expected(self, place: str | None, context: str) -> list[str]:
        """Every frame that says what its things look like, starting with those usual at this place."""
        here = list(self.knowledge.usual_contents(place, context)) if place else []
        others = [kind.__name__ for kind in self.knowledge.kinds if issubclass(kind, Item)]
        return [name for name in dict.fromkeys([*here, *others]) if self.has_looks(name)]

    def has_looks(self, name: str) -> bool:
        """Whether its frame says how large such things are, without which nothing can be held against it."""
        slots = self.knowledge.slots(self.knowledge.kind(name))
        return slots["width"].typical is not None and slots["height"].typical is not None


def _only(slot: str, features: dict[str, Value]) -> dict[str, Value]:
    return {slot: features[slot]} if slot in features else {}
