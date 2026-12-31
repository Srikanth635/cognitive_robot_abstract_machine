"""
Finding the frame that fits, the way Minsky describes it: take the one that is expected, hold it against what is seen,
and if it fits badly, let the difference say which one to try next.  There is one procedure for things, rooms,
situations and stories.  They differ only in what is held against a frame, and in how close is close enough.
"""

from __future__ import annotations

import abc
import dataclasses
import typing
from collections.abc import Iterable
from dataclasses import dataclass

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase


@dataclass(frozen=True, kw_only=True)
class Difference:
    """One way in which something is unlike what a frame expects."""

    slot: str
    direction: str
    """'more' or 'less' for numbers, 'yes' or 'no' for truth values, or a word: what is there, not the frame."""
    size: float = dataclasses.field(default=1.0, compare=False)
    """How far from usual, by the measure of the matcher."""

    WORDS: typing.ClassVar[dict[tuple[str, str], str]] = {
        ("width", "more"): "unusually wide",
        ("width", "less"): "unusually narrow",
        ("height", "more"): "unusually tall",
        ("height", "less"): "unusually low",
        ("weight", "more"): "unusually heavy",
        ("weight", "less"): "unusually light",
        ("has_handle", "yes"): "with a handle",
        ("has_handle", "no"): "without a handle",
    }

    def __str__(self) -> str:
        if self.direction not in ("yes", "no", "more", "less"):
            usual = f"with {self.direction} as its {self.slot}"
            return {"material": f"made of {self.direction}", "form": f"in the form of a {self.direction}"}.get(
                self.slot, usual
            )
        if self.direction in ("yes", "no"):
            usual = f"{'with' if self.direction == 'yes' else 'without'} {self.slot.replace('_', ' ')}"
        else:
            usual = f"{self.slot} is {self.direction} than usual"
        return self.WORDS.get((self.slot, self.direction), usual)


def largest_first(differences: Iterable[Difference]) -> tuple[Difference, ...]:
    return tuple(sorted(differences, key=lambda difference: difference.size, reverse=True))


@dataclass(frozen=True, kw_only=True)
class Link:
    """An entry of the similarity network: not this, because of those differences, but this other one."""

    kind: str
    differences: tuple[Difference, ...]
    """Everything that spoke against it, in the order of the slots' names."""
    instead: str

    def __str__(self) -> str:
        return f"not a {self.kind} but {', '.join(map(str, self.differences))}: try {self.instead}"


@dataclass(frozen=True, kw_only=True)
class Fit:
    """How well one frame describes something."""

    kind: str
    distance: float
    """0 if everything is as the frame says."""
    differences: tuple[Difference, ...]
    """Only those too large to be normal variation, largest first."""
    is_ruled_out: bool = False
    """Something contradicts what is always so for such things, so no excuse can help."""

    @property
    def goodness(self) -> float:
        return round(1 - self.distance, 2)

    @property
    def signature(self) -> tuple[Difference, ...]:
        return tuple(sorted(self.differences, key=lambda difference: difference.slot))

    def __str__(self) -> str:
        return f"{self.kind} ({self.goodness:.2f})"


def left_over(support: float, against: float) -> float:
    """The distance of a frame whose parts are there or not: what speaks against it, as a part of all that counts."""
    return 1 - support / (support + against) if support else 1.0


def missed(confidence: float) -> float:
    """How much it counts that something usual is not so.  That counts only as far as it is more usual than not."""
    return max(0.0, 2 * confidence - 1)


Seen = typing.TypeVar("Seen")
"""What frames are held against."""
SomeFit = typing.TypeVar("SomeFit", bound=Fit)


class Holding(typing.Generic[Seen, SomeFit]):
    """What is seen, and how well each frame fits it that was held against it.  No frame is held against it twice."""

    def __init__(self, seen: Seen, fit: typing.Callable[[str, Seen], SomeFit | None]):
        self.seen, self._fit = seen, fit
        self._fits: dict[str, SomeFit | None] = {}

    def is_possible(self, kind: str) -> bool:
        if kind not in self._fits:
            self._fits[kind] = self._fit(kind, self.seen)
        return self._fits[kind] is not None

    def __getitem__(self, kind: str) -> SomeFit:
        if not self.is_possible(kind):
            raise KeyError(kind)
        return self._fits[kind]


@dataclass(frozen=True, kw_only=True)
class Search(typing.Generic[SomeFit]):
    """How a search for a frame went."""

    tried: tuple[str, ...]
    """The frames that were taken one after another, until one was good enough."""
    ranked: tuple[SomeFit, ...]
    """All that were compared, best first."""
    best: SomeFit | None
    """None if none is close enough."""

    @property
    def runners_up(self) -> tuple[SomeFit, ...]:
        return tuple(other for other in self.ranked if other is not self.best)

    @property
    def link(self) -> Link | None:
        """A shortcut worth remembering, if the first frame was wrong and another one is right."""
        first = next((fit for fit in self.ranked if self.tried and fit.kind == self.tried[0]), None)
        if first is None or self.best is None or self.best.differences:
            return None
        return link_between(first, self.best.kind)


def link_between(wrong: Fit, right: str) -> Link | None:
    if wrong.kind == right or not wrong.differences:
        return None
    return Link(kind=wrong.kind, differences=wrong.signature, instead=right)


class Threshold(typing.Protocol):
    @property
    def good(self) -> float:
        """A frame this close is taken without trying others."""


@dataclass(kw_only=True)
class Matcher(abc.ABC, typing.Generic[Seen, SomeFit]):
    """
    The search for the right frame, whatever it is that is to be recognised.  A subclass says how one frame is held
    against what is seen, and which fits are acceptable.
    """

    knowledge: KnowledgeBase

    compares_all: typing.ClassVar[bool] = True
    """Whether every frame is compared in the end, or only those that were tried, as for the many kinds of things."""

    @property
    @abc.abstractmethod
    def settings(self) -> Threshold:
        """What is close enough for this sort of frame."""

    @abc.abstractmethod
    def fit(self, kind: str, seen: Seen) -> SomeFit | None:
        """Hold one frame against what is seen.  None if it has nothing to do with it."""

    @abc.abstractmethod
    def is_acceptable(self, fit: SomeFit) -> bool:
        """Whether it can be this, if nothing fits better."""

    def closeness(self, fit: SomeFit, seen: Seen) -> tuple[float, ...]:
        """What fits are ranked by, the lowest first, among those that are acceptable."""
        return (fit.distance,)

    def in_order(self, kinds: list[str], held: Holding[Seen, SomeFit]) -> list[str]:
        """The frames that are worth trying, those that promise most first."""
        return kinds

    def refine(self, best: SomeFit, ranked: tuple[SomeFit, ...]) -> SomeFit:
        """Go on from the best one, if there is a reason to."""
        return best

    def has_same_trouble(self, kind: str, worst: Difference, held: Holding[Seen, SomeFit]) -> bool:
        """Whether a frame would fail for the same reason as the one before."""
        return worst in held[kind].differences

    def search(self, kinds: Iterable[str], seen: Seen, expected: Iterable[str] = ()) -> Search[SomeFit]:
        """
        Find the frame that fits best.

        :param expected: frames to try first.
        """
        held, order = Holding(seen, self.fit), {kind: number for number, kind in enumerate(dict.fromkeys(expected))}
        known = [kind for kind in kinds if not self.compares_all or held.is_possible(kind)]
        waiting = sorted(self.in_order(known, held), key=lambda kind: order.get(kind, len(order)))
        tried = self._try(waiting, held)
        compared = [kind for kind in known if kind in waiting] if self.compares_all else tried
        ranked = tuple(sorted((held[kind] for kind in compared), key=lambda fit: self._rank(fit, seen)))
        best = self.refine(ranked[0], ranked) if ranked else None
        if best is not None and not self.is_acceptable(best):
            best = None
        return Search(tried=tuple(tried), ranked=ranked, best=best)

    def _rank(self, fit: SomeFit, seen: Seen) -> tuple[float, ...]:
        return (not self.is_acceptable(fit), *self.closeness(fit, seen))

    def _try(self, waiting: list[str], held: Holding[Seen, SomeFit]) -> list[str]:
        """Take one frame after another, until one is good."""
        tried: list[str] = []
        candidate = waiting[0] if waiting else None
        while candidate:
            tried.append(candidate)
            fit = held[candidate]
            if fit.distance <= self.settings.good and not fit.differences:
                break
            waiting = [kind for kind in waiting if kind != candidate]
            candidate = self._instead(fit, waiting, held)
        return tried

    def _instead(self, fit: SomeFit, waiting: list[str], held: Holding[Seen, SomeFit]) -> str | None:
        """The frame to try after one that fits badly."""
        if not waiting:
            return None
        if not fit.differences:
            return waiting[0]
        for link in self.knowledge.similarities:
            if (link.kind, link.differences) == (fit.kind, fit.signature) and link.instead in waiting:
                return link.instead
        unlike = {(difference.slot, difference.direction) for difference in fit.differences}
        for advice in self.knowledge.advice:
            if advice.kind == fit.kind and (advice.slot, advice.direction) in unlike and advice.instead in waiting:
                return advice.instead
        return min(waiting, key=lambda kind: self.has_same_trouble(kind, fit.differences[0], held))
