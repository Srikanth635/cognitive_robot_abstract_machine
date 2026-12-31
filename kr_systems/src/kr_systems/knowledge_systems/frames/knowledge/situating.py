"""
Working out what is going on.
"""

from __future__ import annotations

import abc
import dataclasses
import itertools
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Surface
from kr_systems.knowledge_systems.frames.frame_classes.expectations import Verdict
from kr_systems.knowledge_systems.frames.frame_classes.situations import Relation, Situation, SituationDescription, Terminal
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot
from kr_systems.knowledge_systems.frames.knowledge.matching import (
    Difference,
    Fit,
    Holding,
    Link,
    Matcher,
    largest_first,
    left_over,
    link_between,
    missed,
)
from kr_systems.knowledge_systems.frames.knowledge.settings import Situations


@dataclass(frozen=True, kw_only=True)
class Filler:
    """Something that has its place in a situation."""

    thing: Entity
    sure: float
    """That it is there, and as the terminal wants it."""


@dataclass(frozen=True, kw_only=True)
class Filling:
    """What is known about one terminal."""

    is_filled: bool | None
    """None if nobody has looked, or it cannot be told."""
    by: tuple[Filler, ...] = ()
    sure: float = 1.0
    if_apart: str | None = None
    """In words, why it is not filled, if there is something that does not belong to the rest."""

    def only(self, fillers: tuple[Filler, ...], if_apart: str) -> Filling:
        """The same, if only some of the things belong to the rest."""
        if fillers:
            return Filling(is_filled=True, by=fillers, sure=max(filler.sure for filler in fillers))
        return Filling(is_filled=False, sure=self.sure, if_apart=if_apart)


@dataclass(frozen=True, kw_only=True)
class Sign:
    """What a clue comes down to without the single thing that shows it, so that it can be compared with another day."""

    kind: str
    place: str | None
    """The kind of surface it is on or at."""
    slot: str | None = None
    """What is true of it, such as used.  None if it is only there."""
    weight: float = field(default=0.0, compare=False)


@dataclass(frozen=True, kw_only=True)
class Clue:
    """Something out of the ordinary, that a situation should explain."""

    thing: str
    sort: str
    """Clues of one sort count once, however many things show it."""
    sentence: str
    weight: float
    sign: Sign | None = None


class Survey(abc.ABC):
    """What can be seen of a room, for whoever holds frames against it."""

    @abc.abstractmethod
    def filling(self, terminal: Terminal) -> Filling: ...

    @property
    @abc.abstractmethod
    def clues(self) -> tuple[Clue, ...]: ...


@dataclass(kw_only=True)
class Supposing(Survey):
    """A survey in which one terminal is as somebody supposes."""

    survey: Survey
    name: str
    is_filled: bool

    def filling(self, terminal: Terminal) -> Filling:
        return Filling(is_filled=self.is_filled) if terminal.name == self.name else self.survey.filling(terminal)

    @property
    def clues(self) -> tuple[Clue, ...]:
        return self.survey.clues


@dataclass(kw_only=True)
class Leftover(Survey):
    """What is left of a room once some situations have had their part of it."""

    survey: Survey
    taken: frozenset[str]
    """What fills them, by name.  Nothing is a part of two situations, but both can be in the same place."""

    def filling(self, terminal: Terminal) -> Filling:
        filling = self.survey.filling(terminal)
        if not filling.is_filled:
            return filling
        left = tuple(filler for filler in filling.by if filler.thing.label not in self.taken)
        return filling if left == filling.by else filling.only(left, terminal.in_words(False))

    @property
    def clues(self) -> tuple[Clue, ...]:
        return tuple(clue for clue in self.survey.clues if clue.thing not in self.taken)


@dataclass(frozen=True, kw_only=True)
class TerminalState:
    """One terminal of one frame, held against what is seen."""

    terminal: Terminal
    expected: bool
    confidence: float
    """How usual that is by now, going by the class and by what was seen since."""
    filling: Filling

    @property
    def holds(self) -> bool | None:
        return None if self.filling.is_filled is None else self.filling.is_filled == self.expected

    @property
    def weight(self) -> float:
        """
        How much it counts.  That something usual is there speaks for the situation.  That it is missing
        speaks against it only as far as it is more usual than not.
        """
        counts = self.confidence if self.holds else missed(self.confidence)
        return counts * self.filling.sure

    def __str__(self) -> str:
        return self.filling.if_apart or self.terminal.in_words(self.filling.is_filled)


@dataclass(frozen=True, kw_only=True)
class SituationFit(Fit):
    """How well a situation describes a room.  The distance is what does not fit, as a part of all that counts."""

    states: tuple[TerminalState, ...]
    unexplained: tuple[Clue, ...]
    """What is out of the ordinary, and has no place in the frame."""

    @property
    def support(self) -> float:
        return sum(state.weight for state in self.states if state.holds)

    @property
    def has(self) -> frozenset[str]:
        """The names of what belongs to it, apart from places."""
        fillers = (filler.thing for state in self.states if state.expected for filler in state.filling.by)
        return frozenset(thing.label for thing in fillers if not isinstance(thing, Surface))

    def without(self, clues: Callable[[Clue], bool]) -> SituationFit:
        """How well it fits if something else accounts for some of what it does not explain."""
        unexplained = tuple(clue for clue in self.unexplained if not clues(clue))
        return dataclasses.replace(self, unexplained=unexplained, distance=distance_of(self.states, unexplained))

    @property
    def is_hinted(self) -> bool:
        """Whether anything that belongs to it is there at all.  An empty kitchen is no finished breakfast."""
        return any(state.holds and state.expected for state in self.states)


def distance_of(states: tuple[TerminalState, ...], unexplained: tuple[Clue, ...]) -> float:
    per_sort: dict[str, float] = {}
    for clue in unexplained:
        per_sort[clue.sort] = max(clue.weight, per_sort.get(clue.sort, 0.0))
    support = sum(state.weight for state in states if state.holds)
    against = sum(state.weight for state in states if state.holds is False)
    return left_over(support, against + sum(per_sort.values()))


@dataclass(frozen=True, kw_only=True)
class SituationMatch:
    """The situation that was recognised."""

    fit: SituationFit
    runners_up: tuple[SituationFit, ...]
    """What it could be instead, best first."""
    excuse: str | None = None
    tried: tuple[str, ...] = ()
    """The frames that were held against the room, in order, until one was good enough."""
    link: Link | None = None
    is_given: bool = False
    """Whether somebody said so."""
    certain: float
    """How well it has to fit for that."""
    besides: tuple[SituationMatch, ...] = ()
    """What else is going on at the same time, which accounts for what this one does not explain."""

    @property
    def all(self) -> tuple[SituationMatch, ...]:
        """This one, and what goes on besides it."""
        return self, *self.besides

    @property
    def kind(self) -> str:
        return self.fit.kind

    def in_words(self) -> str:
        """Everything that goes on, with how well it fits."""
        return " and ".join(f"{match.kind} ({match.fit.goodness:.2f})" for match in self.all)

    @property
    def is_certain(self) -> bool:
        """Whether it may be learned from."""
        return self.is_given or self.fit.goodness >= self.certain


def _combinations(pools: dict[str, tuple[Filler, ...]]) -> Iterator[dict[str, Entity]]:
    """Every way to take one thing for each terminal."""
    for fillers in itertools.product(*pools.values()):
        yield {name: filler.thing for name, filler in zip(pools, fillers)}


@dataclass(kw_only=True)
class SituationMatcher(Matcher[Survey, SituationFit]):
    context: str

    @property
    def settings(self) -> Situations:
        return self.knowledge.settings.situations

    def recognise(self, survey: Survey, expected: list[str]) -> SituationMatch | None:
        """
        What is going on, or None if no frame fits.  Frames that were only derived from what was seen, which may
        have been seen wrong, are a last resort: they never take the place of one that fits.

        :param expected: situations to try first: the one before, and what usually follows it.
        """
        known = self.knowledge.situations
        described = [name for name in known if not self._is_derived(name)]
        found = self._recognise(survey, expected, described) or self._among_others(survey, expected, described)
        if found is None and len(described) < len(known):
            found = self._recognise(survey, expected, list(known))
        return self._with_others(found, survey, expected) if found else None

    def _among_others(self, survey: Survey, expected: list[str], known: list[str]) -> SituationMatch | None:
        """
        One that would fit if something else accounted for what it does not explain, provided that there is such a
        thing.  Several things going on at once leave more unexplained than any one of them can bear.
        """
        fits = [fit for name in known if (fit := self.fit(name, survey)).unexplained]
        alone = [fit for fit in fits if self.is_acceptable(fit.without(lambda clue: True))]
        explain = [fit for fit in alone if len(fit.unexplained) < len(survey.clues)]
        for fit in sorted(explain, key=lambda fit: (fit.kind not in expected, *self._rank(fit, survey))):
            match = self._as_match(fit, tuple(other for other in explain if other is not fit), (fit.kind,))
            match = self._with_others(match, survey, expected)
            if match.besides and self.is_acceptable(match.fit):
                return match
        return None

    def _with_others(self, match: SituationMatch, survey: Survey, expected: list[str]) -> SituationMatch:
        """Look at what is left over for something else that is going on, as long as anything is."""
        described = [name for name in self.knowledge.situations if not self._is_derived(name)]
        found: list[SituationMatch] = []
        while len(found) + 1 < self.settings.at_once:
            taken = match.fit.has.union(*(other.fit.has for other in found))
            left = Leftover(survey=survey, taken=taken)
            other = self._recognise(left, expected, described) if left.clues else None
            if other is None or not other.is_certain or len(other.fit.unexplained) == len(left.clues):
                break
            found.append(other)
        if not found:
            return match
        fits = [match.fit, *(other.fit for other in found)]
        belongs = frozenset().union(*(fit.has for fit in fits))
        shared = [fit.without(lambda clue: clue.thing in belongs) for fit in fits]
        besides = tuple(dataclasses.replace(other, fit=fit) for other, fit in zip(found, shared[1:]))
        return dataclasses.replace(match, fit=shared[0], besides=besides)

    def _is_derived(self, name: str) -> bool:
        return self.knowledge.situations[name].origin == "derived"

    def _recognise(self, survey: Survey, expected: list[str], known: list[str]) -> SituationMatch | None:
        found = self.search(known, survey, expected)
        if found.best is None:
            return None
        return self._as_match(found.best, found.runners_up, found.tried, found.link)

    def _as_match(
        self,
        fit: SituationFit,
        runners_up: tuple[SituationFit, ...],
        tried: tuple[str, ...],
        link: Link | None = None,
    ) -> SituationMatch:
        return SituationMatch(
            fit=fit,
            runners_up=runners_up,
            excuse=str(fit.differences[0]) if fit.differences else None,
            tried=tried,
            link=link,
            certain=self.settings.certain,
        )

    def in_order(self, kinds: list[str], held: Holding[Survey, SituationFit]) -> list[str]:
        return sorted((kind for kind in kinds if held[kind].is_hinted), key=lambda kind: -held[kind].support)

    def closeness(self, fit: SituationFit, seen: Survey) -> tuple[float, ...]:
        """A special case that has more to show for itself goes before the general one."""
        return len(fit.differences), -fit.goodness, -fit.support

    def nearest(self, survey: Survey) -> SituationFit | None:
        """The frame that comes closest, even if it does not fit.  Not one that was derived from others itself."""
        fits = (self.fit(name, survey) for name in self.knowledge.situations if not self._is_derived(name))
        return min((fit for fit in fits if fit.is_hinted), key=lambda fit: self._rank(fit, survey), default=None)

    def refine(self, best: SituationFit, ranked: tuple[SituationFit, ...]) -> SituationFit:
        """Go on to a special case, as long as something speaks for it that the general frame knows nothing of."""
        frame = self.knowledge.situation(best.kind)
        for fit in ranked:
            special = self.knowledge.situation(fit.kind)
            if special is frame or not issubclass(special, frame) or not self.is_acceptable(fit):
                continue
            own = [state for state in fit.states if state.terminal.name not in frame.terminals]
            speaks_for = sum(state.weight for state in own if state.holds and state.expected)
            if speaks_for > sum(state.weight for state in own if state.holds is False):
                return self.refine(fit, ranked)
        return best

    def take_for(self, kind: str, survey: Survey, before: SituationMatch | None) -> SituationMatch:
        """Somebody says what it is."""
        fit = self.fit(kind, survey)
        wrong = before.fit if before and before.kind != kind else None
        others = (wrong, *before.runners_up) if wrong else before.runners_up if before else ()
        match = SituationMatch(
            fit=fit,
            runners_up=tuple(f for f in others if f.kind != kind),
            tried=(kind,),
            link=link_between(wrong, kind) if wrong else None,
            is_given=True,
            certain=self.settings.certain,
        )
        return self._with_others(match, survey, [])

    def would_fit(self, description: SituationDescription, survey: Survey) -> bool:
        """Whether a frame that is not known yet is the one that was missing."""
        parent = self.knowledge.situation(description.parent) if description.parent else Situation
        return self.is_acceptable(self._fit(description.make_class(parent), survey))

    def fit(self, kind: str, seen: Survey) -> SituationFit:
        return self._fit(self.knowledge.situation(kind), seen)

    def _fit(self, frame: type[Situation], survey: Survey) -> SituationFit:
        slots = self.knowledge.slots(frame, self.context)
        alone = {name: survey.filling(terminal) for name, terminal in frame.terminals.items()}
        expected = {name for name in alone if slots[name].typical}
        fits = [self._fit_of(frame, survey, slots, fillings) for fillings in self._assignments(frame, alone, expected)]
        return min(fits, key=lambda fit: self._rank(fit, survey))

    def _assignments(
        self, frame: type[Situation], alone: dict[str, Filling], expected: set[str]
    ) -> Iterator[dict[str, Filling]]:
        """
        What fills the terminals, if only things that belong together count.  There may be several ways, as
        when there are used dishes on two tables, and people at one of them.
        """
        related = {name for relation in frame.relations for name in relation.terminals} & expected
        anchors = [(name, filler) for name in alone if name in related for filler in alone[name].by]
        if not anchors:
            yield alone
        seen: set[tuple[str, Entity]] = set()
        for name, filler in anchors:
            if (name, filler.thing) not in seen:
                fillings = self._going_with(name, filler, frame, alone)
                seen |= {(other, f.thing) for other in related for f in fillings[other].by}
                yield fillings

    def _going_with(
        self, name: str, anchor: Filler, frame: type[Situation], alone: dict[str, Filling]
    ) -> dict[str, Filling]:
        """Start with one thing and those that are related to everything else as it is, and keep what goes with them."""

        def ties(filler: Filler) -> list[Verdict]:
            return [
                relation.verdict({name: filler.thing, **others})
                for relation in frame.relations
                if name in relation.terminals
                for others in _combinations({other: alone[other].by for other in relation.terminals if other != name})
            ]

        alike = tuple(filler for filler in alone[name].by if ties(filler) == ties(anchor))
        kept, fillings = {name: alike}, alone | {name: alone[name].only(alike, "")}
        waiting = list(frame.relations)
        while waiting:
            ready = next((r for r in waiting if any(kept.get(n) for n in r.terminals)), waiting[0])
            waiting.remove(ready)
            if not any(name in kept for name in ready.terminals):  # nothing so far has to do with it
                kept[ready.terminals[0]] = self._best_placed(ready, alone)
            missing = [name for name in ready.terminals if name not in kept]
            if not all(alone[name].by for name in missing):
                continue
            pools = {name: kept.get(name) or alone[name].by for name in ready.terminals}
            together = [c for c in _combinations(pools) if ready.verdict(c) is not Verdict.VIOLATED]
            for name in missing:
                kept[name] = tuple(f for f in alone[name].by if any(c[name] is f.thing for c in together))
                fillings[name] = alone[name].only(kept[name], ready.if_apart)
        return fillings

    @staticmethod
    def _best_placed(relation: Relation, alone: dict[str, Filling]) -> tuple[Filler, ...]:
        """What to start with for a relation: things for its first terminal that go with others, or all if none do."""
        first = relation.terminals[0]
        fits = [
            combination[first]
            for combination in _combinations({name: alone[name].by for name in relation.terminals})
            if relation.verdict(combination) is not Verdict.VIOLATED
        ]
        return tuple(f for f in alone[first].by if any(f.thing is thing for thing in fits)) or alone[first].by

    def _fit_of(
        self, frame: type[Situation], survey: Survey, slots: dict[str, Slot], fillings: dict[str, Filling]
    ) -> SituationFit:
        states = tuple(
            TerminalState(
                terminal=terminal,
                expected=bool(slots[name].typical),
                confidence=slots[name].confidence,
                filling=fillings[name],
            )
            for name, terminal in frame.terminals.items()
        )
        explained = {filler.thing.label for state in states if state.expected for filler in state.filling.by}
        unexplained = tuple(clue for clue in survey.clues if clue.thing not in explained)
        differences = [
            Difference(slot=s.terminal.name, direction="yes" if s.filling.is_filled else "no", size=s.weight)
            for s in states
            if s.holds is False and s.weight >= self.settings.matters
        ]
        return SituationFit(
            kind=frame.__name__,
            distance=distance_of(states, unexplained),
            differences=largest_first(differences),
            states=states,
            unexplained=unexplained,
        )

    def is_acceptable(self, fit: SituationFit) -> bool:
        if not fit.is_hinted or fit.distance > self.settings.acceptable or len(fit.differences) > 1:
            return False
        return all(difference.size <= self.settings.excusable for difference in fit.differences)
