"""
Finding the story behind what happened, and making a new one of what keeps happening.  A story is held
against what was seen one after another, by the same procedure as a situation against what is seen at one moment.
"""

from __future__ import annotations

import dataclasses
import itertools
import typing
from collections.abc import Iterator
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.naming import snake_case
from kr_systems.knowledge_systems.frames.frame_classes.stories import Casting, Stage, StoryDescription, StoryRole
from kr_systems.knowledge_systems.frames.knowledge.matching import (
    Difference,
    Fit,
    Holding,
    Matcher,
    largest_first,
    left_over,
    missed,
)
from kr_systems.knowledge_systems.frames.knowledge.settings import Stories

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase


@dataclass(frozen=True, kw_only=True)
class Participant:
    name: str
    kind: str


@dataclass(frozen=True, kw_only=True)
class Happening:
    """One frame that was filled in some room: a situation, an event, or something that was done."""

    frame: str
    context: str
    visit: str | None = None
    lasts: bool = False
    """Whether it is how things were for a while, like a situation, and unlike something that was done."""
    fillers: dict[str, tuple[Participant, ...]] = field(default_factory=dict)
    """What filled its terminals or roles, as far as anything is known to have."""

    @property
    def things(self) -> set[str]:
        """The names of everything in it, but not of the places."""
        return {p.name for terminal, filled in self.fillers.items() if "." not in terminal for p in filled}

    def followed_by(self, later: Happening, knowledge: KnowledgeBase) -> Happening | None:
        """
        The two as one, if the later one is only another look at the same: nothing has changed, or one is
        a closer description of the other.
        """
        if not self.lasts or not later.lasts or self.things and later.things and not self.things & later.things:
            return None
        if knowledge.is_case_of(later.frame, self.frame):
            closer = later
        elif knowledge.is_case_of(self.frame, later.frame):
            closer = self
        else:
            return None
        return dataclasses.replace(later, frame=closer.frame, fillers=self.fillers | later.fillers)


def add_to(chronicle: list[Happening], new: Happening, knowledge: KnowledgeBase) -> None:
    """One more thing happened, or the last one still goes on."""
    last = next((n for n in reversed(range(len(chronicle))) if chronicle[n].context == new.context), None)
    if last is not None and (both := chronicle[last].followed_by(new, knowledge)):
        chronicle[last] = both
    else:
        chronicle.append(new)


@dataclass(frozen=True, kw_only=True)
class StoryFit(Fit):
    """How far a story has come.  The distance is what was passed over unseen, as a part of all that has been so far."""

    stages: tuple[Stage, ...]
    likelihoods: dict[str, float]
    """How usual every stage is by now."""
    now: Stage
    seen: dict[str, Happening]
    """What the stages turned out to be, up to the present one, as far as anybody saw them."""
    fillers: dict[str, tuple[Participant, ...]]
    """Who plays the roles of the story."""
    exact: int
    """How many of them are what the story says, and not a special case of it."""

    @property
    def before(self) -> tuple[Stage, ...]:
        return self.stages[: self.stages.index(self.now)]

    @property
    def ahead(self) -> tuple[Stage, ...]:
        return self.stages[self.stages.index(self.now) + 1 :]


@dataclass(frozen=True, kw_only=True)
class StoryMatch:
    """The story that was recognised."""

    fit: StoryFit
    runners_up: tuple[StoryFit, ...]
    """What it could be instead, best first."""


@dataclass(kw_only=True)
class StoryMatcher(Matcher[list[Happening], StoryFit]):
    context: str

    @property
    def settings(self) -> Stories:
        return self.knowledge.settings.stories

    def recognise(self, happened: list[Happening]) -> StoryMatch | None:
        """The story that the last of these belongs to."""
        found = self.search(self.knowledge.stories, happened)
        return StoryMatch(fit=found.best, runners_up=found.runners_up) if found.best else None

    def in_order(self, kinds: list[str], held: Holding[list[Happening], StoryFit]) -> list[str]:
        return sorted(kinds, key=lambda kind: -len(held[kind].seen))

    def is_acceptable(self, fit: StoryFit) -> bool:
        """The present is a stage of it, and that is enough: nobody has to have seen the rest."""
        return True

    def closeness(self, fit: StoryFit, seen: list[Happening]) -> tuple[float, ...]:
        """
        The one that explains most of what happened is taken, and of several the one that says most exactly what was
        seen.  Otherwise the most general will do.
        """
        return -len(fit.seen), -fit.exact, len(self.knowledge.story(fit.kind).lineage()), fit.distance

    def fit(self, kind: str, seen: list[Happening]) -> StoryFit | None:
        """Hold one story against what happened, going back from the end."""
        fits = [
            self._fit_of(kind, number, seen) for number in range(len(self.knowledge.story(kind).described_by.stages))
        ]
        return max(filter(None, fits), key=lambda fit: len(fit.seen), default=None)

    def _fit_of(self, kind: str, number: int, happened: list[Happening]) -> StoryFit | None:
        """The same if the last thing that happened was the stage with this number."""
        frame = self.knowledge.story(kind)
        described = frame.described_by
        kinds = {role.name: role.kind for role in described.roles}
        *earlier, last = happened
        stage = described.stages[number]
        cast = self._cast(stage, last, kinds, {})
        if cast is None:
            return None
        seen, position = {stage.name: last}, number
        for happening in reversed(earlier):
            options = [n for n, s in enumerate(described.stages) if self._is(happening, s)]
            if not options:
                continue  # something else that happened meanwhile
            before = [n for n in options if n < position]
            more = self._cast(described.stages[before[-1]], happening, kinds, cast) if before else None
            if more is None:
                break  # that was another time
            position, cast = before[-1], more
            seen[described.stages[position].name] = happening
        slots = self.knowledge.slots(frame, self.context)
        likelihoods = {
            s.name: slots[s.name].confidence if slots[s.name].typical else 1 - slots[s.name].confidence
            for s in described.stages
        }
        passed_over = {
            s.name: self.settings.nobody_saw * missed(likelihoods[s.name])
            for s in described.stages[:number]
            if s.name not in seen
        }
        return StoryFit(
            kind=kind,
            distance=left_over(sum(likelihoods[name] for name in seen), sum(passed_over.values())),
            differences=largest_first(
                Difference(slot=name, direction="no", size=weight)
                for name, weight in passed_over.items()
                if weight >= self.settings.matters
            ),
            stages=described.stages,
            likelihoods=likelihoods,
            now=stage,
            seen=dict(reversed(seen.items())),
            fillers=cast,
            exact=sum(s.frame == seen[s.name].frame for s in described.stages if s.name in seen),
        )

    def _is(self, happening: Happening, stage: Stage) -> bool:
        return self.knowledge.is_case_of(happening.frame, stage.frame)

    def _cast(
        self,
        stage: Stage,
        happening: Happening,
        kinds: dict[str, str],
        known: dict[str, tuple[Participant, ...]],
    ) -> dict[str, tuple[Participant, ...]] | None:
        """Who plays the roles if this is that stage, or None if that does not go with what is known of them."""
        if not self._is(happening, stage):
            return None
        cast = dict(known)
        for casting in stage.shares:
            there = happening.fillers.get(casting.terminal, ())
            fitting = tuple(p for p in there if self.knowledge.is_kind_of(p.kind, kinds[casting.role]))
            if there and not fitting:
                return None
            if (
                casting.role in cast
                and fitting
                and not {p.name for p in cast[casting.role]} & {p.name for p in fitting}
            ):
                return None
            if fitting and casting.role not in cast:
                cast[casting.role] = fitting
        return cast


@dataclass(kw_only=True)
class StoryMaker:
    """Makes a story of what has happened several times in the same order, with the same things going through it."""

    knowledge: KnowledgeBase

    def look_for_one(self) -> tuple[Happening, ...]:
        """The longest run up to now that has been seen before, and that no story covers yet."""
        runs = self._runs(self.knowledge.chronicle)
        if not runs:
            return ()
        for length in range(min(self.knowledge.settings.stories.longest, len(runs[-1])), 1, -1):
            run = runs[-1][-length:]
            times = self._times(run, runs)
            if len(times) >= self.knowledge.settings.stories.times and self._roles(times) and not self._is_covered(run):
                return tuple(run)
        return ()

    def describe(self, run: tuple[Happening, ...]) -> StoryDescription:
        """What the frame says that can be told without asking anybody."""
        runs = self._times(list(run), self._runs(self.knowledge.chronicle))
        groups = self._roles(runs)
        stages, roles, shares = [], [], {number: [] for number in range(len(run))}
        for group in groups:
            kinds = {p.kind for r in runs for number, terminal in group for p in r[number].fillers[terminal]}
            taken = {role.name for role in roles}
            name = _new_name(next(iter(group))[1], taken)
            roles.append(StoryRole(name=name, kind=self._common(kinds)))
            for number, terminal in group:
                shares[number].append(Casting(role=name, terminal=terminal))
        for number, happening in enumerate(run):
            name = _new_name(snake_case(happening.frame), {stage.name for stage in stages})
            stages.append(Stage(name=name, frame=happening.frame, confidence=0.7, shares=tuple(shares[number])))
        title = "Then".join(happening.frame for happening in run)
        shared = " and ".join(role.kind for role in roles)
        return StoryDescription(
            name=title,
            summary=f"{', then '.join(happening.frame for happening in run)}, with the same {shared}.",
            roles=tuple(roles),
            stages=tuple(stages),
            origin="derived",
        )

    def _runs(self, chronicle: list[Happening]) -> list[list[Happening]]:
        """
        What happened in every room, cut where nothing goes on with the same things, or on another visit.  The
        latest comes last.
        """
        by_room: dict[str, list[list[Happening]]] = {}
        order: list[list[Happening]] = []
        for happening in chronicle:
            runs = by_room.setdefault(happening.context, [])
            last = runs[-1][-1] if runs else None
            if last and last.visit == happening.visit and last.things & happening.things:
                runs[-1].append(happening)
                order.append(order.pop(next(n for n, run in enumerate(order) if run is runs[-1])))
            else:
                runs.append([happening])
                order.append(runs[-1])
        return order

    @staticmethod
    def _times(run: list[Happening], runs: list[list[Happening]]) -> list[list[Happening]]:
        """Every time that the same frames came in the same order."""
        frames, found = [happening.frame for happening in run], []
        for other in runs:
            end = len(other)
            while end >= len(run):  # from the end, where the run itself is
                part = other[end - len(run) : end]
                is_same = [happening.frame for happening in part] == frames
                if is_same:
                    found.append(part)
                end -= len(run) if is_same else 1
        return found

    def _roles(self, runs: list[list[Happening]]) -> list[dict[tuple[int, str], None]]:
        """Groups of terminals, by the number of the stage, that were filled by the same things every time."""

        def names(run: list[Happening], number: int, terminal: str) -> set[str]:
            return {participant.name for participant in run[number].fillers.get(terminal, ())}

        groups: list[dict[tuple[int, str], None]] = []
        for one, two in itertools.pairwise(range(len(runs[0]))):
            for first, second in itertools.product(runs[0][one].fillers, runs[0][two].fillers):
                if "." in first or "." in second:
                    continue
                if not all(names(run, one, first) & names(run, two, second) for run in runs):
                    continue
                group = next((g for g in groups if (one, first) in g or (two, second) in g), None)
                if group is None:
                    groups.append(group := {})
                group |= {(one, first): None, (two, second): None}
        return groups

    def _is_covered(self, run: list[Happening]) -> bool:
        matcher = StoryMatcher(knowledge=self.knowledge, context=run[-1].context)
        match = matcher.recognise(run)
        return match is not None and len(match.fit.seen) == len(run)

    def covers(self, description: StoryDescription, run: tuple[Happening, ...]) -> bool:
        """Whether a story that somebody wrote is about this at all."""
        frames = iter(stage.frame for stage in description.stages)
        return all(any(self.knowledge.is_case_of(h.frame, frame) for frame in frames) for h in run)

    def _common(self, kinds: set[str]) -> str:
        """The most special class that all of them belong to."""
        first, *_ = sorted(kinds)
        lineage = [kind.__name__ for kind in self.knowledge.kind(first).lineage()]
        return next(name for name in lineage if all(self.knowledge.is_kind_of(kind, name) for kind in kinds))


def in_words(run: typing.Iterable[Happening]) -> Iterator[str]:
    for happening in run:
        filled = "; ".join(
            f"{terminal}: {', '.join(f'{p.name} ({p.kind})' for p in filled)}"
            for terminal, filled in happening.fillers.items()
        )
        yield f"{happening.frame} with {filled}" if filled else happening.frame


def _new_name(name: str, taken: set[str]) -> str:
    names = itertools.chain([name], (f"{name}_{number}" for number in itertools.count(2)))
    return next(n for n in names if n not in taken)
