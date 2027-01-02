"""
What several systems need to know of the same thing: how large and heavy it is, what it is made of, and whether it is hollow or
has a handle.

Nobody has to agree with anybody.  Every system tells its claims, and each keeps its source.  :class:`BasicFacts` holds them side by side,
says which value to go by, and which of them do not go together.  It copies nothing: the claims stay with the systems that made them, so
there is only one place where each can be corrected.

What follows from basic facts, such as fragile or slippery, stays with the system that knows how to conclude it.
"""

from __future__ import annotations

import abc
import enum
import math
import typing
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from kr_systems.predicates import ValueOf, YesOrNo
from kr_systems.statements import Statement, Trust
from kr_systems.surprises import Surprise, Suspected, times_outside
from kr_systems.unknown import NOT_KNOWN, NotKnown


class BasicFact(enum.StrEnum):
    """What a claim is about.  Whatever means something else has another name, so an inner width never contradicts an outer one."""

    LENGTH = "length"
    """The longer horizontal size from outside, in metres, with a handle if there is one."""
    WIDTH = "width"
    """The shorter horizontal size from outside, in metres, without a handle."""
    HEIGHT = "height"
    """From outside, in metres."""
    BASE_WIDTH = "base width"
    """The shortest distance across what it stands on, in metres."""
    OPENING_WIDTH = "opening width"
    INNER_WIDTH = "inner width"
    INNER_HEIGHT = "inner height"
    EMPTY_MASS = "mass when empty"
    """In kilograms."""
    FULL_MASS = "mass when full"
    MASS = "mass as it is found"
    """Of something that is a vessel, anything from empty to full."""
    MATERIAL = "material"
    HOLLOW = "hollow"
    HAS_HANDLE = "has a handle"


class Rank(enum.IntEnum):
    """Where a claim is from.  The higher one counts, whatever the lower ones say."""

    GUESSED = 1
    """By a language model.  It never gets a higher rank by being repeated."""
    WRITTEN = 2
    """By a person, in the library of a system."""
    OBSERVED = 3
    """Seen on other things of the same type."""
    MEASURED = 4
    """On this very thing."""


class Side(enum.StrEnum):
    """Which end of a range is the careful one.  That depends on what is asked for: the heavier one to lift it, the lighter one to press."""

    LOW = "low"
    HIGH = "high"


@dataclass(frozen=True, kw_only=True)
class Extent:
    """A range that a number lies in.  A single number is a range without any width."""

    low: float
    high: float

    @classmethod
    def usual(cls, typical: float, low: float | None = None, high: float | None = None) -> typing.Self:
        """What is typical of a type.  If nobody said how much things of it differ, it is taken to be a quarter."""
        low, high = (typical * share if end is None else end for share, end in ((0.75, low), (1.25, high)))
        return cls(low=min(low, typical), high=max(high, typical))

    def shared_with(self, other: Extent) -> Extent | None:
        """What lies in both, or None if they have nothing in common."""
        low, high = max(self.low, other.low), min(self.high, other.high)
        return Extent(low=low, high=high) if low <= high or math.isclose(low, high) else None

    def together_with(self, other: Extent) -> Extent:
        return Extent(low=min(self.low, other.low), high=max(self.high, other.high))

    def includes(self, *, number: float) -> bool:
        """
        :param number: In the same unit as the ends.
        :return: Whether it lies in the range, whose ends belong to it.
        """
        return self.low <= number <= self.high or math.isclose(number, self.low) or math.isclose(number, self.high)

    def end(self, side: Side) -> float:
        return self.low if side is Side.LOW else self.high

    def __str__(self) -> str:
        return f"{self.low:.3g}" if self.low == self.high else f"{self.low:.3g} to {self.high:.3g}"


@dataclass(frozen=True)
class SharesOfTypical:
    """How far a range reaches, in parts of the typical number."""

    least: float
    """The low end."""
    most: float
    """The high end."""


class RuleOfThumb(SharesOfTypical, enum.Enum):
    """The ranges that were laid down for whole groups of things, where nobody estimated how much things of that type differ."""

    HORIZONTAL_SIZE = 0.75, 1.3
    HEIGHT = 0.7, 1.4
    MASS = 0.4, 2.0
    UNSURE_SIZE = 0.6, 1.6
    """Of things that come in very different sizes."""
    UNSURE_MASS = 0.4, 2.5
    """Of things that come in very different weights."""

    def results_in(self, *, extent: Extent, typical: float) -> bool:
        """
        :param extent: A range in the same unit as the typical number.
        :param typical: What the range was written down for.
        :return: Whether it is what the rule comes to, in two digits.
        """
        ends = ((extent.low, self.least), (extent.high, self.most))
        return all(math.isclose(end, float(f"{typical * share:.2g}")) for end, share in ends)


@dataclass(frozen=True, kw_only=True)
class OneOf:
    """The words that something can be, such as the materials that a cup is made of."""

    words: frozenset[typing.Any]

    def shared_with(self, other: OneOf) -> OneOf | None:
        shared = self.words & other.words
        return OneOf(words=shared) if shared else None

    def together_with(self, other: OneOf) -> OneOf:
        return OneOf(words=self.words | other.words)

    def __str__(self) -> str:
        return " or ".join(sorted(map(str, self.words)))


@dataclass(frozen=True, kw_only=True)
class Claim(Statement):
    """What one system says of one fact."""

    kind: str
    """The type of thing, in the words of the system."""
    fact: BasicFact
    value: Extent | OneOf
    rank: Rank
    told_by: str
    """The system."""
    thing: str | None = None
    """The name of the very thing that it is about.  None if it is about the type."""
    conditions: frozenset[str] = frozenset()
    """What it only holds under, such as wet."""
    typical: float | None = None
    """The most usual number of a range, if the system says one."""
    said_by: str | None = None
    taken_from: str | None = None
    """The system that it was copied from, which is then the one source of both.  None if the system that tells it knows it itself."""
    evidence: tuple = ()
    things_seen: int = 0
    """For something observed: on how many things."""

    @property
    def source(self) -> str:
        """Whose word it is: that of a model, or of the system that said it first."""
        return self.said_by or self.taken_from or self.told_by

    @property
    def is_rule_of_thumb(self) -> bool:
        """Whether the range is only a fixed part of the typical number, and not an estimate for that type."""
        if self.typical is None or not isinstance(self.value, Extent):
            return False
        return any(rule.results_in(extent=self.value, typical=self.typical) for rule in RuleOfThumb)

    def __str__(self) -> str:
        whose = self.said_by or self.rank.name.lower()
        return f"{self.told_by}: {self.value} ({whose})"


@dataclass(frozen=True, kw_only=True)
class SettledFact:
    """All claims on one fact, and what to go by."""

    kind: str
    fact: BasicFact
    claims: tuple[Claim, ...]
    value: Extent | OneOf
    """What the claims that count have in common, or everything that they say if they have nothing in common.  A range that is only a rule of
    thumb gives way to one that was estimated."""
    rank: Rank
    is_disputed: bool
    """Whether two claims that count equally have nothing in common."""

    @property
    def counting(self) -> list[Claim]:
        """The claims of the highest rank."""
        return [each for each in self.claims if each.rank is self.rank]

    @property
    def sources(self) -> frozenset[str]:
        """Who said what counts, each once, however many systems repeat it."""
        return frozenset(each.source for each in self.counting)

    @property
    def is_rule_of_thumb(self) -> bool:
        """Whether nobody estimated the range for that type, so that it is worth measuring."""
        return all(each.is_rule_of_thumb for each in self.counting)

    @property
    def said_by(self) -> str | None:
        """The model whose word it rests on, or None if it rests on more than that."""
        said_by = next((each.said_by for each in self.counting if each.said_by), "a model")
        return said_by if self.rank is Rank.GUESSED else None

    @property
    def trust(self) -> Trust:
        """How far it can be relied on, in the words that hold for every statement."""
        if self.is_disputed:
            return Trust.DOUBTED
        if self.rank is Rank.GUESSED:
            return Trust.AGREED if len({each.said_by for each in self.counting}) > 1 else Trust.GUESSED
        return Trust.WRITTEN if self.rank is Rank.WRITTEN else Trust.SIMULATED

    @property
    def is_strained(self) -> bool:
        """Whether what is typical in one of the claims that count is unusual according to another one, although their ranges meet."""
        typical = [each.typical for each in self.counting if each.typical is not None]
        ranges = [each.value for each in self.counting if isinstance(each.value, Extent)]
        return any(not each.includes(number=number) for number in typical for each in ranges)

    @property
    def overruled(self) -> list[Claim]:
        """Claims of a lower rank that have nothing in common with what counts."""
        return [each for each in self.claims if each.rank < self.rank and each.value.shared_with(self.value) is None]

    def careful(self, side: Side) -> typing.Any:
        """The number to go by if too much, or too little, would do harm."""
        return self.value.end(side)

    def __str__(self) -> str:
        return f"{self.fact} of {self.kind}: {self.value}" + (" (disputed)" if self.is_disputed else "")


@dataclass(frozen=True, kw_only=True)
class Misfit:
    """Two facts of a type that cannot both be so, such as an inside that is wider than the outside."""

    smaller: SettledFact
    larger: SettledFact

    def __str__(self) -> str:
        return f"{self.smaller} does not go with {self.larger}"


NOT_LARGER_THAN: tuple[tuple[BasicFact, BasicFact], ...] = (
    (BasicFact.WIDTH, BasicFact.LENGTH),
    (BasicFact.BASE_WIDTH, BasicFact.LENGTH),
    (BasicFact.INNER_WIDTH, BasicFact.LENGTH),
    (BasicFact.OPENING_WIDTH, BasicFact.LENGTH),
    (BasicFact.INNER_HEIGHT, BasicFact.HEIGHT),
    (BasicFact.EMPTY_MASS, BasicFact.FULL_MASS),
    (BasicFact.EMPTY_MASS, BasicFact.MASS),
    (BasicFact.MASS, BasicFact.FULL_MASS),
)
"""What can never be larger than the other one, whatever the thing is."""


class TellsBasicFacts(abc.ABC):
    """A system that knows some basic facts."""

    @abc.abstractmethod
    def basic_facts(self) -> Iterable[Claim]:
        """Everything that it can tell of now, without asking anybody."""


class TellsFamilies(abc.ABC):
    """A system that knows what things are a sort of."""

    @abc.abstractmethod
    def families_of(self, *, kind: str) -> tuple[str, ...]:
        """
        :param kind: The name of a kind, which the system may never have heard of.
        :return: The names of the more general kinds, the closest first, without asking anybody.
        """


class GoesByBasicFacts(TellsBasicFacts):
    """A system that also looks up what others know, before it asks anybody."""

    shared: BasicFacts | None = None
    """The common place.  None if it is on its own."""

    def go_by(self, shared: BasicFacts) -> None:
        """From now on it looks there first.  What it tells itself stays its own, so nothing comes back to it as news."""
        self.shared = shared

    def told_by_others(self, kind: str) -> dict[BasicFact, SettledFact]:
        return {} if self.shared is None else self.shared.told_to(self, kind)

    def families_told_by_others(self, *, kind: str) -> tuple[str, ...]:
        """
        :param kind: The name of a kind.
        :return: What the other systems say that it is a sort of, the closest first.
        """
        return () if self.shared is None else self.shared.families_told_to(system=self, kind=kind)


def same_type(kind: str) -> str:
    """The same for "MilkCarton", "milk carton" and "milk_carton"."""
    return "".join(letter for letter in kind.lower() if letter.isalnum())


@dataclass(kw_only=True)
class BasicFacts:
    """The common place for basic facts::

        facts = BasicFacts(systems=[frames, properties, physics])
        fact = variable(SettledFact, facts.settled)
        entity(fact).where(IsDisputed(fact=fact))
    """

    systems: list[TellsBasicFacts] = field(default_factory=list)
    enough_things: int = 3
    """How many different things have to be measured before they say what is usual.  Fewer only widen what others say, since one thing does not
    tell how much others of its type differ."""
    far_outside: float = 1.5
    """From how many times the most, or below the least, that is expected a measured size counts as a surprise."""

    @property
    def claims(self) -> list[Claim]:
        return [each for system in self.systems for each in system.basic_facts()]

    @property
    def settled(self) -> list[SettledFact]:
        """What to go by for every type."""
        return [*self._settle(self.claims)]

    @property
    def misfits(self) -> list[Misfit]:
        """Facts of the same type that cannot both be so."""
        found = {(same_type(each.kind), each.fact): each for each in self.settled}
        pairs = (
            (found.get((kind, small)), found.get((kind, large)))
            for kind in dict.fromkeys(kind for kind, _ in found)
            for small, large in NOT_LARGER_THAN
        )
        return [
            Misfit(smaller=small, larger=large) for small, large in pairs if small and large and small.value.low > large.value.high
        ]

    def of(
        self, kind: str, fact: BasicFact, *, thing: str | None = None, conditions: Iterable[str] = ()
    ) -> SettledFact | NotKnown:
        """
        What to go by for a type, or for one thing of it.

        :param thing: the name of the very thing.
        :param conditions: what holds now.  A claim that needs something else does not count.
        """
        now = frozenset(conditions)
        about = [
            each
            for each in self.claims
            if same_type(each.kind) == same_type(kind) and each.fact is fact and each.conditions <= now
        ]
        measured = [each for each in about if thing is not None and each.thing == thing]
        if measured:
            return self._settled(measured + [each for each in about if each.thing is None])
        return next(self._settle(about), NOT_KNOWN)

    def surprises(self, measured: Iterable[Claim]) -> list[Surprise]:
        """What was measured on single things and lies far outside of what is known of their type.  Without anything known there is none."""
        return [found for each in measured if (found := self._surprise_in(each)) is not None]

    def _surprise_in(self, measured: Claim) -> Surprise | None:
        if not isinstance(measured.value, Extent):
            return None
        others = [
            each
            for each in self.claims
            if same_type(each.kind) == same_type(measured.kind)
            and each.fact is measured.fact
            and each.conditions <= measured.conditions
            and (each.thing is None or each.thing != measured.thing)
        ]
        expected = next(self._settle(others), None)
        if expected is None or (times := times_outside(measured.value, expected.value)) < self.far_outside:
            return None
        seen = [each for each in others if each.rank >= Rank.OBSERVED]
        if any(times_outside(each.value, expected.value) == 1.0 for each in seen):
            suspected = Suspected.THE_THING
        else:
            suspected = Suspected.THE_KNOWLEDGE if expected.rank is Rank.GUESSED else Suspected.EITHER
        return Surprise(
            kind=measured.kind, thing=measured.thing, measured=measured, expected=expected, times_off=times, suspected=suspected
        )

    def told_to(self, system: TellsBasicFacts, kind: str) -> dict[BasicFact, SettledFact]:
        """What the other systems know of a type, whatever the conditions, and without what they do not agree on."""
        meant = same_type(kind)
        claims = [
            each
            for other in self.systems
            if other is not system
            for each in other.basic_facts()
            if not each.conditions and same_type(each.kind) == meant
        ]
        return {each.fact: each for each in self._settle(claims) if not each.is_disputed}

    def families_told_to(self, *, system: TellsBasicFacts, kind: str) -> tuple[str, ...]:
        """
        :param system: Who wants to know.
        :param kind: The name of a kind.
        :return: What the other systems say that it is a sort of, the closest first.
        """
        others = [each for each in self.systems if each is not system and isinstance(each, TellsFamilies)]
        return tuple(dict.fromkeys(family for each in others for family in each.families_of(kind=kind)))

    def connect(self) -> None:
        """Lets every system that can do so look here before it asks anybody."""
        for each in self.systems:
            if isinstance(each, GoesByBasicFacts):
                each.go_by(self)

    def _settle(self, claims: Iterable[Claim]) -> Iterator[SettledFact]:
        groups: dict[tuple, list[Claim]] = {}
        for each in claims:
            groups.setdefault((same_type(each.kind), each.fact, each.conditions), []).append(each)
        for group in groups.values():
            yield self._settled([*self._as_told_of_the_type(group)])

    def _as_told_of_the_type(self, claims: list[Claim]) -> Iterator[Claim]:
        """What was measured on single things, as something that was observed of their type."""
        yield from (each for each in claims if each.thing is None)
        single = [each for each in claims if each.thing is not None]
        if not single:
            return
        yield Claim(
            kind=single[0].kind, fact=single[0].fact, value=self._everything(claims=single), rank=Rank.OBSERVED, conditions=single[0].conditions,
            told_by=", ".join(sorted({each.told_by for each in single})), things_seen=len({each.thing for each in single}),
        )  # fmt: skip

    def _settled(self, claims: list[Claim]) -> SettledFact:
        few = [each for each in claims if each.rank is Rank.OBSERVED and not self._are_enough(each)]
        others = [each for each in claims if each not in few]
        rank = max(each.rank for each in others or few)
        counting = [each for each in others or few if each.rank is rank]
        shared = self._in_common(claims=counting)
        estimated = [each for each in counting if not each.is_rule_of_thumb]
        value = self._in_common(claims=estimated or counting) if shared is not None else self._everything(claims=counting)
        if rank < Rank.OBSERVED:
            for each in few:
                value = value.together_with(each.value)
        return SettledFact(
            kind=claims[0].kind, fact=claims[0].fact, claims=tuple(claims), value=value, rank=rank, is_disputed=shared is None
        )

    def _in_common(self, *, claims: list[Claim]) -> Extent | OneOf | None:
        """What all of them say, or None if there is nothing like that."""
        shared: Extent | OneOf | None = claims[0].value
        for each in claims[1:]:
            shared = shared.shared_with(each.value) if shared is not None else None
        return shared

    def _everything(self, *, claims: list[Claim]) -> Extent | OneOf:
        """What any of them says."""
        value = claims[0].value
        for each in claims[1:]:
            value = value.together_with(each.value)
        return value

    def _are_enough(self, observed: Claim) -> bool:
        return observed.things_seen >= self.enough_things


# To ask with ---------------------------------------------------------------------------------------------


@dataclass(kw_only=True, eq=False)
class IsDisputed(YesOrNo):
    """Whether claims that count equally have nothing in common, so that it is worth measuring."""

    about: typing.ClassVar[str] = "fact"
    fact: SettledFact

    @property
    def said(self) -> bool:
        return self.fact.is_disputed


@dataclass(kw_only=True, eq=False)
class IsStrained(YesOrNo):
    """Whether claims that count equally meet, and yet what is typical for one of them is unusual for another."""

    about: typing.ClassVar[str] = "fact"
    """The field that says what is asked about."""
    fact: SettledFact
    """What the claims settled on."""

    @property
    def said(self) -> bool:
        return self.fact.is_strained


@dataclass(kw_only=True, eq=False)
class RankOf(ValueOf):
    """Where what one goes by is from."""

    about: typing.ClassVar[str] = "fact"
    fact: SettledFact

    def __call__(self) -> Rank:
        return self.fact.rank
