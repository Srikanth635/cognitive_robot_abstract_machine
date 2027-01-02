"""
Where a statement is from, and what observations say to it.

Whatever a language model said is a hypothesis, and it stays one.  An observation can agree with it or not, and that changes its
:attr:`~Statement.standing`, but never makes a fact of it.  A system that has seen something for itself makes a statement of its own.
"""

from __future__ import annotations

import enum
from collections.abc import Sequence
from dataclasses import dataclass


class Standing(enum.StrEnum):
    """What the evidence says so far."""

    OPEN = "open"
    """Nobody has looked."""
    AGREED = "agreed"
    """All observations agree with it."""
    DISAGREED = "disagreed"
    """None does."""
    MIXED = "mixed"
    """Some do and some do not."""


class Trust(enum.IntEnum):
    """How far a statement can be relied on.  It follows from who said it and what was seen, so nobody can set it."""

    DOUBTED = 0
    """Something that counts was seen against it."""
    GUESSED = 1
    """A language model said so, however often, or it was taken over from what something only looks like."""
    AGREED = 2
    """Another one that did not know of it said the same."""
    WRITTEN = 3
    """A person laid it down."""
    SIMULATED = 4
    """It was seen, but as far as is known only in a simulation."""
    SEEN = 5
    """It was seen in the real world."""


@dataclass(frozen=True, kw_only=True)
class Evidence:
    """One observation that was held against a statement."""

    agrees: bool
    what: str
    """What was observed, in words."""
    source: str
    """Who or what observed it, such as a simulation, a robot or a person."""
    is_simulation: bool = True
    """Whether nothing real was looked at.  Whoever does not say so is taken to have seen a simulation."""
    rests_on: tuple[str, ...] = ()
    """The language models whose word went into the observation, such as for the weight in a simulation.  It says nothing about what they said."""


class Statement:
    """
    Something that a system says, whoever it has it from.  It has no fields of its own, so that any dataclass can build on it, frozen or
    not.  Whoever does declares ``said_by`` and, if something is ever held against it, ``evidence``.
    """

    said_by: str | None = None
    """The language model whose word it rests on, also if it only follows from what that said.  None if it rests on none."""
    evidence: Sequence[Evidence] = ()
    also_said_by: Sequence[str] = ()
    """Other language models that said the same without knowing of it."""
    is_carried_over: bool = False
    """Whether it was said of something more general or similar, and is only taken to hold here."""

    @property
    def is_hypothesis(self) -> bool:
        """
        Always so for what a model said and for what was carried over.  A system can count more as one, such as whatever it expects to happen,
        whoever that is from.
        """
        return self.said_by is not None or self.is_carried_over

    @property
    def counting_evidence(self) -> list[Evidence]:
        """
        What can say something about it: nothing that rests on the word of the same model, since that would only confirm itself, and no
        simulation once the real world was looked at.
        """
        independent = [each for each in self.evidence if self.said_by is None or self.said_by not in each.rests_on]
        return [each for each in independent if not each.is_simulation] or independent

    @property
    def trust(self) -> Trust:
        """How far it can be relied on."""
        if self.standing in (Standing.DISAGREED, Standing.MIXED):
            return Trust.DOUBTED
        if self.standing is Standing.AGREED and not self.is_carried_over:
            return Trust.SIMULATED if all(each.is_simulation for each in self.counting_evidence) else Trust.SEEN
        if self.is_carried_over:
            return Trust.GUESSED
        if self.said_by is None:
            return Trust.WRITTEN
        return Trust.AGREED if {*self.also_said_by} - {self.said_by} else Trust.GUESSED

    @property
    def standing(self) -> Standing:
        """It follows from the evidence, so nobody can set it."""
        verdicts = {each.agrees for each in self.counting_evidence}
        if len(verdicts) == 2:
            return Standing.MIXED
        return {frozenset(): Standing.OPEN, frozenset({True}): Standing.AGREED}.get(
            frozenset(verdicts), Standing.DISAGREED
        )
