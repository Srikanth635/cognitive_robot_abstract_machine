"""
What was measured on a thing, and is not at all what is known of its type.

It takes no model and no run to notice: a box that is half a metre high and is called a cup is either no cup, or somebody was wrong about
cups.  Which of the two it is can only be told from other things of the type::

    facts = BasicFacts(systems=[...])
    surprise = variable(Surprise, facts.surprises(measured))
    entity(surprise).where(surprise.suspected == Suspected.THE_KNOWLEDGE)
"""

from __future__ import annotations

import enum
import typing
from dataclasses import dataclass

from kr_systems.statements import Statement

if typing.TYPE_CHECKING:
    from kr_systems.basic_facts import Claim, SettledFact


class Suspected(enum.StrEnum):
    """What most likely is wrong."""

    THE_THING = "the thing"
    """Others of its type are as expected, so it is an unusual one, or of another type."""
    THE_KNOWLEDGE = "the knowledge"
    """Only a language model has said it, and nothing that was measured agrees."""
    EITHER = "either of them"


@dataclass(frozen=True, kw_only=True)
class Surprise(Statement):
    """One fact of one thing that lies far outside of what is known of its type."""

    kind: str
    thing: str | None
    measured: Claim
    expected: SettledFact
    times_off: float
    """How many times as large as the most that is expected, or as small as the least."""
    suspected: Suspected

    def __str__(self) -> str:
        return (
            f"{self.expected.fact} of {self.thing or self.kind} was measured as {self.measured.value}, and {self.expected.value} is "
            f"expected of {self.kind}: {self.suspected} may be wrong"
        )


def times_outside(measured: typing.Any, expected: typing.Any) -> float:
    """How many times a range lies above the upper end of another one, or below its lower end.  1 if they have something in common."""
    if measured.shared_with(expected) is not None:
        return 1.0
    larger, smaller = (measured.low, expected.high) if measured.low > expected.high else (expected.low, measured.high)
    return larger / smaller if smaller > 0 else float("inf")
