"""
What is learned from a try that failed, and which number is taken instead.

A try says less than it seems to. Something else can have been the reason, and in a
simulation nothing is quite as it is in the world. So a failure is kept as a statement
of its own, with the sort of step that it happened in, who has seen it, and the evidence
for and against it, see :class:`~kr_systems.coordinator_oo.experience.FailedValue`.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING, Sequence

from kr_systems.coordinator_oo.structure import WentWrong
from kr_systems.coordinator_oo.words import Rather

if TYPE_CHECKING:
    from kr_systems.coordinator_oo.experience import FailedValue
    from kr_systems.coordinator_oo.parts import Decision, OpenNumber


@dataclass(frozen=True, kw_only=True)
class Cause:
    """
    What most likely made a try fail.
    """

    decision: Decision
    """
    What was decided and did not work.
    """

    went_wrong: WentWrong
    """
    What happened.
    """

    rather: Rather = Rather.ANOTHER
    """
    Where to look for another number, if it is one.
    """

    because: str
    """
    What was seen, in words.
    """


@dataclass(frozen=True, kw_only=True)
class AnotherNumber:
    """
    Finds a number after others have failed, if nobody can say which one fits.
    """

    number: OpenNumber
    """
    What is open.
    """

    failures: Sequence[FailedValue]
    """
    What was taken for it and is not to be taken again.
    """

    def is_allowed(self, *, value: float) -> bool:
        """
        :return: Whether a number is within the range and not ruled out by a failure.
        """
        is_possible = self.number.low <= value <= self.number.high
        return is_possible and not any(
            each.rules_out(number=value) for each in self.failures
        )

    def find(self) -> float | None:
        """
        What was taken before had a reason, so the new number goes no further from it
        than it has to. With every failure it goes twice as far.

        :return: The number; none if nothing is left.
        """
        last = self.failures[-1]
        share = last.nearest_share * 2 ** (len(self.failures) - 1)
        apart = share * (self.number.high - self.number.low)
        toward_usual = 1 if self.number.usual >= last.number else -1
        directions = {
            Rather.HIGHER: (1,),
            Rather.LOWER: (-1,),
            Rather.ANOTHER: (toward_usual, -toward_usual),
        }[last.rather]
        wanted = [last.number + sign * apart for sign in directions]
        wanted += [
            self.number.high if sign > 0 else self.number.low for sign in directions
        ]
        within = (
            round(min(max(each, self.number.low), self.number.high), 9)
            for each in wanted
        )
        return next((each for each in within if self.is_allowed(value=each)), None)
