"""
What can happen to a thing while something is done with it.

It is the same for every action: a cup is held while it is carried, while something is poured from it, and while a door is opened with the other
hand.  Whoever is careful goes by this, and never by the name of an action.  Which of it happens in a certain action is said by whoever knows
that action.
"""

from __future__ import annotations

import enum


class Happening(enum.StrEnum):
    """One thing that happens to something that takes part in an action."""

    TAKEN = "taken"
    LIFTED = "lifted"
    HELD = "held"
    SET_DOWN = "set down"
    LET_GO = "let go"
    EMPTIED = "emptied"
    FILLED = "filled"
    PRESSED = "pressed"
    RUBBED = "rubbed"

    @property
    def words(self) -> str:
        """The same as a sentence about the thing."""
        return WORDS[self]


WORDS: dict[Happening, str] = {
    Happening.TAKEN: "the hand closes on it during the action, and did not hold it before",
    Happening.LIFTED: "it is raised off what it stands or lies on, so that the hand carries all of its weight",
    Happening.HELD: "it is in the hand and moves around with it, for all of the action or for a part of it",
    Happening.SET_DOWN: "it comes to stand or lie on something, or to sit in something, after it was held",
    Happening.LET_GO: "the hand that holds it opens, and does not hold it any more afterwards",
    Happening.EMPTIED: "some of what is in it is let out on purpose",
    Happening.FILLED: "something that was not in it before gets into it and stays there",
    Happening.PRESSED: "something other than the hand that holds it presses against it with force, or goes into or through it",
    Happening.RUBBED: "something is moved over its surface while touching it",
}

IN_THE_HAND = frozenset({Happening.LIFTED, Happening.HELD})
"""What only happens to something that the hand carries."""


def contradictions(happenings: frozenset[Happening]) -> list[str]:
    """Why these cannot all be so of one thing, in sentences that go on after its name."""
    found = []
    if Happening.LIFTED in happenings and Happening.HELD not in happenings:
        found.append("is lifted, so it is held as well")
    if Happening.SET_DOWN in happenings and Happening.HELD not in happenings:
        found.append("is set down, so it was held before")
    if Happening.LET_GO in happenings and not happenings & {Happening.HELD, Happening.TAKEN}:
        found.append("is let go, so it was held or taken before")
    return found
