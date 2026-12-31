"""
How far something that a language model said can be relied on.  How sure the model says it is does not count.  What
counts is which checks its word has passed, and whether the world or a person has borne it out.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.slots import Value


class Trust(enum.Enum):
    PROPOSED = "proposed"
    """Somebody said so, and it is odd or was not checked.  Good for ideas and questions, and for nothing else."""
    PLAUSIBLE = "plausible"
    """It is possible, and like what is known of its relatives.  Good for ordinary decisions."""
    CONFIRMED = "confirmed"
    """It was observed, or a person said so."""
    DISPUTED = "disputed"
    """Something speaks against it.  Nobody uses it until that is settled."""


@dataclass(frozen=True, kw_only=True)
class Claim:
    """One thing that a model said, with everything needed to find it again and to judge it."""

    slot: str
    value: Value
    unit: str | None = None
    because: str = ""
    """The reason that was given."""
    by: str
    """Which model it was."""
    question: str = ""
    """What it was asked."""
    at: str = ""
    """When, in UTC."""
    passed: tuple[str, ...] = ()
    """The checks that it passed, in their order."""
    objection: str = ""
    """What spoke against it, if anything did."""
    doubt: str = ""
    """What is a little odd about it.  It is used all the same, and is on the list of what a person should look at."""
    trust: Trust = Trust.PROPOSED
    """Before anything was observed."""

    def __str__(self) -> str:
        passed = f", passed: {', '.join(self.passed)}" if self.passed else ""
        because = f", because {self.because}" if self.because else ""
        objection = f". But {self.objection}" if self.objection else ""
        doubt = f". It is doubtful, since {self.doubt}" if self.doubt else ""
        return f"{self.trust.value}, said by {self.by}{because}{passed}{objection}{doubt}"


RISKY: dict[str, Value | None] = {
    "fragile": True,
    "hot": True,
    "sharp": True,
    "poisonous": True,
    "flammable": True,
    "edible": False,
    "heat_resistant": False,
    "weight": None,
}
"""
What can do harm if it is wrong, with the value that it is careful to assume.  None if there is no such value, because
too much is as bad as too little.
"""


def is_careful(slot: str, value: Value) -> bool:
    """Whether it is the value that is assumed to be on the safe side."""
    return isinstance(value, bool) and RISKY.get(slot) is value


def is_careless(slot: str, value: Value) -> bool:
    """Whether it is the value that does harm if it is wrong: that a glass does not break, or that soap can be eaten."""
    return isinstance(value, bool) and isinstance(RISKY.get(slot), bool) and RISKY[slot] is not value
