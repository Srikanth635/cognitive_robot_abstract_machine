"""
Advice that a frame holds about itself: what to try if it does not fit after all, and what to find out before the thing
is used.  Both are Minsky's: a frame that fails suggests the next one, and a terminal without a value is a question.
"""

from __future__ import annotations

from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.records import documented


@dataclass(frozen=True, kw_only=True)
class Advice:
    """If it looks like this but for one thing, it may be that."""

    kind: str = documented("The class of things that it seemed to be.")
    slot: str = documented("The slot that is not as it should be, e.g. has_handle.")
    direction: str = documented("yes or no for a truth value, more or less for a number, or else the word it has.")
    instead: str = documented("The known class of things to try next.")
    because: str = documented("Why, in a few words.", default="")
    origin: str = "handwritten"

    def __str__(self) -> str:
        found = {"yes": f"with {self.slot}", "no": f"without {self.slot}"}.get(
            self.direction, f"with {self.direction} {self.slot}"
        )
        return f"like a {self.kind} but {found.replace('has_', '').replace('_', ' ')}: try {self.instead}"


@dataclass(frozen=True, kw_only=True)
class Enquiry:
    """What somebody careful finds out before a thing is used."""

    kind: str = documented("The class of things it is asked of.")
    slot: str = documented("The slot that holds the answer.")
    question: str = documented("In plain words, about one thing, e.g. Is there anything in it?")
    before: tuple[str, ...] = documented("The known actions before which it matters.")
    because: str = documented("What goes wrong otherwise, in a few words.", default="")
    origin: str = "handwritten"


ADVICE: tuple[Advice, ...] = (
    Advice(kind="Cup", slot="has_handle", direction="no", instead="Glass", because="glasses have no handle"),
    Advice(kind="Glass", slot="has_handle", direction="yes", instead="Cup", because="cups have a handle"),
    Advice(kind="Cup", slot="height", direction="more", instead="Jug", because="jugs are cups for pouring, and taller"),
    Advice(kind="Bowl", slot="height", direction="less", instead="Plate", because="a flat bowl is a plate"),
    Advice(kind="Plate", slot="height", direction="more", instead="Bowl", because="a deep plate is a bowl"),
)
ENQUIRIES: tuple[Enquiry, ...] = (
    Enquiry(
        kind="Vessel",
        slot="empty",
        question="Is it empty?",
        before=("PickingUp", "Placing"),
        because="what is in it would be spilt",
    ),
)
