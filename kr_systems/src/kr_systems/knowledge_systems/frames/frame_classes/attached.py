"""
Procedures that are attached to the frames themselves.  Minsky's frames do not only hold values: a frame can also say what is to be done
when a value is needed and missing, when something has no frame, when something new has come in, and when what is seen does not fit.

What is attached to a general frame holds for all its special cases, unless one of them has something of its own for the same trigger.
Here it only says when something is done, and where it may be looked for.  ``knowledge/procedures.py`` does it.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame


class Trigger(enum.Enum):
    IF_NEEDED = "if needed"
    """A query needs a slot that has no default, or that no frame has yet."""
    IF_UNKNOWN = "if unknown"
    """Somebody speaks of a thing or an action without a frame."""
    IF_ADDED = "if added"
    """There is a new frame, and nothing tells yet what it has to do with the others."""
    IF_IT_DOES_NOT_FIT = "if it does not fit"
    """What is seen speaks against the frame, is far from what is usual, or is something that it has no slot for."""


class Source(enum.Enum):
    """Where to look, the cheapest first."""

    KNOWN = "what is known already"
    """The more general frames, what was seen, and the other frames."""
    LIBRARY = "the library"
    MODEL = "a language model"


EVERYWHERE = (Source.KNOWN, Source.LIBRARY, Source.MODEL)


@dataclass(frozen=True, kw_only=True)
class Attachment:
    """What a frame does by itself at such a moment."""

    trigger: Trigger
    does: str
    """In words."""
    sources: tuple[Source, ...] = EVERYWHERE
    """In this order, until one of them has an answer."""

    def __str__(self) -> str:
        return f"{self.trigger.value}: {self.does} ({', then '.join(source.value for source in self.sources)})"


ATTACHED: dict[str, tuple[Attachment, ...]] = {
    "Entity": (
        Attachment(trigger=Trigger.IF_NEEDED, does="find what is usual for the slot"),
        Attachment(trigger=Trigger.IF_UNKNOWN, does="make a frame for such a thing"),
        Attachment(trigger=Trigger.IF_ADDED, does="find where it is kept and what it is used for"),
        Attachment(trigger=Trigger.IF_IT_DOES_NOT_FIT, does="try another frame, or add the slot that is missing"),
    ),
    "Action": (
        Attachment(trigger=Trigger.IF_NEEDED, does="find what is usual for the slot"),
        Attachment(trigger=Trigger.IF_UNKNOWN, does="make a frame for such an action"),
    ),
    "Person": (
        Attachment(
            trigger=Trigger.IF_NEEDED,
            does="look at what is known, since nobody has to guess what somebody is like",
            sources=(Source.KNOWN,),
        ),
        Attachment(trigger=Trigger.IF_ADDED, does="nothing", sources=()),
        Attachment(trigger=Trigger.IF_IT_DOES_NOT_FIT, does="nothing", sources=()),
    ),
}
"""By the name of the frame that they are attached to."""


def attached_to(kind: type[Frame]) -> dict[Trigger, Attachment]:
    """What is attached to a frame, by its trigger, its own before what it inherits."""
    found: dict[Trigger, Attachment] = {}
    for general in reversed(kind.lineage()):
        found |= {each.trigger: each for each in ATTACHED.get(general.__name__, ())}
    return found
