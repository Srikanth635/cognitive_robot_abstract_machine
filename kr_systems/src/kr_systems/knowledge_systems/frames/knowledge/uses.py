"""What procedures find out besides values: what a thing is used for, why something does not fit, and what a new property is like."""

from __future__ import annotations

from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot

USES = "what it is used for in actions"
"""Is noted among what somebody was asked about a thing."""


@dataclass(frozen=True, kw_only=True)
class Use:
    """A thing usually plays a role in an action, although the frame of the action does not mention it."""

    thing: str
    action: str
    role: str
    confidence: float
    because: str = ""
    origin: str = "handwritten"

    def __str__(self) -> str:
        because = f", because {self.because}" if self.because else ""
        return f"{self.thing} as the {self.role} of {self.action} ({self.confidence:.2f}{because})"


@dataclass(frozen=True, kw_only=True)
class Misfit:
    """What it comes from that something does not fit the frame it was taken for."""

    kind: str
    """The frame that it does not fit."""
    slots: tuple[str, ...]
    """What does not fit."""
    instead: str | None = None
    """The frame that fits better, if it is something else."""
    lacks: str | None = None
    """The slot that the frame lacked, if that is it.  It has one now, without a default."""
    new_slot: Slot | None = None
    """What that slot is like: whether it holds a truth value, a number or a word."""
    because: str = ""
    source: str = ""
    """Where that is known from."""

    def __str__(self) -> str:
        what = f"it is rather a {self.instead}" if self.instead else f"the frame had no slot {self.lacks}"
        if not self.instead and not self.lacks:
            what = "it is only an unusual one"
        because = f", because {self.because}" if self.because else ""
        return f"{' and '.join(self.slots)} of this {self.kind} not as usual: {what}{because}"


@dataclass(frozen=True, kw_only=True)
class Attribute:
    """What a property is that no frame has had so far, or that it is only another word for one that they have."""

    kind: str
    """The most general frame that has it."""
    slot: Slot | None = None
    """Without a default."""
    same_as: str | None = None
    """The slot that says the same already."""

    def __str__(self) -> str:
        if self.slot is None:
            return f"that is another word for {self.same_as}"
        holds = "true or not" if self.slot.yes_or_no else "a word" if self.slot.is_text else "a number"
        return f"a new slot of {self.kind}, {holds}{f' in {self.slot.unit}' if self.slot.unit else ''}"
