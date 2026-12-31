"""
Queries that let the frames look for what they lack.  A query only reads, and asks nobody.  Only inside of ``with frames.asking(...)``, a
slot without a default, or the name of something without a frame, sets off what is attached to the frame (``frames/attached.py``).  What is
found is kept in the knowledge base, and the query goes on with it.
"""

from __future__ import annotations

import typing

from kr_systems.knowledge_systems.frames.frame_classes.elsewhere import ELSEWHERE
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import FrameError
from kr_systems.knowledge_systems.frames.knowledge.procedures import Done, Procedures, meant_instead

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.asking.known import KnownFrame, KnownSlot
    from kr_systems.knowledge_systems.frames.asking.laying_out import Layout


class Asking:
    """While it is allowed to ask, and what came of it."""

    def __init__(self, layout: Layout, most: int):
        """
        :param most: how many slots and names may be looked for.  The rest stays unknown.
        """
        self._layout = layout
        self._procedures = Procedures(layout.knowledge)
        self._most = most
        self._tried: set[tuple[str, str]] = set()
        self.other_words: dict[str, str] = {}
        """Names that no frame has, but that say the same as a slot."""
        self.problems: list[str] = []
        """Why somebody gave no answer, such as that the model cannot be reached."""
        self.left_open: list[str] = []
        """What nobody was asked any more, because it would have been too much."""

    @property
    def done(self) -> list[Done]:
        """What was looked for so far, and what came of it."""
        return self._procedures.done

    def if_needed(self, frame: KnownFrame, slot: str) -> KnownSlot | None:
        """The slot with what was found for it, or None."""
        if frame.sort not in ("thing", "action") or not self._procedures.missing(frame.name, slot):
            return None
        if slot in ELSEWHERE:  # some class has a slot of that name, such as whether a floor is hard
            return None
        if not self._may_try(frame.name, slot):
            return None
        if self._procedures.if_needed(frame.name, slot) is None:
            return None
        self._layout.take_in_what_is_new()
        return next((each for each in frame.slots if each.name == slot and each.typical is not None), None)

    def if_no_frame_has(self, slot: str, frame: KnownFrame) -> None:
        """
        A name that no frame has is either a property that nobody thought of yet, or a slip in the spelling.  What comes close to a name
        that there is counts as a slip, and nobody is asked.
        """
        if frame.sort not in ("thing", "action") or not slot.isidentifier():
            return
        if meant_instead(slot, self._layout.catalogue.slots) or not self._may_try("any frame", slot):
            return
        found = self._procedures.if_no_frame_has(slot, frame.name)
        if found and found.same_as:
            self.other_words[slot] = found.same_as
        elif found:
            self._layout.take_in_what_is_new()

    def if_unknown(self, name: str) -> KnownFrame | None:
        """The frame that was made, or the one that the word stands for.  None if nobody can tell."""
        if not self._may_try(name, ""):
            return None
        try:
            made = self._procedures.if_unknown(name)
        except FrameError:
            return None
        if made is None:
            return None
        self._layout.take_in_what_is_new()
        return self._layout.catalogue.find(made.__name__)

    def _may_try(self, name: str, slot: str) -> bool:
        if (name, slot) in self._tried:
            return False
        if len(self._tried) >= self._most:
            self.left_open.append(f"{name}.{slot}" if slot else name)
            return False
        self._tried.add((name, slot))
        return True

    def __str__(self) -> str:
        lines = [*map(str, self.done), *self.problems]
        if self.left_open:
            lines.append(f"not looked for any more: {', '.join(dict.fromkeys(self.left_open))}")
        return "\n".join(lines) or "nothing was missing"
