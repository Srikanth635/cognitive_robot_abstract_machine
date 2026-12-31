"""
What a thing looks like from one side, as a frame.  The frames for the sides of a thing are a system: each has a
terminal of its own for the outline, and they share all others with the frame of the thing.  So what was seen from one
side is known from the next, and only what cannot be told from there is open.
"""

from __future__ import annotations

import re
import typing
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value, slot

ABOVE, SIDE = "above", "side"
OUTLINE = "outline"
"""What is seen of the form of a thing from one side."""


@dataclass(kw_only=True, eq=False)
class SideView(Frame):
    """What a thing looks like from one side."""

    side: typing.ClassVar[str] = ""
    kind_seen: typing.ClassVar[str | None] = None
    """The kind of thing.  None for what holds of everything that is seen from there."""
    hides: typing.ClassVar[tuple[str, ...]] = ()
    """What cannot be told from there, whatever the thing is."""
    may_hide: typing.ClassVar[tuple[str, ...]] = ()
    """What is there although it is not seen, now and then."""

    outline: str | None = slot()

    @classmethod
    def shows(cls, name: str) -> bool:
        """Whether it has this terminal."""
        return name not in cls.hides

    @classmethod
    def tells(cls, name: str, value: Value) -> bool:
        """Whether something that is reported of a terminal says anything."""
        return cls.shows(name) and not (value is False and name in cls.may_hide)

    @classmethod
    def of(cls, kind: str, parent: type[SideView], outline: Slot) -> type[SideView]:
        """The frame for a kind of thing."""
        usually = slot(outline.typical, outline.confidence, alternatives=outline.alternatives)
        namespace = {
            "__doc__": f"What a {kind} looks like {cls.words()}.",
            "__annotations__": {OUTLINE: str | None} if outline.typical else {},
            "kind_seen": kind,
        }
        if outline.typical:
            namespace[OUTLINE] = usually
        return dataclass(kw_only=True, eq=False)(type(view_name(kind, cls.side), (parent,), namespace))

    @classmethod
    def words(cls) -> str:
        return "from above" if cls.side == ABOVE else f"from the {cls.side}"


@dataclass(kw_only=True, eq=False)
class FromAbove(SideView):
    """What a thing looks like from above, where nobody can see how high it is."""

    side = ABOVE
    hides = ("height",)


@dataclass(kw_only=True, eq=False)
class FromTheSide(SideView):
    """What a thing looks like from the side, where its handle may be behind it, and nobody sees into it."""

    side = SIDE
    hides = ("open_at",)
    may_hide = ("has_handle",)


SIDE_VIEWS: dict[str, type[SideView]] = {view.side: view for view in (FromAbove, FromTheSide)}
"""One more side needs a class here, and an outline for every form in :mod:`~kr_systems.knowledge_systems.frames.frame_classes.looks`."""
SIDES = tuple(SIDE_VIEWS)


def tells(name: str, value: Value, seen_from: str | None) -> bool:
    """Whether what is reported of a slot can be told from there."""
    return seen_from is None or SIDE_VIEWS[seen_from].tells(name, value)


def view_name(kind: str, side: str) -> str:
    """Such as CupFromAbove."""
    return f"{kind}{SIDE_VIEWS[side].__name__}"


def seen_in(name: str) -> tuple[str, str] | None:
    """The kind and the side that the name of such a frame is about."""
    pattern = "|".join(view.__name__ for view in SIDE_VIEWS.values())
    found = re.fullmatch(f"(.+?)({pattern})", name)
    return (found[1], next(s for s, view in SIDE_VIEWS.items() if view.__name__ == found[2])) if found else None
