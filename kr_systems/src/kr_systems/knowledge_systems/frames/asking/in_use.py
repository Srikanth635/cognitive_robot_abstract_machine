"""
What the predicates go by, so that nobody has to look up a frame inside of a query: ``LocationOf(thing=mug)`` takes a mug of the
semantic digital twin as it is, like CRAM's own predicates.
"""

from __future__ import annotations

import typing

from kr_systems import InUse

from kr_systems.knowledge_systems.frames.asking.known import KnownFrame, NotKnown

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.asking.frames import Frames


_in_use: InUse[Frames] = InUse()


def use_frames(frames: Frames | None) -> Frames | None:
    """
    From now on the predicates, such as ``BelongsIn(thing=mug, place=table)``, go by these frames.  It is only needed for frames of what was
    learned, since without it they go by ``Frames()``, an ordinary household.

    :param frames: None to go by ``Frames()`` again.
    """
    return _in_use.use(frames)


def use_otherwise(make: typing.Callable[[], Frames]) -> None:
    """What to make if nobody says what to use.  The folder ``digital_twin`` puts its own here, which also know the annotations of a world."""
    _in_use.use_otherwise(make)


def frames_in_use() -> Frames:
    """What the predicates go by.  The first time it takes some seconds to lay out a household."""
    return _in_use()


def known_of(anything: typing.Any) -> typing.Any:
    """
    What a predicate goes by for whatever it was given.  A stored frame, one of an answer or a step can be asked as it is, and goes by the
    frames that it is from.  Everything else is looked up: a name, a class, or an annotation of the semantic digital twin.
    """
    if isinstance(anything, (KnownFrame, NotKnown)) or hasattr(type(anything), "known") or hasattr(type(anything), "is_a"):
        return anything
    return frames_in_use().frame(anything)
