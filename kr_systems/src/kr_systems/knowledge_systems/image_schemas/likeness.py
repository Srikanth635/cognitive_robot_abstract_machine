"""Whether two events are the same in their image schemas, whatever takes part in them: Hedblom et al. 2021 call it analogy.  How it is worked out is ours."""

from __future__ import annotations

import typing
from collections.abc import Iterator

from kr_systems.knowledge_systems.image_schemas.events import Event
from kr_systems.knowledge_systems.image_schemas.words import Kind

Change = tuple[str, str, str, str | None]
"""``lost`` or ``gained``, the schema, and the names of the two."""


def changes(event: Event) -> list[Change]:
    """What is different at the end.  What only follows from something else, and who does it, are left out."""
    found = [
        (when, type(each).__name__, *each.named)
        for when, some in (("lost", event.lost), ("gained", event.gained))
        for each in some
        if each.follows_from is None and not any(event.kinds.get(name) in (Kind.HAND, Kind.LIVING) for name in each.named)
    ]
    # Models say of some things in a container that it also supports them, and of others not.
    return [each for each in found if each[1] != "Support" or (each[0], "Containment", *each[2:]) not in found]


def counterparts(one: Event, other: Event) -> dict[str, str] | None:
    """Who in the other event takes the place of whom in the first, or None if the two do not end in the same change."""
    mine, theirs = changes(one), changes(other)
    if not mine or len(mine) != len(theirs):
        return None
    return next(_matched(mine, theirs, {}), None)


def _matched(mine: list[Change], theirs: list[Change], so_far: dict[str, str]) -> Iterator[dict[str, str]]:
    if not mine:
        yield so_far
        return
    first, *rest = mine
    for candidate in theirs:
        if candidate[:2] != first[:2]:
            continue
        paired: dict[str, str] = dict(so_far)
        fits = True
        for name, other in zip(first[2:], candidate[2:], strict=True):
            if name is None or other is None:
                fits = fits and name is other
            elif paired.setdefault(name, other) != other or [*paired.values()].count(other) > 1:
                fits = False
        if fits:
            yield from _matched(rest, [each for each in theirs if each is not candidate], paired)


def named(event: Event, thing: typing.Any) -> str | None:
    """What a thing is called in an event."""
    return next((name for name, each in event.participants.items() if each is thing or each == thing), None)
