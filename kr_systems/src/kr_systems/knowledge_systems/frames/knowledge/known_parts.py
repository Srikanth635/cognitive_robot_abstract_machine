"""Which parts things have, on file or as far as they were learned, so that a new thing has parts of the same sorts by the same names."""

from __future__ import annotations

import collections
import typing

from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity
from kr_systems.knowledge_systems.frames.knowledge.placing import is_a_family

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase


def known_parts(knowledge: KnowledgeBase) -> list[tuple[str, str, str]]:
    """The thing, what its part is called and the kind of the part, for everything that has any."""
    found = [
        (kind.__name__, name, part.__name__)
        for kind in knowledge.kinds
        if issubclass(kind, Entity)
        for name, part in knowledge.parts(kind).items()
    ]
    written = ((name, knowledge.describer.on_file(name)) for name in sorted(knowledge.describer.kind_names))
    return found + [(name, part.name, part.kind) for name, described in written if described for part in described.parts]


def names_of_parts(knowledge: KnowledgeBase, part: str) -> dict[str, str | None]:
    """
    Every kind of part with what it is mostly called, or None if nothing is known to have one.  Kinds that others are a sort of are left
    out, since they say too little.

    :param part: the kind that all of them are of.
    """
    called = collections.defaultdict(collections.Counter)
    for _, name, kind in known_parts(knowledge):
        called[kind][name] += 1
    names = dict.fromkeys(sorted({kind.__name__ for kind in knowledge.kinds} | set(knowledge.describer.kind_names)))
    return {
        kind: min(called[kind], key=lambda name: (-called[kind][name], name), default=None)
        for kind in names
        if kind != part and knowledge.is_a_on_file(kind, part) and not is_a_family(knowledge, kind)
    }


def may_have(knowledge: KnowledgeBase, kind: str, part: str) -> bool:
    """Whether such a thing, or some sort of it, is known to have a part of that kind."""

    def goes_with(one: str, other: str) -> bool:
        return knowledge.is_a_on_file(one, other) or knowledge.is_a_on_file(other, one)

    return any(goes_with(whole, kind) and goes_with(its, part) for whole, _, its in known_parts(knowledge))
