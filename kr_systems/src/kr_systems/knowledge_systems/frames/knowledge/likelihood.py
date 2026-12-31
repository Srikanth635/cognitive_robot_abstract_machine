"""
How sure one can be of the frame after an action or event.  How likely an event does something to a kind
of thing is a hand-written or generated estimate.  Everything else is taken for certain at first.  Both are
shifted by what was seen afterwards.
"""

from __future__ import annotations

import typing

from kr_systems.knowledge_systems.frames.frame_classes.events import Possibility
from kr_systems.knowledge_systems.frames.frame_classes.materials import Material, name_for

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase


def likelihood(
    knowledge: KnowledgeBase, possibility: Possibility, kind: str, material: str | None = None
) -> float | None:
    """
    None if it cannot happen to such a thing.

    :param material: what this very thing is made of, if that was seen.  It then tells more than the kind does.

    The nearest class that something is known of decides.
    """
    chances = {chance.kind: chance.confidence for chance in possibility.chances}
    made_of = material_frame(knowledge, material) if material else None
    lineage = [*(made_of.lineage() if made_of else ()), *knowledge.kind(kind).lineage()]
    return next((chances[owner.__name__] for owner in lineage if owner.__name__ in chances), None)


def material_frame(knowledge: KnowledgeBase, word: str) -> type[Material] | None:
    """The frame for what something is made of, or None if nothing is known of it."""
    name = name_for(word)
    return knowledge.kind(name) if knowledge.knows(name) else None
