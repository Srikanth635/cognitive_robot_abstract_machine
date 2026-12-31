"""
Names of single products, and the general frame that each of them leads to.  A frame is a stereotype, so the
library has one for cans and none for a can of tuna.  Cameras and world models know such things by name all the same,
and what was saved some time ago may hold frames for them.
"""

from __future__ import annotations

import typing

from kr_systems.knowledge_systems.frames.knowledge.renaming import renamed
from kr_systems.knowledge_systems.frames.knowledge.words import household_words

GENERAL: dict[str, str] = household_words()["products"]

DESCRIBED = (
    "learned_kinds",
    "learned_slots",
    "learned_purposes",
    "learned_applicable_states",
    "claims",
    "authors",
    "trials",
    "told",
)
"""What a store holds about the frames themselves.  That of a product says too much about others of its general sort."""


def general_name(name: str) -> str:
    """The frame for what a name stands for, which is that name except for a single product."""
    return GENERAL.get(name, name)


def generalised(saved: dict[str, typing.Any]) -> dict[str, typing.Any]:
    """What was saved, without frames for single products.  What was seen of them was seen of the general sort."""
    if not (gone := {name: general for name, general in GENERAL.items() if name in saved.get("learned_kinds", {})}):
        return saved
    kept = {
        part: {name: said for name, said in content.items() if name not in gone} if part in DESCRIBED else content
        for part, content in saved.items()
    }
    return {part: content if part == "history" else renamed(content, gone) for part, content in kept.items()}
