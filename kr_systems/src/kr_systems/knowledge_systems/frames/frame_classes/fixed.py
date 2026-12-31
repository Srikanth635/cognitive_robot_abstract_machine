"""
What is always true of a thing.  Minsky's frames have top levels that are fixed and say what holds of every such thing, and terminals
below them whose defaults give way to whatever is seen.  Most of what is fixed is in the classes: a bottle is a vessel.  This is the
rest, the few slots of which the same can be said.

What is in the list has to follow from what the thing is, so that there is no ordinary exception.  Most glasses are made of glass, but some
are of plastic, so that is a default.  A spoon that is not of wood is no wooden spoon.  Nobody but a person adds to the list: a language
model can only propose defaults.
"""

from __future__ import annotations

import typing

from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.materials import MATERIALS, Material
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value

FIXED: dict[str, dict[str, Value]] = {
    "PaperCup": {"material": "paper"},
    "PaperTowel": {"material": "paper"},
    "Newspaper": {"material": "paper"},
    "WoodenSpoon": {"material": "wood"},
    "AluminiumFoil": {"material": "aluminium"},
    "Cloth": {"material": "fabric"},
    "Towel": {"material": "fabric"},
    "Apple": {"has_handle": False},
    "Microwave": {"electric": True},
    "Dishwasher": {"electric": True},
    "WashingMachine": {"electric": True},
}
"""For each frame, the slots that hold the same for every such thing.  Everything below it inherits them."""

COUNTS_AS = {("material", "paper"): ("cardboard",)}
"""What does not contradict a fact although it is another word: a paper cup is often of thin cardboard."""


def fixed_facts(kind: type[Frame]) -> dict[str, Value]:
    """What is always so for such things.  What is said of the more general one holds for all its special cases."""
    found: dict[str, Value] = {}
    for general in kind.lineage():
        found |= FIXED.get(general.__name__, {})
    return found


def contradicted(kind: type[Frame], seen: typing.Mapping[str, Value]) -> dict[str, Value]:
    """What cannot be so for such a thing, of what was seen: the slots with what they always hold."""
    return {
        slot: value for slot, value in fixed_facts(kind).items() if slot in seen and is_against(slot, value, seen[slot])
    }


def is_against(slot: str, always: Value, seen: Value) -> bool:
    """
    Whether both cannot be true of one thing.  A material that nobody has a frame for is no contradiction, since it may only be another
    word: cotton is a fabric.
    """
    if seen == always or seen in COUNTS_AS.get((slot, always), ()):
        return False
    return slot != "material" or seen in _MATERIALS


_MATERIALS = {material.word() for material in MATERIALS if material is not Material}
