"""
What frames leave to whoever knows the physics of things: what a material is like, and what a thing would do because of that.  A frame says
that a mug is usually ceramic.  That it breaks when it falls follows from there, and is reasoned about elsewhere, so that no frame says it.
"""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.frame_classes.background import Trait

OF_MATERIALS = frozenset(
    {
        "density", "mass_density", "hard", "hardness", "brittle", "transparent", "soaks_up_water", "conducts_heat", "burns", "elasticity",
        "youngs_modulus", "deformable", "conductive", "penetrable",
    }
)  # fmt: skip
"""What a material is like."""

OF_THINGS = frozenset(
    {
        "fragile", "breakable", "flammable", "heat_resistant", "heatproof", "waterproof", "absorbent", "soft", "sticky", "slippery", "stains",
        "melts_when_warm", "bruises_easily", "boils_over", "lets_liquid_through", "can_roll", "rolls",
        "meltable", "foaming", "permeable", "staining", "rollable", "tippable", "heatable",
        "cuttable", "cutting", "backing", "wipeable", "wiping", "wounding", "soakable",
        "sharp",
    }
)  # fmt: skip
"""What a thing would do, or what would happen to it, because of what it consists of or how it is shaped."""

ELSEWHERE = OF_MATERIALS | OF_THINGS
"""Names of properties that frames do not say.  A slot of a class may still have such a name, such as whether a floor is hard."""


def why_not_here(name: str) -> str:
    """For whoever asks a frame for it all the same."""
    return (
        f"Frames do not say {name!r}, since it follows from what a thing consists of or how it is shaped. They say what it is usually "
        f"made of: its material. The property system says the rest."
    )


def without_what_is_elsewhere(traits: typing.Iterable[Trait]) -> tuple[Trait, ...]:
    """Of what a model said besides, what belongs in a frame."""
    return tuple(trait for trait in traits if trait.name not in ELSEWHERE)
