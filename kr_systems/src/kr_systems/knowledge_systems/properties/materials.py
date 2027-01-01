"""
What things are made of.  The numbers are estimates written down by hand, and not measured.
"""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Mapping
from dataclasses import dataclass

from krrood.utils import recursive_subclasses

from kr_systems.knowledge_systems.properties.property import Usual, usual
from kr_systems.knowledge_systems.properties.values import NOT_KNOWN, Colour, Density, Finish

FOLLOWS_FROM_MATERIAL = (
    "density", "transparent", "hard", "brittle", "deformable", "conductive", "absorbent", "flammable", "heatproof",
    "penetrable",
)  # fmt: skip
"""What a thing has because of what it is made of."""


@dataclass(kw_only=True, eq=False, repr=False)
class Material:
    """What something is made of, with what is usual of it."""

    word: typing.ClassVar[str] = ""
    """What a thing holds in ``material`` that is made of it."""

    colour: Colour = usual(None, sure=0.0)
    """Only where the material has one of its own."""
    finish: Finish = usual(None, sure=0.0)
    density: Density = usual(None, sure=0.0)
    transparent: bool = usual(None, sure=0.0)
    hard: bool = usual(None, sure=0.0)
    brittle: bool = usual(None, sure=0.0)
    """It breaks rather than bends, as when it falls onto a hard floor."""
    deformable: bool = usual(None, sure=0.0)
    """A wall or skin of it is dented by a firm grip."""
    conductive: bool = usual(None, sure=0.0)
    absorbent: bool = usual(None, sure=0.0)
    flammable: bool = usual(None, sure=0.0)
    """It catches fire at a flame."""
    heatproof: bool = usual(None, sure=0.0)
    """Neither boiling water nor an oven does it any harm."""
    penetrable: bool = usual(None, sure=0.0)
    """A kitchen knife goes through a piece of it without much force."""

    def __post_init__(self) -> None:
        for each in dataclasses.fields(self):
            said = self.usual(each.name)
            value = NOT_KNOWN if said.value is None else said.value
            if each.name == "density" and said.value is not None:
                value = Density(said.value, said.low, said.high)
            setattr(self, each.name, value)

    @property
    def name(self) -> str:
        return type(self).__name__

    @classmethod
    def usual(cls, name: str) -> Usual:
        return cls.__dataclass_fields__[name].metadata["usual"]

    def __repr__(self) -> str:
        return self.word


@dataclass(kw_only=True, eq=False, repr=False)
class CeramicMaterial(Material):
    """Fired clay, such as porcelain and stoneware."""

    word = "ceramic"
    finish: Finish = usual("shiny", sure=0.8)
    density: Density = usual(2.4, 2.0, 2.7, sure=0.9)
    transparent: bool = usual(False, sure=0.98)
    hard: bool = usual(True, sure=0.98)
    brittle: bool = usual(True, sure=0.95)
    deformable: bool = usual(False, sure=0.99)
    conductive: bool = usual(False, sure=0.7)
    absorbent: bool = usual(False, sure=0.85)
    flammable: bool = usual(False, sure=1.0)
    heatproof: bool = usual(True, sure=0.9)
    penetrable: bool = usual(False, sure=1.0)


@dataclass(kw_only=True, eq=False, repr=False)
class GlassMaterial(Material):
    """What drinking glasses and windows are made of."""

    word = "glass"
    colour: Colour = usual("clear", sure=0.85)
    finish: Finish = usual("shiny", sure=0.95)
    density: Density = usual(2.5, 2.4, 2.8, sure=0.95)
    transparent: bool = usual(True, sure=0.92)
    hard: bool = usual(True, sure=0.99)
    brittle: bool = usual(True, sure=0.97)
    deformable: bool = usual(False, sure=0.99)
    conductive: bool = usual(False, sure=0.7)
    absorbent: bool = usual(False, sure=1.0)
    flammable: bool = usual(False, sure=1.0)
    heatproof: bool = usual(False, sure=0.6)
    penetrable: bool = usual(False, sure=1.0)


@dataclass(kw_only=True, eq=False, repr=False)
class SteelMaterial(Material):
    """Mostly stainless steel."""

    word = "steel"
    colour: Colour = usual("silver", sure=0.85)
    finish: Finish = usual("shiny", sure=0.75)
    density: Density = usual(7.9, 7.7, 8.0, sure=0.95)
    transparent: bool = usual(False, sure=1.0)
    hard: bool = usual(True, sure=0.99)
    brittle: bool = usual(False, sure=0.99)
    deformable: bool = usual(False, sure=0.95)
    conductive: bool = usual(True, sure=0.98)
    absorbent: bool = usual(False, sure=1.0)
    flammable: bool = usual(False, sure=1.0)
    heatproof: bool = usual(True, sure=0.95)
    penetrable: bool = usual(False, sure=1.0)


@dataclass(kw_only=True, eq=False, repr=False)
class PlasticMaterial(Material):
    """Any of the plastics that household things are made of."""

    word = "plastic"
    density: Density = usual(1.0, 0.9, 1.4, sure=0.9)
    transparent: bool = usual(False, sure=0.6)
    hard: bool = usual(True, sure=0.6)
    brittle: bool = usual(False, sure=0.9)
    deformable: bool = usual(False, sure=0.55)
    conductive: bool = usual(False, sure=0.98)
    absorbent: bool = usual(False, sure=0.98)
    flammable: bool = usual(True, sure=0.7)
    heatproof: bool = usual(False, sure=0.8)
    penetrable: bool = usual(False, sure=0.7)


@dataclass(kw_only=True, eq=False, repr=False)
class CardboardMaterial(Material):
    """Coated for drinks, uncoated for most else."""

    word = "cardboard"
    finish: Finish = usual("matt", sure=0.7)
    density: Density = usual(0.7, 0.5, 0.9, sure=0.8)
    transparent: bool = usual(False, sure=1.0)
    hard: bool = usual(False, sure=0.95)
    brittle: bool = usual(False, sure=0.99)
    deformable: bool = usual(True, sure=0.95)
    conductive: bool = usual(False, sure=0.98)
    absorbent: bool = usual(True, sure=0.6)
    flammable: bool = usual(True, sure=1.0)
    heatproof: bool = usual(False, sure=0.8)
    penetrable: bool = usual(True, sure=0.9)


@dataclass(kw_only=True, eq=False, repr=False)
class WoodMaterial(Material):
    """Solid wood, plywood and the like."""

    word = "wood"
    colour: Colour = usual("brown", sure=0.7)
    finish: Finish = usual("matt", sure=0.7)
    density: Density = usual(0.7, 0.4, 0.9, sure=0.9)
    transparent: bool = usual(False, sure=1.0)
    hard: bool = usual(True, sure=0.9)
    brittle: bool = usual(False, sure=0.95)
    deformable: bool = usual(False, sure=0.95)
    conductive: bool = usual(False, sure=0.98)
    absorbent: bool = usual(True, sure=0.7)
    flammable: bool = usual(True, sure=1.0)
    heatproof: bool = usual(False, sure=0.7)
    penetrable: bool = usual(False, sure=0.97)


@dataclass(kw_only=True, eq=False, repr=False)
class StoneMaterial(Material):
    """Granite, tiles and the like, as they are used for floors and worktops."""

    word = "stone"
    density: Density = usual(2.6, 2.2, 3.0, sure=0.9)
    transparent: bool = usual(False, sure=1.0)
    hard: bool = usual(True, sure=1.0)
    brittle: bool = usual(True, sure=0.7)
    deformable: bool = usual(False, sure=1.0)
    conductive: bool = usual(False, sure=0.6)
    absorbent: bool = usual(False, sure=0.7)
    flammable: bool = usual(False, sure=1.0)
    heatproof: bool = usual(True, sure=0.9)
    penetrable: bool = usual(False, sure=1.0)


@dataclass(kw_only=True, eq=False, repr=False)
class FruitMaterial(Material):
    """The skin and flesh of a firm fruit."""

    word = "fruit"
    finish: Finish = usual("shiny", sure=0.6)
    density: Density = usual(0.9, 0.75, 1.0, sure=0.85)
    transparent: bool = usual(False, sure=1.0)
    hard: bool = usual(False, sure=0.9)
    brittle: bool = usual(False, sure=0.9)
    deformable: bool = usual(True, sure=0.9)
    conductive: bool = usual(False, sure=0.98)
    absorbent: bool = usual(False, sure=0.8)
    penetrable: bool = usual(True, sure=0.98)


@dataclass(kw_only=True, eq=False, repr=False)
class AluminiumMaterial(Material):
    """A light metal, as in foil, cans and pans."""

    word = "aluminium"
    colour: Colour = usual("silver", sure=0.85)
    density: Density = usual(2.7, 2.6, 2.8, sure=0.95)
    transparent: bool = usual(False, sure=1.0)
    hard: bool = usual(True, sure=0.7)
    brittle: bool = usual(False, sure=0.98)
    deformable: bool = usual(False, sure=0.7)
    conductive: bool = usual(True, sure=1.0)
    absorbent: bool = usual(False, sure=1.0)
    flammable: bool = usual(False, sure=0.95)
    heatproof: bool = usual(True, sure=0.9)
    penetrable: bool = usual(False, sure=0.8)


@dataclass(kw_only=True, eq=False, repr=False)
class PaperMaterial(Material):
    """Thin paper, as in paper cups and napkins."""

    word = "paper"
    density: Density = usual(0.8, 0.5, 1.0, sure=0.7)
    transparent: bool = usual(False, sure=0.9)
    hard: bool = usual(False, sure=0.95)
    brittle: bool = usual(False, sure=0.97)
    deformable: bool = usual(True, sure=0.95)
    conductive: bool = usual(False, sure=0.9)
    absorbent: bool = usual(True, sure=0.9)
    flammable: bool = usual(True, sure=1.0)
    heatproof: bool = usual(False, sure=0.8)
    penetrable: bool = usual(True, sure=1.0)


@dataclass(kw_only=True, eq=False, repr=False)
class WickerMaterial(Material):
    """Woven twigs or straw."""

    word = "wicker"
    colour: Colour = usual("brown", sure=0.7)
    finish: Finish = usual("matt", sure=0.9)
    density: Density = usual(0.4, 0.2, 0.6, sure=0.5)
    transparent: bool = usual(False, sure=0.9)
    hard: bool = usual(False, sure=0.6)
    brittle: bool = usual(False, sure=0.97)
    deformable: bool = usual(True, sure=0.6)
    conductive: bool = usual(False, sure=0.95)
    absorbent: bool = usual(True, sure=0.6)
    flammable: bool = usual(True, sure=0.95)
    heatproof: bool = usual(False, sure=0.8)
    penetrable: bool = usual(False, sure=0.7)


@dataclass(kw_only=True, eq=False, repr=False)
class FabricMaterial(Material):
    """Cloth, woven or knitted."""

    word = "fabric"
    finish: Finish = usual("matt", sure=0.9)
    density: Density = usual(0.3, 0.1, 0.6, sure=0.5)
    transparent: bool = usual(False, sure=0.9)
    hard: bool = usual(False, sure=1.0)
    brittle: bool = usual(False, sure=0.97)
    deformable: bool = usual(True, sure=0.97)
    conductive: bool = usual(False, sure=0.9)
    absorbent: bool = usual(True, sure=0.9)
    flammable: bool = usual(True, sure=0.8)
    heatproof: bool = usual(False, sure=0.6)
    penetrable: bool = usual(True, sure=0.8)


@dataclass(kw_only=True, eq=False, repr=False)
class FoamMaterial(Material):
    """Soft foam, as in sponges."""

    word = "foam"
    finish: Finish = usual("matt", sure=0.9)
    density: Density = usual(0.04, 0.015, 0.1, sure=0.6)
    transparent: bool = usual(False, sure=0.95)
    hard: bool = usual(False, sure=1.0)
    brittle: bool = usual(False, sure=0.97)
    deformable: bool = usual(True, sure=0.97)
    conductive: bool = usual(False, sure=0.95)
    absorbent: bool = usual(True, sure=0.9)
    flammable: bool = usual(True, sure=0.8)
    heatproof: bool = usual(False, sure=0.9)
    penetrable: bool = usual(True, sure=0.95)


@dataclass(kw_only=True, eq=False, repr=False)
class BreadMaterial(Material):
    """What bread and rolls are made of."""

    word = "bread"
    finish: Finish = usual("matt", sure=0.9)
    density: Density = usual(0.27, 0.2, 0.4, sure=0.8)
    transparent: bool = usual(False, sure=1.0)
    hard: bool = usual(False, sure=0.9)
    brittle: bool = usual(False, sure=0.9)
    deformable: bool = usual(True, sure=0.9)
    conductive: bool = usual(False, sure=0.95)
    absorbent: bool = usual(True, sure=0.85)
    flammable: bool = usual(True, sure=0.7)
    heatproof: bool = usual(False, sure=0.85)
    penetrable: bool = usual(True, sure=0.95)


@dataclass(kw_only=True, eq=False, repr=False)
class VegetableMaterial(Material):
    """A firm vegetable, raw, such as a carrot or a potato."""

    word = "vegetable"
    finish: Finish = usual("matt", sure=0.8)
    density: Density = usual(0.8, 0.4, 1.1, sure=0.6)
    transparent: bool = usual(False, sure=1.0)
    hard: bool = usual(True, sure=0.7)
    brittle: bool = usual(False, sure=0.8)
    deformable: bool = usual(False, sure=0.7)
    conductive: bool = usual(False, sure=0.95)
    absorbent: bool = usual(False, sure=0.7)
    penetrable: bool = usual(True, sure=0.95)


class SuggestedMaterial(Material):
    """
    A material that a language model has described.  It has no word as a class, so it only counts where it is handed over, and never becomes one
    of those that are laid down here.
    """

    def __init__(self, word: str, said: Mapping[str, Usual]):
        self.word, self._said = word, dict(said)
        self.__post_init__()

    @property
    def name(self) -> str:
        return "".join(part.capitalize() for part in self.word.replace("-", " ").split()) + "Material"

    def usual(self, name: str) -> Usual:
        return self._said.get(name, Usual())


def materials() -> dict[str, Material]:
    """All materials that are laid down here, by their words."""
    return {kind.word: kind() for kind in recursive_subclasses(Material) if kind.word}


class MaterialWord(str):
    """What something is made of, in one word.  It is equal to every other word for the same, such as ceramic to Porcelain."""

    def __new__(cls, word: str) -> MaterialWord:
        """The word that is used here for whatever word somebody has used."""
        plain = " ".join(str(word).lower().split())
        return super().__new__(cls, SAME_MATERIAL.get(plain, plain))

    def __eq__(self, other: object) -> bool:
        """Whether another word stands for the same material."""
        return str.__eq__(self, MaterialWord(other)) if isinstance(other, str) else NotImplemented

    def __ne__(self, other: object) -> bool:
        """Said as well, since a word compares its letters otherwise."""
        return not self == other

    __hash__ = str.__hash__


SAME_MATERIAL = {
    "porcelain": "ceramic", "stoneware": "ceramic", "stainless steel": "steel", "metal": "steel", "carton": "cardboard",
    "granite": "stone", "oak": "wood", "aluminum": "aluminium", "textile": "fabric", "cloth": "fabric", "cotton": "fabric", "rattan": "wicker",
}  # fmt: skip
"""Other words that a world may use, with what they come closest to here."""
