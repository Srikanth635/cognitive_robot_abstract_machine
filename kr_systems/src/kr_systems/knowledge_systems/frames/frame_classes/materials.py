"""
What things are made of.  A material is a frame like any other, so what is known of plastic holds for everything made
of it, and one plastic cup that did not break says something about the next plastic bowl.  How heavy, hard or brittle a
material is belongs to its physics, and is not in here (``elsewhere.py``).  The numbers are hand-written estimates.
"""

from __future__ import annotations

from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity
from kr_systems.knowledge_systems.frames.frame_classes.slots import word
from kr_systems.knowledge_systems.frames.frame_classes.values import Care, MaterialWord

SUFFIX = "Material"


@dataclass(kw_only=True, eq=False)
class Material(Entity):
    """What something is made of."""

    washing_care: Care | None = word()
    """How careful one has to be when washing something made of it."""

    @classmethod
    def word(cls) -> str:
        """What the slot of a thing holds that is made of it."""
        return word_for(cls.__name__)


def word_for(name: str) -> str:
    return name.removesuffix(SUFFIX).lower()


def name_for(word: str) -> str:
    """The class for a word such as 'stainless steel'."""
    return MaterialWord(word).frame_name


@dataclass(kw_only=True, eq=False)
class CeramicMaterial(Material):
    """Fired clay, such as porcelain and stoneware."""

    washing_care: Care | None = word("some", 0.7)


@dataclass(kw_only=True, eq=False)
class GlassMaterial(Material):
    """Window and drinking glass."""

    washing_care: Care | None = word("much", 0.85)


@dataclass(kw_only=True, eq=False)
class PlasticMaterial(Material):
    """The usual plastics of household goods."""

    washing_care: Care | None = word("little", 0.6)


@dataclass(kw_only=True, eq=False)
class SteelMaterial(Material):
    """Stainless steel, as in cutlery and pots."""

    washing_care: Care | None = word("little", 0.9)


@dataclass(kw_only=True, eq=False)
class AluminiumMaterial(Material):
    """A light metal, as in foil, cans and pans."""

    washing_care: Care | None = word("some", 0.6)


@dataclass(kw_only=True, eq=False)
class WoodMaterial(Material):
    """Solid wood and plywood."""

    washing_care: Care | None = word("some", 0.7)


@dataclass(kw_only=True, eq=False)
class CardboardMaterial(Material):
    """Stiff paper board, as in boxes and drink cartons."""


@dataclass(kw_only=True, eq=False)
class PaperMaterial(Material):
    """Thin paper, as in paper cups and napkins."""


@dataclass(kw_only=True, eq=False)
class WickerMaterial(Material):
    """Woven twigs or straw."""

    washing_care: Care | None = word("much", 0.6)


@dataclass(kw_only=True, eq=False)
class FabricMaterial(Material):
    """Cloth, woven or knitted."""

    washing_care: Care | None = word("some", 0.5)


@dataclass(kw_only=True, eq=False)
class FoamMaterial(Material):
    """Soft foam, as in sponges."""

    washing_care: Care | None = word("little", 0.6)


MATERIALS: tuple[type[Material], ...] = (
    Material, CeramicMaterial, GlassMaterial, PlasticMaterial, SteelMaterial, AluminiumMaterial, WoodMaterial,
    CardboardMaterial, PaperMaterial, WickerMaterial, FabricMaterial, FoamMaterial,
)  # fmt: skip
