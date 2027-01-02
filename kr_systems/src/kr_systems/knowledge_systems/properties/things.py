"""
The kinds of things, and what is usual of each.  A thing is an ordinary object with ordinary attributes, so it is queried like any object of
CRAM::

    Mug(name="Mug").material                        # "ceramic", as mugs usually are
    Mug(name="mug_3", material="steel").brittle     # False, since the world says that this one is made of steel

Whatever is given counts as what the world says.  It replaces what is usual, and what follows from it is worked out again.  The numbers are
estimates written down by hand, and not measured.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import typing
from dataclasses import dataclass
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.utils import recursive_subclasses

from kr_systems.knowledge_systems.properties.property import (
    DOES_NOT_APPLY,
    NOT_KNOWN,
    NOT_SAID,
    Layer,
    Property,
    Usual,
    does_not_apply,
    nobody_knows,
    usual,
)
from kr_systems.knowledge_systems.properties.values import Colour, Density, Finish, Form, Length, Mass, Matter, NoSuchName, OpenAt, Ratio, Volume

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.properties.dispositions import Affordance, Disposition

VISUAL, GEOMETRICAL, PHYSICAL, DISPOSITION = Layer.VISUAL, Layer.GEOMETRICAL, Layer.PHYSICAL, Layer.DISPOSITION


@dataclass(kw_only=True, eq=False, repr=False)
class Thing:
    """Anything that can be seen or touched."""

    name: str
    """For what is usual, the name of its class.  For something in a world, what the world calls it."""
    full_name: str | None = None
    """For something in a world, what tells it from others there that have the same name."""
    annotation: typing.Any = None
    """For something in a world, the object that stands for it there."""
    contents: Thing | None = None
    """For something that the world calls after what is in it, that: the milk for a carton that is annotated as milk."""
    further_materials: typing.Any = dataclasses.field(default_factory=dict)
    """Materials by their words that are known besides those of ``materials.py``, such as learned ones."""

    # What it looks like
    colour: Colour = nobody_knows(VISUAL)
    finish: Finish = nobody_knows(VISUAL)
    transparent: bool = nobody_knows(VISUAL)

    # What shape it has.  All sizes are of a thing that stands or lies as it usually does.
    form: Form = nobody_knows(GEOMETRICAL)
    length: Length = nobody_knows(GEOMETRICAL)
    """The longer one of its two horizontal sizes, with a handle if it has one.  The frame generator means the same by it."""
    width: Length = nobody_knows(GEOMETRICAL)
    """The shorter one, so how wide it is across, without a handle.  The frame generator means the same by it."""
    height: Length = nobody_knows(GEOMETRICAL)
    slenderness: Ratio = nobody_knows(GEOMETRICAL)
    """How many times as high as wide it is."""
    has_handle: bool = nobody_knows(GEOMETRICAL)
    grip_width: Length = nobody_knows(GEOMETRICAL)
    """How far apart the two sides are where it is best held, such as a handle or a rim."""
    hollow: bool = nobody_knows(GEOMETRICAL)
    opening: OpenAt = nobody_knows(GEOMETRICAL)
    """The side on which one can get at its inside."""
    opening_width: Length = nobody_knows(GEOMETRICAL)
    flat_top: bool = nobody_knows(GEOMETRICAL)
    """Whether there is an even area on it that other things can stand on."""
    flat_bottom: bool = nobody_knows(GEOMETRICAL)
    ground_level: bool = nobody_knows(GEOMETRICAL)
    """Whether it is even, wide and at the level on which people and robots get about."""

    # What it consists of
    matter: Matter = nobody_knows(PHYSICAL)
    material: str = nobody_knows(PHYSICAL)
    weight: Mass = nobody_knows(PHYSICAL)
    """What one lifts, so with whatever is in it.  For a vessel it follows from what that weighs empty, and from how full it is."""
    empty_weight: Mass = nobody_knows(PHYSICAL)
    """What a vessel weighs with nothing in it.  Only that is usual of one, since nobody can say how full it is."""
    capacity: Volume = nobody_knows(PHYSICAL)
    movable: bool = nobody_knows(PHYSICAL)
    """Whether it is carried about, and does not stay where it is."""
    density: Density = nobody_knows(PHYSICAL)
    edible: bool = nobody_knows(PHYSICAL)
    """It is there to be eaten or drunk."""
    sharp: bool = nobody_knows(PHYSICAL)
    """It has a blade, an edge or a point that cuts or pricks.  Not everything that is sharp is made to cut with, such as a fork."""
    penetrable: bool = nobody_knows(PHYSICAL)
    """A kitchen knife goes through it without much force."""
    hard: bool = nobody_knows(PHYSICAL)
    brittle: bool = nobody_knows(PHYSICAL)
    """It breaks rather than bends, as when it falls onto a hard floor."""
    deformable: bool = nobody_knows(PHYSICAL)
    """It gives way when pressed, so that a firm grip dents it."""
    conductive: bool = nobody_knows(PHYSICAL)
    """It conducts heat well.  Electricity is not meant."""
    absorbent: bool = nobody_knows(PHYSICAL)
    """It soaks up water."""
    flammable: bool = nobody_knows(PHYSICAL)
    """It catches fire at a flame."""
    heatproof: bool = nobody_knows(PHYSICAL)
    """Neither boiling water nor an oven does it any harm."""
    sticky: bool = nobody_knows(PHYSICAL)
    slippery: bool = nobody_knows(PHYSICAL)
    staining: bool = nobody_knows(PHYSICAL)
    """What it touches keeps a stain."""
    meltable: bool = nobody_knows(PHYSICAL)
    """It melts when it gets warm, as butter does."""
    foaming: bool = nobody_knows(PHYSICAL)
    """It foams over the rim when it boils."""
    permeable: bool = nobody_knows(PHYSICAL)
    """Liquid runs through it."""
    fill_level: Ratio = nobody_knows(PHYSICAL)
    """From 0 to 1.  Nothing is usual here, only a world can say it."""
    full: bool = nobody_knows(PHYSICAL)
    """There is hardly any room left in it.  Only known if a world says how full it is."""

    # What it can be used for, and what can happen to it.  See ``dispositions.py``.
    graspable: bool = nobody_knows(DISPOSITION)
    placeable: bool = nobody_knows(DISPOSITION)
    supporting: bool = nobody_knows(DISPOSITION)
    fillable: bool = nobody_knows(DISPOSITION)
    emptiable: bool = nobody_knows(DISPOSITION)
    pourable: bool = nobody_knows(DISPOSITION)
    cuttable: bool = nobody_knows(DISPOSITION)
    cutting: bool = nobody_knows(DISPOSITION)
    """Other things can be cut with it."""
    backing: bool = nobody_knows(DISPOSITION)
    """It can lie under what is cut."""
    wipeable: bool = nobody_knows(DISPOSITION)
    wiping: bool = nobody_knows(DISPOSITION)
    """Other things can be wiped with it."""
    drivable: bool = nobody_knows(DISPOSITION)
    blocking: bool = nobody_knows(DISPOSITION)
    fragile: bool = nobody_knows(DISPOSITION)
    spillable: bool = nobody_knows(DISPOSITION)
    crushable: bool = nobody_knows(DISPOSITION)
    rollable: bool = nobody_knows(DISPOSITION)
    """It rolls away by itself."""
    tippable: bool = nobody_knows(DISPOSITION)
    """It is so slender that it easily falls over."""
    heatable: bool = nobody_knows(DISPOSITION)
    """It gets as hot as what is in it or under it."""
    wounding: bool = nobody_knows(DISPOSITION)
    """Whoever gets to where it is sharp is hurt."""
    soakable: bool = nobody_knows(DISPOSITION)
    """Water gets into it and does it harm."""

    def __post_init__(self) -> None:
        from kr_systems.knowledge_systems.properties.deriving import work_out  # it needs the classes of this module

        self.properties: dict[str, Property] = {}
        """Everything that is known of it, by name, with where it comes from and how sure it is."""
        self.dispositions: list[Disposition] = []
        """Everything that it is disposed to, as objects that tell why."""
        said = {name: value for name in property_names() if (value := getattr(self, name)) is not NOT_SAID}
        work_out(self, said)
        for name, each in self.properties.items():
            setattr(self, name, each.value)

    @classproperty
    def sort_said_by(cls) -> str | None:
        """The language model that said of which sort such things are.  None if a person did."""
        return None

    @classmethod
    def usual(cls, name: str) -> Usual:
        """What is usual for a property of such things.  Its layer is always that of the first class that has it."""
        said: Usual = cls.__dataclass_fields__[name].metadata["usual"]
        return dataclasses.replace(said, layer=Thing.__dataclass_fields__[name].metadata["usual"].layer)

    @property
    def kind(self) -> str:
        """What sort of thing it is, by the name of its class."""
        return type(self).__name__

    def is_a(self, kind: str | type) -> bool:
        """
        Whether it is such a thing or a special case of it, or is called after such a thing in it.  For the class of something in a world, it is what
        ``isinstance`` says of the object there, and for what is only usual, the kind of the same name counts.
        """
        if isinstance(kind, type) and not issubclass(kind, Thing):
            return self.is_a(kind.__name__) if self.annotation is None else isinstance(self.annotation, kind)
        if self.contents is not None and self.contents.is_a(kind):
            return True
        if isinstance(kind, type):
            return isinstance(self, kind)
        if any(plain(each.__name__) == meant_by(kind) for each in type(self).__mro__):
            return True
        if not any(plain(each.__name__) == meant_by(kind) for each in recursive_subclasses(Thing)):
            kind_called(kind)  # tells that there is none
        return False

    def details(self, name: str) -> Property:
        """
        One property with all that is known about it, such as its confidence.

        :raises NoSuchName: if there is none of that name.
        """
        if name not in self.properties:
            raise NoSuchName(f"There is no property {name!r}.{did_you_mean(name, self.properties)}")
        return self.properties[name]

    def why(self, name: str) -> str:
        """The reason for what it has there, for people."""
        return self.details(name).because

    def layer(self, layer: Layer | str) -> list[Property]:
        """All that is known of it in one layer."""
        return [each for each in self.properties.values() if each.layer == Layer(layer) and each.is_known]

    @property
    def affordances(self) -> list[Affordance]:
        """What it affords.  See :class:`~kr_systems.knowledge_systems.properties.dispositions.Affordance`."""
        return [each.affordance for each in self.dispositions if each.affordance]

    @property
    def hazards(self) -> list[Disposition]:
        """The dispositions that nobody wants to be brought out, such as being fragile."""
        return [each for each in self.dispositions if each.is_hazard]

    def affords(self, action: typing.Any, role: str | None = None) -> bool:
        """Whether it can play a part in such an action, or this one part."""
        from kr_systems.knowledge_systems.properties.actions import action_called

        wanted = action_called(action)
        only = None if role is None else wanted.role(role).name
        roles = [wanted.role_of(each.disposition) for each in self.affordances]
        return any(each is not None and only in (None, each) for each in roles)

    def __getattr__(self, name: str) -> typing.Any:
        """Only called for what does not exist.  A slip is told, since a query would pass over it without a word."""
        if name.startswith("_") or "properties" not in self.__dict__:
            raise AttributeError(name)
        raise NoSuchName(f"There is no property {name!r}.{did_you_mean(name, self.properties)}")

    def __repr__(self) -> str:
        return self.name


@functools.cache
def property_names() -> tuple[str, ...]:
    return tuple(each.name for each in dataclasses.fields(Thing) if "usual" in each.metadata)


def with_article(name: str) -> str:
    return f"{'an' if name[0] in 'AEIOU' else 'a'} {name}"


CALLED_BEFORE = {"depth": " The shorter side is called width, and the longer one length."}
"""What to say to somebody who uses a name that there was before."""


def did_you_mean(name: str, options: typing.Iterable[str]) -> str:
    import difflib

    if name in CALLED_BEFORE:
        return CALLED_BEFORE[name]
    close = difflib.get_close_matches(name.lower(), list(options), n=3)
    return f" Did you mean {' or '.join(close)}?" if close else ""


# Things that hold something ------------------------------------------------------------------------


@dataclass(kw_only=True, eq=False, repr=False)
class Item(Thing):
    """Something that people carry about."""

    matter: Matter = usual("solid", sure=1.0)
    movable: bool = usual(True, sure=0.98)
    ground_level: bool = usual(False, sure=1.0)
    has_handle: bool = usual(False, sure=0.9)
    hollow: bool = usual(False, sure=0.9)
    empty_weight: Mass = does_not_apply()


@dataclass(kw_only=True, eq=False, repr=False)
class Vessel(Item):
    """Something hollow that can hold a drink or food."""

    hollow: bool = usual(True, sure=1.0)
    empty_weight: Mass = nobody_knows(PHYSICAL)
    opening: OpenAt = usual("top", sure=0.95)
    flat_bottom: bool = usual(True, sure=0.95)
    flat_top: bool = usual(False, sure=0.95)
    edible: bool = usual(False, sure=1.0)
    sharp: bool = usual(False, sure=0.99)


@dataclass(kw_only=True, eq=False, repr=False)
class Mug(Vessel):
    """A drinking vessel with a handle, for hot drinks."""

    colour: Colour = usual("white", sure=0.4, others={"blue": 0.12, "black": 0.1, "grey": 0.08, "red": 0.08})
    form: Form = usual("cylinder", sure=0.95)
    length: Length = usual(115, 95, 140, sure=0.9)
    width: Length = usual(82, 70, 95, sure=0.9)
    height: Length = usual(95, 80, 115, sure=0.9)
    has_handle: bool = usual(True, sure=0.97)
    grip_width: Length = usual(12, 8, 18, sure=0.8)
    opening_width: Length = usual(75, 60, 88, sure=0.9)
    material: str = usual("ceramic", sure=0.85, others={"glass": 0.05, "steel": 0.05, "plastic": 0.04})
    empty_weight: Mass = usual(
        0.35, 0.25, 0.45, sure=0.85, by_material={"steel": (0.25, 0.12, 0.4), "plastic": (0.12, 0.06, 0.2)}
    )
    capacity: Volume = usual(300, 220, 400, sure=0.85)


@dataclass(kw_only=True, eq=False, repr=False)
class Glass(Vessel):
    """A drinking glass without a handle or stem."""

    colour: Colour = usual("clear", sure=0.93)
    form: Form = usual("cylinder", sure=0.95)
    length: Length = usual(70, 60, 85, sure=0.9)
    width: Length = usual(70, 60, 85, sure=0.9)
    height: Length = usual(125, 90, 160, sure=0.9)
    has_handle: bool = usual(False, sure=0.97)
    opening_width: Length = usual(65, 55, 80, sure=0.9)
    material: str = usual("glass", sure=0.95, others={"plastic": 0.05})
    empty_weight: Mass = usual(0.25, 0.12, 0.4, sure=0.85, by_material={"plastic": (0.05, 0.02, 0.1)})
    capacity: Volume = usual(300, 200, 400, sure=0.85)


@dataclass(kw_only=True, eq=False, repr=False)
class Bowl(Vessel):
    """A round open dish for soup, cereal or salad."""

    colour: Colour = usual("white", sure=0.6, others={"blue": 0.1, "grey": 0.08})
    form: Form = usual("bowl", sure=0.97)
    length: Length = usual(160, 120, 220, sure=0.85)
    width: Length = usual(160, 120, 220, sure=0.85)
    height: Length = usual(65, 45, 90, sure=0.85)
    grip_width: Length = usual(5, 3, 8, sure=0.85)
    """At the rim."""
    opening_width: Length = usual(150, 110, 210, sure=0.85)
    material: str = usual("ceramic", sure=0.75, others={"glass": 0.1, "plastic": 0.08, "steel": 0.05, "wood": 0.02})
    empty_weight: Mass = usual(
        0.45, 0.25, 0.8, sure=0.8, by_material={"steel": (0.25, 0.12, 0.5), "plastic": (0.12, 0.05, 0.25)}
    )
    capacity: Volume = usual(600, 350, 1200, sure=0.8)


@dataclass(kw_only=True, eq=False, repr=False)
class Bottle(Vessel):
    """A bottle for water or other drinks."""

    colour: Colour = usual("clear", sure=0.55, others={"green": 0.2, "brown": 0.1, "blue": 0.05})
    transparent: bool = usual(True, sure=0.85)
    form: Form = usual("cylinder", sure=0.95)
    length: Length = usual(80, 60, 95, sure=0.9)
    width: Length = usual(80, 60, 95, sure=0.9)
    height: Length = usual(300, 200, 350, sure=0.9)
    has_handle: bool = usual(False, sure=0.98)
    opening_width: Length = usual(22, 18, 38, sure=0.9)
    material: str = usual("plastic", sure=0.55, others={"glass": 0.4, "steel": 0.05})
    deformable: bool = usual(True, sure=0.55)
    """Those of thin plastic do."""
    empty_weight: Mass = usual(0.04, 0.02, 0.9, sure=0.8, by_material={"glass": (0.5, 0.3, 0.9), "steel": (0.35, 0.2, 0.5)})
    capacity: Volume = usual(1000, 500, 1500, sure=0.85)


@dataclass(kw_only=True, eq=False, repr=False)
class MilkCarton(Vessel):
    """A carton in which milk is sold."""

    colour: Colour = usual("white", sure=0.5, others={"blue": 0.25, "green": 0.15})
    form: Form = usual("box", sure=0.98)
    length: Length = usual(72, 65, 95, sure=0.9)
    width: Length = usual(72, 60, 95, sure=0.9)
    height: Length = usual(230, 190, 260, sure=0.9)
    has_handle: bool = usual(False, sure=0.99)
    opening_width: Length = usual(28, 20, 40, sure=0.85)
    material: str = usual("cardboard", sure=0.99)
    empty_weight: Mass = usual(0.035, 0.025, 0.05, sure=0.9)
    capacity: Volume = usual(1000, 500, 1000, sure=0.95)


@dataclass(kw_only=True, eq=False, repr=False)
class Pot(Vessel):
    """A cooking pot."""

    colour: Colour = usual("silver", sure=0.7, others={"black": 0.15, "red": 0.05})
    form: Form = usual("cylinder", sure=0.98)
    length: Length = usual(300, 210, 380, sure=0.85)
    width: Length = usual(220, 160, 280, sure=0.9)
    height: Length = usual(130, 90, 200, sure=0.9)
    has_handle: bool = usual(True, sure=0.98)
    grip_width: Length = usual(12, 6, 22, sure=0.8)
    opening_width: Length = usual(215, 155, 275, sure=0.9)
    material: str = usual("steel", sure=0.9, others={"ceramic": 0.03})
    empty_weight: Mass = usual(1.4, 0.7, 2.8, sure=0.85)
    capacity: Volume = usual(4000, 1500, 7000, sure=0.85)


# Other things that are carried ---------------------------------------------------------------------


@dataclass(kw_only=True, eq=False, repr=False)
class Plate(Item):
    """A flat dish to eat from."""

    edible: bool = usual(False, sure=1.0)
    sharp: bool = usual(False, sure=0.99)
    colour: Colour = usual("white", sure=0.75, others={"blue": 0.06, "grey": 0.06})
    form: Form = usual("disc", sure=0.95)
    length: Length = usual(260, 190, 290, sure=0.9)
    width: Length = usual(260, 190, 290, sure=0.9)
    height: Length = usual(24, 15, 35, sure=0.9)
    has_handle: bool = usual(False, sure=1.0)
    grip_width: Length = usual(5, 3, 8, sure=0.85)
    """At the rim."""
    flat_top: bool = usual(True, sure=0.9)
    flat_bottom: bool = usual(True, sure=0.98)
    material: str = usual("ceramic", sure=0.88, others={"glass": 0.04, "plastic": 0.04, "wood": 0.01, "steel": 0.01})
    weight: Mass = usual(
        0.6, 0.35, 0.85, sure=0.85, by_material={"plastic": (0.15, 0.05, 0.25), "steel": (0.3, 0.2, 0.5)}
    )


@dataclass(kw_only=True, eq=False, repr=False)
class Spoon(Item):
    """A spoon to eat with, as it lies on a table."""

    edible: bool = usual(False, sure=1.0)
    sharp: bool = usual(False, sure=0.99)
    colour: Colour = usual("silver", sure=0.9)
    form: Form = usual("bar", sure=0.95)
    length: Length = usual(195, 130, 215, sure=0.9)
    width: Length = usual(42, 28, 48, sure=0.9)
    height: Length = usual(20, 12, 28, sure=0.85)
    has_handle: bool = usual(True, sure=0.98)
    grip_width: Length = usual(10, 5, 20, sure=0.85)
    flat_top: bool = usual(False, sure=1.0)
    flat_bottom: bool = usual(False, sure=0.9)
    material: str = usual("steel", sure=0.92, others={"wood": 0.03, "plastic": 0.04})
    weight: Mass = usual(
        0.05, 0.02, 0.08, sure=0.9, by_material={"wood": (0.03, 0.01, 0.06), "plastic": (0.01, 0.004, 0.04)}
    )


@dataclass(kw_only=True, eq=False, repr=False)
class Apple(Item):
    """An apple, whole and raw."""

    edible: bool = usual(True, sure=1.0)
    sharp: bool = usual(False, sure=0.99)
    colour: Colour = usual("red", sure=0.6, others={"green": 0.25, "yellow": 0.13})
    form: Form = usual("ball", sure=0.98)
    length: Length = usual(75, 60, 90, sure=0.9)
    width: Length = usual(75, 60, 90, sure=0.9)
    height: Length = usual(70, 55, 85, sure=0.9)
    has_handle: bool = usual(False, sure=1.0)
    hollow: bool = usual(False, sure=1.0)
    flat_top: bool = usual(False, sure=1.0)
    flat_bottom: bool = usual(False, sure=0.95)
    material: str = usual("fruit", sure=1.0)
    weight: Mass = usual(0.18, 0.1, 0.27, sure=0.9)


# Where things stand --------------------------------------------------------------------------------


@dataclass(kw_only=True, eq=False, repr=False)
class Surface(Thing):
    """Something that stays where it is and that things are put on."""

    matter: Matter = usual("solid", sure=1.0)
    movable: bool = usual(False, sure=0.95)
    flat_top: bool = usual(True, sure=0.98)
    hard: bool = usual(True, sure=0.9)
    ground_level: bool = usual(False, sure=0.95)
    has_handle: bool = usual(False, sure=0.9)
    hollow: bool = usual(False, sure=0.8)
    edible: bool = usual(False, sure=1.0)
    sharp: bool = usual(False, sure=0.99)
    grip_width: Length = does_not_apply()


@dataclass(kw_only=True, eq=False, repr=False)
class Furniture(Surface):
    """A cupboard, drawer, fridge or the like.  Things are put inside, and whether any fit on top is another matter."""

    flat_top: bool = nobody_knows(GEOMETRICAL)
    hollow: bool = usual(True, sure=0.9)
    opening: OpenAt = usual("side", sure=0.7)


@dataclass(kw_only=True, eq=False, repr=False)
class Table(Surface):
    """A dining or kitchen table."""

    colour: Colour = usual("brown", sure=0.6, others={"white": 0.25, "black": 0.05})
    form: Form = usual("slab", sure=0.8)
    length: Length = usual(1400, 800, 2000, sure=0.85)
    width: Length = usual(850, 700, 1000, sure=0.85)
    height: Length = usual(750, 700, 780, sure=0.95)
    material: str = usual("wood", sure=0.75, others={"glass": 0.08, "plastic": 0.08, "steel": 0.04, "stone": 0.02})
    weight: Mass = usual(30, 12, 60, sure=0.8)


@dataclass(kw_only=True, eq=False, repr=False)
class Countertop(Surface):
    """A worktop in a kitchen."""

    colour: Colour = usual("grey", sure=0.35, others={"white": 0.25, "black": 0.2, "brown": 0.15})
    form: Form = usual("slab", sure=0.95)
    length: Length = usual(2000, 600, 3500, sure=0.8)
    width: Length = usual(600, 580, 700, sure=0.9)
    height: Length = usual(900, 850, 950, sure=0.9)
    """Above the floor."""
    material: str = usual("wood", sure=0.55, others={"stone": 0.35, "steel": 0.04})


@dataclass(kw_only=True, eq=False, repr=False)
class Floor(Surface):
    """What people and robots get about on."""

    colour: Colour = usual("brown", sure=0.4, others={"grey": 0.25, "white": 0.15, "beige": 0.15})
    form: Form = usual("slab", sure=1.0)
    movable: bool = usual(False, sure=1.0)
    ground_level: bool = usual(True, sure=0.99)
    material: str = usual("stone", sure=0.55, others={"wood": 0.35, "plastic": 0.08})


# What is poured ------------------------------------------------------------------------------------


@dataclass(kw_only=True, eq=False, repr=False)
class Substance(Thing):
    """Something without a shape of its own, which is kept in a vessel."""

    form: Form = does_not_apply()
    length: Length = does_not_apply()
    width: Length = does_not_apply()
    height: Length = does_not_apply()
    slenderness: Ratio = does_not_apply()
    has_handle: bool = does_not_apply()
    grip_width: Length = does_not_apply()
    hollow: bool = does_not_apply()
    opening: OpenAt = does_not_apply()
    opening_width: Length = does_not_apply()
    flat_top: bool = does_not_apply()
    flat_bottom: bool = does_not_apply()
    ground_level: bool = does_not_apply()
    material: str = does_not_apply()
    weight: Mass = does_not_apply()
    empty_weight: Mass = does_not_apply()
    capacity: Volume = does_not_apply()
    hard: bool = does_not_apply()
    brittle: bool = does_not_apply()
    deformable: bool = does_not_apply()
    conductive: bool = does_not_apply()
    absorbent: bool = does_not_apply()
    penetrable: bool = does_not_apply()
    sharp: bool = does_not_apply()
    heatproof: bool = does_not_apply()
    permeable: bool = does_not_apply()
    fill_level: Ratio = does_not_apply()
    full: bool = does_not_apply()

    @classproperty
    def usual_vessel(cls) -> type[Vessel]:
        """What it is usually kept in, as far as anybody has said."""
        return Vessel


@dataclass(kw_only=True, eq=False, repr=False)
class Liquid(Substance):
    """Something that flows and takes the shape of whatever holds it."""

    matter: Matter = usual("liquid", sure=1.0)


@dataclass(kw_only=True, eq=False, repr=False)
class Paste(Substance):
    """Something soft that is spread or kneaded.  Like a liquid it has no shape of its own, but it does not run."""

    matter: Matter = usual("paste", sure=0.95)


@dataclass(kw_only=True, eq=False, repr=False)
class Powder(Substance):
    """Something dry and loose, in grains or finer.  It runs almost like a liquid."""

    matter: Matter = usual("powder", sure=1.0)
    transparent: bool = usual(False, sure=0.95)


@dataclass(kw_only=True, eq=False, repr=False)
class Water(Liquid):
    edible: bool = usual(True, sure=1.0)
    colour: Colour = usual("clear", sure=0.99)
    transparent: bool = usual(True, sure=0.99)
    density: Density = usual(1.0, 0.96, 1.0, sure=1.0)


@dataclass(kw_only=True, eq=False, repr=False)
class Milk(Liquid):
    """Milk by itself, without its carton."""

    edible: bool = usual(True, sure=1.0)
    colour: Colour = usual("white", sure=0.99)
    transparent: bool = usual(False, sure=0.99)
    density: Density = usual(1.03, 1.02, 1.04, sure=0.98)
    foaming: bool = usual(True, sure=0.8)

    @classproperty
    def usual_vessel(cls) -> type[Vessel]:
        """A carton, as it is sold."""
        return MilkCarton


# The rest of the household ---------------------------------------------------------------------------


def make_kind(
    name: str,
    sort: type[Thing],
    usual: typing.Mapping[str, Usual],
    about: str,
    *,
    usual_vessel: type[Vessel] | None = None,
    sort_said_by: str | None = None,
) -> type[Thing]:
    """
    A class like those that are written out above.

    :param usual_vessel: for a substance, what it is usually kept in if that is known.
    :param sort_said_by: the language model that said of which sort it is, if that was one.
    """
    fields = [
        (each, Thing.__annotations__[each], dataclasses.field(default=NOT_SAID, metadata={"usual": said}))
        for each, said in usual.items()
    ]
    members = {"__doc__": about, "__module__": __name__}
    if sort_said_by is not None:
        members["sort_said_by"] = sort_said_by
    if usual_vessel is not None:
        members["usual_vessel"] = usual_vessel
    return dataclasses.make_dataclass(name, fields, bases=(sort,), namespace=members, kw_only=True, eq=False, repr=False)


def _from_file(written: tuple[type[Thing], ...]) -> tuple[type[Thing], ...]:
    """
    The kinds in ``household.json``, each a special case of one that is written out here or stands before it.  Where a language model was
    asked once and its answer looked over, the entry names it, and so does a single property that is of somebody else than the rest.
    """
    known = {kind.__name__: kind for kind in written}
    for name, entry in json.loads(Path(__file__).with_name("household.json").read_text(encoding="utf-8")).items():
        said = {
            each: Usual(
                value=usual["value"], low=usual.get("low"), high=usual.get("high"), confidence=usual["sure"],
                others=usual.get("others", {}),
                by_material={word: tuple(numbers) for word, numbers in usual.get("by_material", {}).items()},
                said_by=usual.get("said_by", entry.get("said_by")), taken_from=usual.get("taken_from"),
            )
            for each, usual in entry["usual"].items()
        }  # fmt: skip
        vessel = known[entry["kept_in"]] if "kept_in" in entry else None
        known[name] = make_kind(name, known[entry["kind_of"]], said, entry["about"], usual_vessel=vessel)
    return tuple(kind for kind in known.values() if kind not in written)


GENERAL: tuple[type[Thing], ...] = (Vessel, Surface, Furniture, Thing, Item, Substance, Liquid, Paste, Powder)
"""Kinds of which too little is known to be stored, but that a query can ask about."""

_WRITTEN: tuple[type[Thing], ...] = (
    Mug, Glass, Bowl, Bottle, MilkCarton, Pot, Plate, Spoon, Apple, Table, Countertop, Floor, Water, Milk,
)  # fmt: skip
LAID_OUT: tuple[type[Thing], ...] = (*_WRITTEN, *_from_file((*_WRITTEN, *GENERAL)))
"""The kinds of which the usual is stored.  To add one, write a class and put it above, or describe it in ``household.json``."""

ALSO_CALLED = {"cup": "Mug"}
"""Other names for some of them, in small letters."""


@functools.cache
def kinds() -> dict[str, type[Thing]]:
    return {kind.__name__: kind for kind in (*LAID_OUT, *GENERAL)}


def plain(name: str) -> str:
    """MilkCarton, milk carton and milk_carton are the same."""
    return "".join(letter for letter in name.lower() if letter.isalnum())


def meant_by(name: str) -> str:
    """The plain name of the kind that a word stands for."""
    return plain(ALSO_CALLED.get(plain(name), name))


def kind_called(name: str) -> type[Thing]:
    """
    :raises NoSuchName: if there is no kind of that name.
    """
    found = next((kind for each, kind in kinds().items() if plain(each) == meant_by(name)), None)
    if found is None:
        raise NoSuchName(f"There is no kind of thing {name!r}.{did_you_mean(name, kinds())}")
    return found


__all__ = ["DOES_NOT_APPLY", "NOT_KNOWN", *(kind.__name__ for kind in (*_WRITTEN, *GENERAL))]
