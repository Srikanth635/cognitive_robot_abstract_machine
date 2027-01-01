"""
Works out everything that is known of one thing.  What the world says comes first, then what follows from other properties, and what is usual
last.  The layers are gone through in their order, since each follows from those before it.
"""

from __future__ import annotations

import functools
import typing
from collections.abc import Mapping

from kr_systems.knowledge_systems.properties.materials import FOLLOWS_FROM_MATERIAL, SAME_MATERIAL, materials
from kr_systems.knowledge_systems.properties.property import DOES_NOT_APPLY, NOT_KNOWN, Origin, Property, Usual
from kr_systems.knowledge_systems.properties.things import Item, Thing, Vessel, property_names, with_article
from kr_systems.knowledge_systems.properties.values import (
    Colour,
    Density,
    Finish,
    Form,
    Length,
    Mass,
    Matter,
    OpenAt,
    PropertyError,
    Quantity,
    Ratio,
    Volume,
    Word,
)

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.properties.dispositions import Disposition

QUANTITIES: dict[str, type[Quantity]] = {
    "length": Length, "width": Length, "height": Length, "grip_width": Length, "opening_width": Length,
    "slenderness": Ratio, "fill_level": Ratio, "weight": Mass, "empty_weight": Mass, "capacity": Volume, "density": Density,
}  # fmt: skip
WORDS: dict[str, type[Word]] = {
    "colour": Colour, "finish": Finish, "form": Form, "opening": OpenAt, "matter": Matter,
}  # fmt: skip
SIZES = ("length", "width", "height")
FILLS_ITS_BOX = {Form.BALL: 0.524, Form.BOX: 1.0, Form.CYLINDER: 0.785, Form.DISC: 0.785}
"""How much of the box around it a solid of that form takes up."""

ROUGHLY = 0.9
"""How sure an estimate is that takes a thing for a plain solid of its form."""
FULL_FROM = 0.9
"""How full something is when nothing more should be poured in."""
CONTENTS = Density(1.0, 0.5, 1.4)
"""What fills a vessel, if nobody has said what that is: most of it weighs as much as water, flour less and honey more."""
WORLD_SAYS = "the world says so"


def is_number(value: typing.Any) -> bool:
    """Whether it is a number, which yes and no are not."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def typed(name: str, value: typing.Any) -> typing.Any:
    """
    A bare number or word as what it is in that property.

    :raises PropertyError: if it can be nothing of the kind.
    """
    if sort := QUANTITIES.get(name):
        if not is_number(value):
            raise PropertyError(f"The {name} is a number in {sort.UNIT or 'no unit'}, and not {value!r}.")
        if isinstance(value, Quantity) and type(value) is not sort:
            raise PropertyError(f"The {name} is a {sort.__name__}, and not {value!r}.")
        return value if isinstance(value, sort) else sort(value)
    if words := WORDS.get(name):
        if str(value) not in {str(word) for word in words}:
            raise PropertyError(f"The {name} is one of {', '.join(map(str, words))}, and not {value!r}.")
        return words(str(value))
    if name == "material":
        word = " ".join(str(value).lower().split())
        return SAME_MATERIAL.get(word, word)
    if not isinstance(value, bool):
        raise PropertyError(f"{name} is either True or False, and not {value!r}.")
    return value


def least(quantity: Quantity) -> float:
    return float(quantity) if quantity.low is NOT_KNOWN else float(quantity.low)


def most(quantity: Quantity) -> float:
    return float(quantity) if quantity.high is NOT_KNOWN else float(quantity.high)


@functools.cache
def _materials() -> Mapping[str, typing.Any]:
    return materials()


def work_out(thing: Thing, said: Mapping[str, typing.Any]) -> None:
    """
    :param said: what the world says of it.
    """
    _Working(thing, {name: typed(name, value) for name, value in said.items()}).all()


class _Working:
    """Fills in everything that is known of one thing, layer by layer."""

    def __init__(self, thing: Thing, said: Mapping[str, typing.Any]):
        self.thing, self.said, self.kind = thing, said, type(thing)
        self.materials = {**thing.further_materials, **_materials()}

    def all(self) -> None:
        for name in property_names():
            self.first(name)
        self.from_material()
        self.from_colour()
        self.from_sizes()
        self.from_density()
        self.from_fill_level()
        self.dispositions()

    # What is said and what is usual ---------------------------------------------------------------

    def first(self, name: str) -> None:
        usual = self.kind.usual(name)
        if name in self.said:
            self.put(name, self.said[name], Origin.WORLD, 1.0, WORLD_SAYS)
        elif usual.value is None:
            missing = NOT_KNOWN if usual.applies else DOES_NOT_APPLY
            because = (
                "nobody has said" if usual.applies else f"it makes no sense for {with_article(self.kind.__name__)}"
            )
            self.put(name, missing, None, 0.0, because)
        else:
            origin = Origin.SUGGESTED if usual.said_by else Origin.ASSUMED
            because = f"{usual.said_by} says that it is {self.usually()}" if usual.said_by else self.usually()
            self.put(
                name, self.usual_value(name, usual), origin, usual.confidence, because, (), usual.chances, usual.said_by
            )

    def usual_value(self, name: str, usual: Usual) -> typing.Any:
        if sort := QUANTITIES.get(name):
            return sort(usual.value, usual.low, usual.high)
        return typed(name, usual.value)

    def usually(self) -> str:
        return f"usual for {with_article(self.kind.__name__)}"

    def put(
        self,
        name: str,
        value: typing.Any,
        origin: Origin | None,
        confidence: float,
        because: str,
        rests_on: tuple[str, ...] = (),
        chances: Mapping[typing.Any, float] | None = None,
        said_by: str | None = None,
    ) -> None:
        said_by = said_by or next((self[each].said_by for each in rests_on if self[each].said_by), None)
        self.thing.properties[name] = Property(
            thing=self.thing, name=name, value=value, layer=self.kind.usual(name).layer, origin=origin,
            confidence=round(confidence, 4), because=because, rests_on=rests_on,
            chances={str(each): chance for each, chance in (chances or {}).items()} if name in {*WORDS, "material"} else {},
            said_by=said_by,
        )  # fmt: skip

    def __getitem__(self, name: str) -> Property:
        return self.thing.properties[name]

    # What follows ---------------------------------------------------------------------------------

    @property
    def is_unusual_material(self) -> bool:
        """Whether the world says that it is made of something else than most such things."""
        usual = self.kind.usual("material")
        return "material" in self.said and self.said["material"] != usual.value

    def from_material(self) -> None:
        """What a thing is like because of what it is made of.  What the class itself says only holds for the usual material."""
        material = self["material"]
        if not material.is_known:
            return
        for name in FOLLOWS_FROM_MATERIAL:
            if name in self.said or (self[name].is_known and not self.is_unusual_material):
                continue
            self.from_mixture(name, material)
        if self.is_unusual_material:
            made_of = self.materials.get(material.value)
            for name in ("colour", "finish"):
                if name in self.said:
                    continue
                known = made_of.usual(name) if made_of else None
                if known and known.value is not None:
                    self.put(
                        name, typed(name, known.value), Origin.DERIVED, known.confidence,
                        f"it is made of {material.value}", ("material",), known.chances, known.said_by,
                    )  # fmt: skip
                else:
                    self.less_sure(name, material.value)
            self.weight_by_material(material.value)

    @property
    def own_weight(self) -> str:
        """What is usual of a vessel is said of an empty one."""
        return "empty_weight" if isinstance(self.thing, Vessel) else "weight"

    def from_mixture(self, name: str, material: Property) -> None:
        """
        Weighs what each usual material would mean.  Most plates are ceramic and a few glass, and both are brittle, so a plate is brittle
        nearly for sure.
        """
        made_of = material.chances or {material.value: 1.0}
        chances: dict[typing.Any, float] = {}
        said_by = None
        for word, chance in made_of.items():
            known = self.materials[word].usual(name) if word in self.materials else None
            if known is None or known.value is None:
                continue
            said_by = said_by or known.said_by
            chances[known.value] = chances.get(known.value, 0.0) + chance * known.confidence
            if isinstance(known.value, bool):
                chances[not known.value] = chances.get(not known.value, 0.0) + chance * (1 - known.confidence)
        words = material.value
        if not chances:
            self.put(name, NOT_KNOWN, None, 0.0, f"nothing is known of the material {words}", ("material",))
            return
        value = max(chances, key=chances.__getitem__)
        if name == "density":
            known = next(
                each
                for word in made_of
                if word in self.materials and (each := self.materials[word].usual(name)).value == value
            )
            value = Density(known.value, known.low, known.high)
            confidence = chances[known.value]
        else:
            confidence = chances[value]
        sure = "it is" if material.origin == Origin.WORLD else "it is usually"
        self.put(name, value, Origin.DERIVED, confidence, f"{sure} made of {words}", ("material",), None, said_by)

    def less_sure(self, name: str, material: str) -> None:
        """What is usual is kept, but it was said of things made of something else."""
        was = self[name]
        if was.is_known:
            because = f"{was.because}, but this one is made of {material}"
            self.put(name, was.value, was.origin, was.confidence / 2, because, (), was.chances, was.said_by)

    def weight_by_material(self, material: str) -> None:
        name = self.own_weight
        if name in self.said:
            return
        if (known := self.kind.usual(name).by_material.get(material)) is None:
            self.less_sure(name, material)
            return
        because = f"usual for {with_article(self.kind.__name__)} made of {material}"
        self.put(name, Mass(*known), Origin.DERIVED, 0.8, because, ("material",))

    def from_colour(self) -> None:
        if self.said.get("colour") == Colour.CLEAR and "transparent" not in self.said:
            self.put("transparent", True, Origin.DERIVED, 1.0, "it is clear", ("colour",))

    def from_sizes(self) -> None:
        """Something larger than usual also holds more and weighs more."""
        seen = tuple(name for name in SIZES if name in self.said)
        usual = {name: self.kind.usual(name).value for name in SIZES}
        if seen and all(usual.values()) and isinstance(self.thing, Item):
            ratio = {name: float(self[name].value) / usual[name] for name in SIZES}
            has_handle = True in (self["has_handle"].value, self.kind.usual("has_handle").value)
            across = ratio["width"] if has_handle else ratio["length"]  # a handle makes it longer, and holds nothing
            factor = across * ratio["width"] * ratio["height"]
            if factor > 0:
                because = "worked out from its size and what is usual"
                walls = factor ** (2 / 3) if self["hollow"].value == True else factor
                for name, by in (("capacity", factor), (self.own_weight, walls), ("opening_width", ratio["width"])):
                    was = self[name]
                    if name not in self.said and was.is_known:
                        rests_on = (*was.rests_on, *seen)
                        sure = was.confidence * ROUGHLY
                        self.put(name, was.value.times(by), Origin.DERIVED, sure, because, rests_on, None, was.said_by)
        self.slenderness()
        self.grip()

    def slenderness(self) -> None:
        height, width = self["height"], self["width"]
        if "slenderness" in self.said or not (height.is_known and width.is_known) or not width.value:
            return
        value = Ratio(round(float(height.value) / float(width.value), 2))
        because = f"it is {height.value} high and {width.value} wide"
        sure = height.confidence * width.confidence
        self.put("slenderness", value, Origin.DERIVED, sure, because, ("height", "width"))

    def grip(self) -> None:
        """Without a handle or rim to hold it by, a hand has to go around the thing itself."""
        handle, grip = self["has_handle"], self["grip_width"]
        lost_its_handle = "has_handle" in self.said and not handle.value and self.kind.usual("has_handle").value is True
        if "grip_width" in self.said or grip.value is DOES_NOT_APPLY or (grip.is_known and not lost_its_handle):
            return
        known = [self[name] for name in ("width", "length") if self[name].is_known]
        if not known:
            return
        least = min(known, key=lambda each: float(each.value))
        because = (
            "that is its smaller side" if not lost_its_handle else "it has no handle, and that is its smaller side"
        )
        self.put("grip_width", least.value, Origin.DERIVED, least.confidence, because, (least.name,))

    def from_density(self) -> None:
        """
        What a solid weighs, if the world says how dense it is, or how large it is and nobody has said what such things weigh.  A plate does not fill
        the box around it, so what is usual says more than how dense ceramic is.
        """
        density, form = self["density"], self["form"]
        if (
            "weight" in self.said or not {"density", *SIZES} & set(self.said) or not density.is_known
            or self["hollow"].value == True or form.value not in tuple(FILLS_ITS_BOX) or not isinstance(self.thing, Item)
        ):  # fmt: skip
            return
        if self["weight"].is_known and "density" not in self.said:
            return
        litres = float(self["length"].value) * float(self["width"].value) * float(self["height"].value) / 1e6
        value = density.value.times(litres * FILLS_ITS_BOX[form.value])
        sure = density.confidence * form.confidence * min(self[name].confidence for name in SIZES) * ROUGHLY
        because = f"worked out from its size and its density of {density.value}"
        self.put(
            "weight", Mass(float(value), *(None if end is NOT_KNOWN else end for end in (value.low, value.high))),
            Origin.DERIVED, sure, because, ("density", *SIZES),
        )  # fmt: skip

    def from_fill_level(self) -> None:
        """Whether a vessel is full, and what it weighs with what is in it."""
        level, room = self["fill_level"], self["capacity"]
        if level.is_known and "full" not in self.said:
            because = f"it is {float(level.value):.0%} full"
            self.put("full", level.value >= FULL_FROM, Origin.DERIVED, level.confidence, because, ("fill_level",))
        if not isinstance(self.thing, Vessel) or "weight" in self.said:
            return
        empty = self["empty_weight"]
        if not empty.is_known:
            return
        if level.is_known and level.value <= 0:
            weight, because, rests_on = empty.value, "there is nothing in it", ("empty_weight", "fill_level")
            self.put("weight", weight, Origin.DERIVED, empty.confidence, because, rests_on)
        elif level.is_known and room.is_known:
            litres = float(level.value) * float(room.value) / 1000
            weight = Mass(
                float(empty.value) + litres * CONTENTS,
                least(empty.value) + litres * CONTENTS.low,
                most(empty.value) + litres * CONTENTS.high,
            )
            because = f"it is {float(level.value):.0%} full, and that is taken to weigh as much as water"
            sure = empty.confidence * room.confidence * ROUGHLY
            self.put("weight", weight, Origin.DERIVED, sure, because, ("empty_weight", "capacity", "fill_level"))
        else:
            heaviest = most(empty.value) + most(room.value) / 1000 * CONTENTS if room.is_known else None
            because = "it weighs that much empty, and nobody has said how full it is"
            weight = Mass(float(empty.value), least(empty.value), heaviest)
            self.put("weight", weight, Origin.DERIVED, empty.confidence / 2, because, ("empty_weight",))

    def from_contents(self, *, trait: str) -> None:
        """What something called after its contents can be used for because of these: what the world calls milk can be poured."""
        contents = self.thing.contents
        if trait in self.said or contents is None or (found := contents.details(trait)).value is not True:
            return
        because = f"that is so for the {contents.name} in it: {found.because}"
        self.put(trait, True, Origin.DERIVED, found.confidence, because, (), None, found.said_by)

    def is_stated(self, kind: type[Disposition]) -> bool:
        """
        Whether it is said of such things by themselves, since it does not follow from the rest: a lamp breaks, although most of it is steel.
        For something made of another material that only counts if the material has nothing to do with it: no fork is there to cut with.
        """
        by_material = any(each.property in FOLLOWS_FROM_MATERIAL for each in kind.rests_on)
        return self.kind.usual(kind.trait).value is not None and not (by_material and self.is_unusual_material)

    def dispositions(self) -> None:
        """What it can be used for, and what can happen to it, by the rules, as far as nobody has said it."""
        from kr_systems.knowledge_systems.properties.dispositions import DISPOSITIONS

        for kind in DISPOSITIONS:
            if kind.trait not in self.said and not self.is_stated(kind):
                value, sure, because = kind.judge(self.thing)
                rests_on = tuple(dict.fromkeys(each.property for each in kind.rests_on if self[each.property].is_known))
                origin = None if value is NOT_KNOWN else Origin.DERIVED
                self.put(kind.trait, value, origin, sure, because, rests_on if origin else ())
            if kind.affords and self[kind.trait].value is not True:
                self.from_contents(trait=kind.trait)
            found = self[kind.trait]
            if found.value is True:
                self.thing.dispositions.append(
                    kind(bearer=self.thing, confidence=found.confidence, because=found.because)
                )
