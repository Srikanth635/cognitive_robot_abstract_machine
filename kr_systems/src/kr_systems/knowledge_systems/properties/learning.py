"""
Finds out what is usual of things and materials that nobody has laid down here, by asking a model.  It is the last resort: what the world says,
what is laid down and what follows from that all come first.

A model is only asked for what can be seen, measured or weighed, and for what something is made of.  Whether it is fragile, what it is disposed
to and what it affords follows from that by the same rules as for everything else.  Every answer is checked.  What cannot be right is asked once
more, and left as not known if it is still wrong.  What is left is kept, and always says which model it is from.
"""

from __future__ import annotations

import difflib
import math
import re
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field

from kr_systems import NUMBER, TEXT, Asking, Contract, NoAnswer, list_of, one_of, record

from kr_systems.knowledge_systems.properties.deriving import QUANTITIES, WORDS, is_number, typed
from kr_systems.knowledge_systems.properties.materials import SAME_MATERIAL, Material, SuggestedMaterial, materials
from kr_systems.knowledge_systems.properties.property import Usual
from kr_systems.knowledge_systems.properties.things import Furniture, Item, Liquid, Paste, Powder, Surface, Thing, Vessel, make_kind, plain
from kr_systems.knowledge_systems.properties.values import Colour, Finish, Form, OpenAt, PropertyError

GENERAL_KINDS: dict[str, type[Thing]] = {
    each.__name__: each for each in (Vessel, Item, Furniture, Surface, Liquid, Paste, Powder)
}
"""What a new kind can be a special case of."""

SURE_AT_MOST = 0.9
"""A model is never taken to be surer than this, whatever it says."""
WORTH_ASKING = 0.25
"""How usual a material that nobody knows has to be before it is asked about as well."""
SPELLED_ALIKE = 0.85
"""From here on a name counts as a slip in the spelling of a known one, and nobody is asked about it."""

LISTS: dict[str, str] = {"colours": "colour", "materials": "material", "forms": "form", "openings": "opening"}
"""The lists of words in an answer, with the property that each is about."""
SIZES = ("length", "width", "height")
TELLS: dict[type[Thing], frozenset[str]] = {
    Item: frozenset(
        {*SIZES, "grip_width", "weight", "has_handle", "hollow", "flat_top", "flat_bottom", "colour", "material", "form",
         "opening", "edible", "sharp"}
    ),
    Vessel: frozenset(
        {*SIZES, "grip_width", "opening_width", "empty_weight", "capacity", "has_handle", "flat_top", "flat_bottom", "colour",
         "material", "form", "opening"}
    ),
    Surface: frozenset({*SIZES, "weight", "has_handle", "hollow", "flat_top", "colour", "material", "form"}),
    Furniture: frozenset({*SIZES, "weight", "has_handle", "hollow", "flat_top", "colour", "material", "form", "opening"}),
    **dict.fromkeys((Liquid, Paste, Powder), frozenset({"colour", "transparent", "density", "edible"})),
}  # fmt: skip
"""What an answer can say of each sort.  Anything else in it is passed over.  The sort itself says whether it is carried about."""
OF_A_MATERIAL = (
    "transparent",
    "hard",
    "brittle",
    "deformable",
    "conductive",
    "absorbent",
    "flammable",
    "heatproof",
    "penetrable",
)

LIMITS: dict[str, tuple[float, float]] = {
    "length": (1, 6000), "width": (0.1, 6000), "height": (0.1, 4000), "grip_width": (0.1, 1000), "opening_width": (1, 3000),
    "weight": (0.0005, 1000), "empty_weight": (0.0005, 1000), "capacity": (1, 1_000_000), "density": (0.005, 22),
}  # fmt: skip
"""Beyond these, nothing in a household can be, in the units of the properties."""
SPREAD_AT_MOST = 100
"""How many times as much the largest can be as the smallest."""
LIGHTEST = 0.002
"""Kilograms for each litre of the box around a thing.  Even a balloon with its skin has more."""


def is_possible(*, name: str, value: typing.Any) -> bool:
    """Whether a thing in a household can have such a value there.  It can be anything that somebody has noted, such as 90 for 90 %."""
    if name in QUANTITIES:
        if not is_number(value):
            return False
        smallest, largest = (0, 1) if name == "fill_level" else LIMITS.get(name, (0, math.inf))
        return smallest <= value <= largest
    if name in WORDS:
        return str(value) in {str(word) for word in WORDS[name]}
    return isinstance(value, str) if name == "material" else isinstance(value, bool)


# Questions -----------------------------------------------------------------------------------------

SYSTEM = """You tell a household robot what is usual of things in homes. It uses your answer only where it has not looked yet, so give what \
is most common, not what is possible.

<rules>
1. Think of ordinary things as they are sold and used today: empty, clean and whole, standing or lying as they usually do. Something soft \
that is there to be filled has the size that it has when it is full.
2. A number has a "typical" value in the middle, and about nine in ten are between "low" and "high". It is in the unit that is given for it.
3. A question is answered with "yes" or "no", whichever holds for more of them. "sure" is how many of them that holds for, from 0.5 to 1.
4. Say "neither" to a question only if it makes no sense here, or if yes and no are equally common. Leave out a number only if it makes \
no sense here, or if it varies so much that nothing is usual.
5. "share" is how many of all of them are so, from 0 to 1. List the most common first, and only what is not rare. The shares of one list \
add up to 1 at most.
6. Do not say what it is used for, or whether it is fragile. That is worked out from your answer.
</rules>"""

SORTS = """Vessel: something hollow that people carry about and that can hold things or liquids, such as a cup, bucket or basket.
Item: anything else that people carry about, such as a fork, a book, a loaf of bread or a small appliance.
Furniture: something hollow that stays where it is, with room inside, such as a cupboard, a fridge or an oven.
Surface: something solid that stays where it is and that things are put on or that people sit or lie on, such as a table or a bench.
Liquid: something that flows, by itself and without what holds it, such as water or oil.
Paste: something soft that is spread, scooped or kneaded, by itself and without what holds it, such as butter or dough.
Powder: something dry and loose, in grains or finer, by itself and without what holds it, such as sand or pepper."""

NUMBERS = {
    "length": "mm, the longer one of the two horizontal sizes, with a handle if it has one; for something long that lies down, its whole length",
    "width": "mm, the shorter horizontal size, without a handle",
    "height": "mm, how high it is as it usually lies or stands; for Furniture and Surface, how far the top is above the floor",
    "grip_width": "mm, how far apart the two sides are where one hand best holds it, such as a handle, a rim or its narrowest part",
    "opening_width": "mm, how wide the opening of a Vessel is",
    "weight": "kg, for anything that is no Vessel",
    "empty_weight": "kg, only for a Vessel: what it weighs with nothing in it",
    "capacity": "ml, how much a Vessel holds",
    "density": "kg per litre, only for a Liquid, Paste or Powder; for a Powder with the air between its grains",
}
QUESTIONS = {
    "has_handle": "does it have a handle, or a long part that is made to be held?",
    "hollow": "is there one large empty space inside, as in a box or a cup, and not just pores or gaps?",
    "flat_top": "is there an even area on top, hard or soft, where things stay when they are put down?",
    "flat_bottom": "does it stand or lie on a flat side by itself, so that it does not roll?",
    "edible": "is it there to be eaten or drunk?",
    "sharp": "does it have a blade or an edge that is made to cut?",
    "transparent": "only for a Liquid, Paste or Powder: can one see through it?",
}
"""What is asked of a thing, in words that need nothing else to be understood."""

OF_ITSELF = {
    "transparent": "can one see through it?",
    "hard": "does it keep its shape when a finger presses it firmly?",
    "brittle": "does it usually break or shatter when it falls onto a hard floor?",
    "deformable": "does a firm grip of a hand dent or squeeze it?",
    "conductive": "does it conduct heat well, as metals do?",
    "absorbent": "does it take in water?",
    "flammable": "does it catch fire at a flame?",
    "heatproof": "does neither boiling water nor an oven do it any harm?",
    "penetrable": "does a sharp kitchen knife go through it without much force?",
}
"""The same of a material."""


def _form(found: tuple[str, ...], **more: typing.Any) -> dict[str, typing.Any]:
    return record(found=one_of(found), **more)


def _quantities(names: typing.Iterable[str]) -> dict[str, typing.Any]:
    return list_of(name=one_of(names), low=NUMBER, typical=NUMBER, high=NUMBER, sure=NUMBER)


def _truths(names: typing.Iterable[str]) -> dict[str, typing.Any]:
    """
    Each question has a place of its own, so that none is passed over.  For the numbers as well, the form would be larger than the API takes.
    """
    return record(**{name: record(answer=one_of(("yes", "no", "neither")), sure=NUMBER) for name in names})


def _lines(of_each: Mapping[str, str], names: typing.Collection[str]) -> str:
    return "\n".join(f"{name}: {words}" for name, words in of_each.items() if name in names)


def _shares(words: typing.Iterable[str] | None = None) -> dict[str, typing.Any]:
    return list_of(word=TEXT if words is None else one_of(words), share=NUMBER)


@dataclass(frozen=True, kw_only=True)
class Hint:
    """What is known of a kind already, although nothing is usual of it yet."""

    sorts: tuple[type[Thing], ...] = tuple(GENERAL_KINDS.values())
    """What it can be a special case of."""
    description: str = ""


def in_short(material: Material) -> str:
    """What a material is like, in a line, so that a model does not take one that has only the name in common."""
    is_like = {
        "hard": ("hard", "soft"), "brittle": ("breaks when it falls", "does not break when it falls"),
        "deformable": ("dented by a firm grip", "not dented by a grip"), "absorbent": ("takes in water", "takes in no water"),
    }  # fmt: skip
    known = [(words, material.usual(name).value) for name, words in is_like.items()]
    return f"{material.word}: {', '.join(words[0] if so else words[1] for words, so in known if so is not None)}"


class Described[About](Contract[About, "_Reading | None"]):
    """What both sorts of questions have in common."""

    keeps_what_is_right = True
    word: typing.ClassVar[str]
    """What ``found`` says if there is such a thing."""

    def system(self) -> str:
        return SYSTEM

    def broken(self, about: About, data: typing.Any) -> list[str]:
        """:meth:`read` tells, since answers of earlier forms are still in files."""
        return []

    def is_found(self, data: typing.Any) -> bool:
        """
        Whether there is such a thing or material, according to an answer.

        :raises NoAnswer: if the answer does not have the agreed form.
        """
        if not isinstance(data, Mapping) or not isinstance(data.get("found"), str):
            raise NoAnswer("The answer does not have the agreed form.")
        return data["found"] == self.word

    def check(self, about: About, answer: _Reading | None) -> list[str]:
        return [] if answer is None else [*answer.problems.values()]


@dataclass(frozen=True, kw_only=True)
class AboutThing:
    """What a thing is asked about with."""

    name: str
    hint: Hint = field(default_factory=Hint)
    known: Mapping[str, Material] = field(default_factory=materials)
    """All materials that are known, also those that were learned."""
    told: Mapping[str, Usual] = field(default_factory=dict)
    """What other systems know of it, by the property, so that nobody is asked for that."""


def _in_a_line(name: str, said: Usual) -> str:
    if name not in QUANTITIES:
        return f"{name}: {'yes' if said.value else 'no'}"
    return f"{name}: {said.low:.3g} to {said.high:.3g} {QUANTITIES[name].UNIT}"


class ThingContract(Described[AboutThing]):
    """What is usual of a kind of thing."""

    word = "thing"

    def subject(self, about: AboutThing) -> str:
        return f"thing {about.name}"

    def background(self, about: AboutThing) -> dict[str, str]:
        everything, description = self._can_be_told(about), about.hint.description
        sorts = {sort.__name__ for sort in about.hint.sorts}
        return {
            "thing": in_words(about.name) + (f": {description}" if description else ""),
            "sorts": "\n".join(line for line in SORTS.splitlines() if line.partition(":")[0] in sorts),
            "numbers": _lines(NUMBERS, everything),
            "questions": _lines(QUESTIONS, everything),
            "materials": "\n".join(map(in_short, materials().values())),
            **({"known_already": "\n".join(map(_in_a_line, about.told, about.told.values()))} if about.told else {}),
        }

    def request(self, about: AboutThing) -> str:
        return """Say what is usual of this thing in a home. Go through these steps:

1. "found": "thing" if it can be seen and touched and has a usual look and size. "too general" for a word for many different things that have names of \
their own, such as food or tool. "no such thing" for anything else, such as a person, a room, a part of a building or a word that means nothing. If it \
is not "thing", say "neither" to every question and leave the lists empty.
2. "sort": first see whether people pick it up to use it or to put it away, or whether it stands on the floor or is fixed in its place. Then \
take the one of the sorts above that fits best.
3. "quantities": go through the numbers above one by one, and give each that makes sense for this sort.
4. "truths": every question above. Look at the thing as a whole.
5. "materials": what it mainly consists of. What a material is like is taken to hold for the thing as well. So use a word from the list only \
if everything that is said there is true of this thing too. Otherwise use the plain, common name of what it consists of, in lower case and as \
narrow as needed: foam, rubber or textile for something soft, and for something to eat a word such as bread or cheese.
6. "colours" and "forms": the common ones with their shares.
7. "openings": where one can put something into its empty space, and "none" if that is closed all around. Leave it empty if it is not hollow.

Before you answer, see that it fits together:
- The width is not more than the length.
- The opening_width is not more than the length.
- The grip_width is not more than the largest size.
- A Vessel holds less than a box of its length, width and height would. Such a box has length x width x height / 1000 ml.
- The weight is possible for something of this size and these materials."""

    def schema(self, about: AboutThing) -> dict[str, typing.Any]:
        everything = self._can_be_told(about)
        return _form(
            ("thing", "too general", "no such thing"),
            sort=one_of(sort.__name__ for sort in about.hint.sorts),
            quantities=_quantities(name for name in NUMBERS if name in everything),
            truths=_truths(name for name in QUESTIONS if name in everything),
            materials=_shares(),
            colours=_shares(Colour),
            forms=_shares(Form),
            openings=_shares(OpenAt),
        )

    def read(self, about: AboutThing, data: typing.Any) -> _Reading | None:
        return thing_from(about.name, data, "", about.known, about.told)[1] if self.is_found(data) else None

    @staticmethod
    def _can_be_told(about: AboutThing) -> frozenset[str]:
        return frozenset().union(*(TELLS[sort] for sort in about.hint.sorts)) - about.told.keys()


class MaterialContract(Described[str]):
    """What is usual of a material."""

    word = "material"

    def subject(self, about: str) -> str:
        return f"material {about}"

    def background(self, about: str) -> dict[str, str]:
        return {
            "material": about,
            "numbers": "density: kg per litre, as it is in use, with the air in it",
            "questions": _lines(OF_ITSELF, OF_A_MATERIAL),
        }

    def request(self, about: str) -> str:
        return """Say what is usual of this material, as it is used for things in a home. Go through these steps:

1. "found": "material" if it is one, also if it is something to eat, and "no material" otherwise. Then say "neither" to every \
question and leave the lists empty.
2. "quantities" and "truths": every number and every question above. Think of a piece as thick as a finger, or of a whole one if it is \
something to eat, that falls to the floor, is squeezed by a hand, lies in water or is held over a flame.
3. "colours": only if the material has a colour of its own, unlike plastic. "finishes": how its surface looks.

Before you answer, see that it fits together:
- What shatters when it falls is not something that a hand can squeeze or a finger can press in."""

    def schema(self, about: str) -> dict[str, typing.Any]:
        return _form(
            ("material", "no material"),
            quantities=_quantities(["density"]),
            truths=_truths(OF_A_MATERIAL),
            colours=_shares(Colour),
            finishes=_shares(Finish),
        )

    def read(self, about: str, data: typing.Any) -> _Reading | None:
        return material_from(about, data, "")[1] if self.is_found(data) else None


# Reading and checking answers --------------------------------------------------------------------------


CALLED_BEFORE = {
    "gives_way": "deformable", "conducts_heat": "conductive", "soaks_up_water": "absorbent", "burns": "flammable", "heat_resistant": "heatproof",
}  # fmt: skip
"""Names that answers have which were kept before the properties got shorter ones."""


def _sizes_with_names(said: typing.Any, tells: typing.Collection[str]) -> typing.Iterator[dict[str, typing.Any]]:
    """
    The numbers of an answer.  In files from before, ``width`` is the longer side and ``depth`` the shorter one, and the weight of a vessel is
    that of an empty one without saying so.  A width by itself could be either, so it is passed over.
    """
    said = [*_with_names(said)]
    names = {each["name"] for each in said}
    now = {"width": "length", "depth": "width"} if "depth" in names else {}
    for each in said:
        name = now.get(each["name"], each["name"])
        if name == "weight" and "weight" not in tells:
            name = "empty_weight"
            if name in names:
                continue
        if name != "width" or names & {"depth", "length"}:
            yield {**each, "name": name}


def _with_names(said: typing.Any) -> typing.Iterator[dict[str, typing.Any]]:
    """
    What was said of each property, without what makes no sense or varies.  Files from before have lists with the names in them instead.
    """
    if not isinstance(said, Mapping):
        yield from ({**each, "name": CALLED_BEFORE.get(each["name"], each["name"])} for each in said)
        return
    for name, each in said.items():
        if each["answer"] != "neither":
            yield {
                "name": CALLED_BEFORE.get(name, name),
                "value": {"yes": True, "no": False}[each["answer"]],
                "sure": each["sure"],
            }


class _Reading:
    """Turns the lists of an answer into what is usual, and collects what cannot be right, by the property that it is about."""

    def __init__(self, answer: Mapping[str, typing.Any], model: str, tells: typing.Collection[str]):
        self.model, self.tells = model, tells
        self.usual: dict[str, Usual] = {}
        self.problems: dict[str, str] = {}
        self._told: set[str] = set()
        try:
            for each in _sizes_with_names(answer["quantities"], tells):
                self.quantity(**each)
            for each in _with_names(answer["truths"]):
                self.truth(**each)
            for name, listed in {**LISTS, "finishes": "finish"}.items():
                self.words(listed, [(each["word"], each["share"]) for each in answer.get(name, ())])
        except (KeyError, TypeError, AttributeError, ValueError) as error:
            raise NoAnswer(f"The answer does not have the agreed form: {error!r}.") from error

    def said(self, name: str) -> Usual | None:
        return self.usual.get(name)

    def wrong(self, problem: str, *names: str) -> None:
        for name in names:
            self.problems.setdefault(name, problem)

    def _is_new(self, name: str) -> bool:
        if name not in self.tells:
            return False
        if name in self.usual or name in self.problems:
            self.wrong(f"The {name} is there twice.", name)
            return False
        return True

    def quantity(self, name: str, typical: float, low: float, high: float, sure: float) -> None:
        if not self._is_new(name):
            return
        smallest, largest = LIMITS[name]
        unit = QUANTITIES[name].UNIT
        if not low <= typical <= high:
            self.wrong(f"The {name} is typically {typical:g}, which is not between {low:g} and {high:g}.", name)
        elif low < smallest or high > largest:
            self.wrong(f"The {name} has to be between {smallest:g} and {largest:g} {unit}.", name)
        elif high > low * SPREAD_AT_MOST:
            self.wrong(f"A {name} from {low:g} to {high:g} {unit} says nothing.", name)
        elif not 0 < sure <= 1:
            self.wrong(f"How sure the {name} is has to be between 0 and 1.", name)
        else:
            self.put(name, value=float(typical), low=float(low), high=float(high), confidence=sure)

    def truth(self, name: str, value: bool, sure: float) -> None:
        if not self._is_new(name):
            return
        if not 0.5 <= sure <= 1:
            self.wrong(f"How sure {name} is has to be between 0.5 and 1.", name)
        else:
            self.put(name, value=bool(value), confidence=sure)

    def words(self, name: str, shares: list[tuple[str, float]]) -> None:
        if name not in self.tells or not shares:
            return
        together: dict[str, float] = {}
        for word, share in shares:
            word = str(typed(name, word.strip())) if name in WORDS else material_word(word)
            together[word] = together.get(word, 0.0) + share
        if any(share <= 0 for share in together.values()) or sum(together.values()) > 1.02:
            self.wrong(f"The shares for {name} have to be above 0 and add up to 1 at most.", name)
            return
        if name == "material" and any(not re.fullmatch(r"[a-z][a-z -]{1,30}", word) for word in together):
            self.wrong("Each material is one plain name in lower case.", name)
            return
        first = max(together, key=together.__getitem__)
        others = {word: share for word, share in together.items() if word != first}
        self.put(name, value=first, confidence=together[first], others=others)

    def put(self, name: str, *, confidence: float, **said: typing.Any) -> None:
        self.usual[name] = Usual(confidence=min(float(confidence), SURE_AT_MOST), said_by=self.model, **said)

    def fill_in(self, told: Mapping[str, Usual]) -> None:
        for name, usual in told.items():
            if name in self.tells and (name not in self.usual or usual.said_by is None):
                self.usual[name] = usual
                self._told.add(name)

    def good(self) -> dict[str, Usual]:
        """What is left without everything that cannot be right.  If the answer does not go with what others know, the answer is wrong."""
        return {name: usual for name, usual in self.usual.items() if name not in self.problems or name in self._told}


def check_thing(read: _Reading, sort: type[Thing], known: Mapping[str, Material]) -> None:
    """Holds what was said of a thing against each other."""
    size = {name: said.value for name in SIZES if (said := read.said(name))}
    if {"length", "width"} <= set(size) and size["width"] > size["length"]:
        read.wrong("The width is the shorter horizontal size, so it cannot be more than the length.", "length", "width")
    grip, opening = read.said("grip_width"), read.said("opening_width")
    if len(size) == 3 and grip and grip.value > max(size.values()):
        read.wrong("The grip_width cannot be more than the whole thing.", "grip_width")
    if "length" in size and opening and opening.value > size["length"] * 1.05:
        read.wrong("The opening_width cannot be more than the length.", "opening_width")
    made_of = read.said("material")
    solids = [known[word] for word in ({} if made_of is None else made_of.chances) if word in known]
    if len(size) == 3 and issubclass(sort, Item):  # for others, the height is not that of the thing itself
        box = size["length"] * size["width"] * size["height"] / 1e6
        own = "empty_weight" if issubclass(sort, Vessel) else "weight"
        weight, capacity = read.said(own), read.said("capacity")
        if capacity and capacity.value > box * 1000 * 1.05:
            read.wrong(
                f"It cannot hold {capacity.value:g} ml, since the box around it only has {box * 1000:.0f} ml.",
                "capacity",
                *SIZES,
            )
        if weight and weight.value < box * LIGHTEST:
            read.wrong(
                f"A weight of {weight.value:g} kg is too little for something of {box:.3g} litres.", own, *SIZES
            )
        dense = [said.high or said.value for each in solids if (said := each.usual("density")).value is not None]
        if weight and dense and len(solids) == len(made_of.chances) and weight.value > box * max(dense) * 1.1:
            read.wrong(
                f"With these sizes and materials it cannot weigh more than {box * max(dense):.2g} kg.", own, *SIZES
            )
    colour = read.said("colour")
    see_through = [
        each.usual("transparent").value is not False or each.usual("transparent").confidence < 0.95 for each in solids
    ]
    if colour and colour.value == Colour.CLEAR and solids and not any(see_through):
        read.wrong(f"Nothing made of {' or '.join(made_of.chances)} is clear.", "colour")


def check_material(read: _Reading) -> None:
    brittle, deformable, hard = read.said("brittle"), read.said("deformable"), read.said("hard")
    if brittle and deformable and brittle.value and deformable.value:
        read.wrong("What breaks when it falls does not give way to a grip.", "brittle", "deformable")
    if brittle and hard and brittle.value and not hard.value and brittle.confidence > 0.8 and hard.confidence > 0.8:
        read.wrong("What a finger can press in does not break when it falls.", "brittle", "hard")
    colour, transparent = read.said("colour"), read.said("transparent")
    if colour and transparent and colour.value == Colour.CLEAR and not transparent.value:
        read.wrong("What is clear is transparent.", "colour", "transparent")


# Names ------------------------------------------------------------------------------------------------


def class_name(name: str) -> str:
    """
    ``salt container`` as ``SaltContainer``.

    :raises PropertyError: if it cannot be a name.
    """
    words = [word for word in re.split(r"[\s_-]+", name.strip()) if word]
    made = "".join(word[0].upper() + word[1:] for word in words)
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]{1,49}", made):
        raise PropertyError(f"{name!r} cannot be the name of a kind of thing.")
    return made


def in_words(name: str) -> str:
    """``SaltContainer`` as ``salt container``."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name).lower()


def material_word(word: str) -> str:
    word = " ".join(word.lower().split())
    return SAME_MATERIAL.get(word, word)


def alike(name: str, options: typing.Iterable[str]) -> str | None:
    """A known name that differs so little that the other is most likely a slip."""
    by_plain = {plain(each): each for each in options}
    close = difflib.get_close_matches(plain(name), by_plain, n=1, cutoff=SPELLED_ALIKE)
    return by_plain[close[0]] if close else None


# What an answer is made into ----------------------------------------------------------------------------


def thing_from(
    name: str, answer: Mapping[str, typing.Any], model: str, known: Mapping[str, Material], told: Mapping[str, Usual] | None = None
) -> tuple[type[Thing], _Reading]:
    """
    The kind that an answer describes, without what cannot be right.

    :param told: what other systems know of it.  It fills what the answer leaves out, and what a person wrote down counts more than the answer.
    :raises NoAnswer: if the answer does not have the agreed form.
    """
    sort = GENERAL_KINDS.get(answer.get("sort"))
    if sort is None:
        raise NoAnswer(f"The answer does not say what sort of thing {name} is.")
    read = _Reading(answer, model, TELLS[sort])
    read.fill_in(told or {})
    check_thing(read, sort, known)
    about = f"{in_words(name).capitalize()}, as {model} describes it."
    return make_kind(name, sort, read.good(), about, sort_said_by=model), read


def material_from(word: str, answer: Mapping[str, typing.Any], model: str) -> tuple[Material, _Reading]:
    """
    :raises NoAnswer: if the answer does not have the agreed form.
    """
    read = _Reading(answer, model, ("density", "colour", "finish", *OF_A_MATERIAL))
    check_material(read)
    return SuggestedMaterial(word, read.good()), read


__all__ = [
    "GENERAL_KINDS", "WORTH_ASKING", "AboutThing", "Asking", "Hint", "MaterialContract", "ThingContract", "alike", "class_name", "in_words",
    "material_from", "material_word", "thing_from",
]  # fmt: skip
