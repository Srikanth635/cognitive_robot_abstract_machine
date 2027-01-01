"""
From a word to the frame that it means.  Whoever speaks says fridge, refrigerator or icebox, and the red cup is a cup.
A word is looked up in this order, and the first that succeeds counts, since each is less certain than the one before:

1. a frame of that name,
2. another word for one, as listed in ``words.json``,
3. a frame with attributes, such as a clean plate or a glass of water,
4. a name that is nearly spelled the same,
5. a frame that somebody can describe, such as a language model,
6. a more general frame that the name itself mentions: a fish knife is a knife.

What was not found by its own name is noted down, so that everybody can see what was taken for what.
"""

from __future__ import annotations

import dataclasses
import re
import typing
from collections.abc import Iterable
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.designators import Having
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item, Substance
from kr_systems.knowledge_systems.frames.frame_classes.naming import class_name
from kr_systems.knowledge_systems.frames.knowledge.words import household_words

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase

BY_NAME, ANOTHER_WORD, WITH_ATTRIBUTES = "by its name", "another word for it", "with attributes"
MISSPELLED, SORT_OF, STANDS_FOR, TOLD = (
    "nearly the same spelling",
    "a sort of it, by its name",
    "it stands for that here",
    "somebody was asked",
)
CONFIDENCE = {
    BY_NAME: 1.0,
    ANOTHER_WORD: 0.95,
    WITH_ATTRIBUTES: 0.95,
    MISSPELLED: 0.6,
    SORT_OF: 0.7,
    STANDS_FOR: 0.8,
    TOLD: 0.8,
}
"""How sure it is that the frame is the right one, by how it was found.  Hand-written estimates."""

HOW_MANY = "how_many"
"""Said of several things at once: two glasses."""
FILLED_WITH = "filled_with"
"""Said of what a substance is in: a glass of water."""
NUMBERS = {
    word: float(number)
    for number, word in enumerate(
        ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"), start=1
    )
}

SHORTEST, LONG = 5, 9
"""Shorter words are too easily taken for one another: pan and pen."""


@dataclass(frozen=True, kw_only=True)
class Found:
    """What a word was taken for."""

    word: str
    frame: str
    how: str = BY_NAME
    having: Having = ()
    """What else the word says about the thing."""

    @property
    def confidence(self) -> float:
        return CONFIDENCE[self.how]

    def __str__(self) -> str:
        with_what = f" with {', '.join(f'{slot} = {value}' for slot, value in self.having)}" if self.having else ""
        return f"{self.word} is taken for {self.frame}{with_what} ({self.confidence:.2f}: {self.how})"


def words_in(name: str) -> list[str]:
    """RedCup: Red, Cup."""
    return re.findall(r"[A-Z][a-z0-9]*|[a-z0-9]+", name)


def singular(word: str) -> str:
    """Cups: Cup, Knives: Knife, Glasses: Glass, Berries: Berry."""
    for ending, instead in (
        ("nives", "nife"), ("helves", "helf"), ("oaves", "oaf"), ("ies", "y"), ("sses", "ss"), ("shes", "sh"),
        ("ches", "ch"), ("xes", "x"), ("toes", "to"),
    ):  # fmt: skip
        if word.endswith(ending) and word.lower() not in ("cookies", "brownies"):
            return word.removesuffix(ending) + instead
    return word.removesuffix("s") if not word.endswith(("ss", "us", "is")) else word


@dataclass(kw_only=True)
class Wording:
    knowledge: KnowledgeBase
    noted: dict[str, Found] = field(default_factory=dict)
    """Every word that was not the name of a frame, and what it was taken for."""

    _told: dict[str, str | None] = field(default_factory=dict)

    def start_over(self) -> None:
        self.noted = {}

    # Things ----------------------------------------------------------------------------

    def thing(self, word: str) -> Found:
        """The frame for a word, or the word itself if somebody has to describe it first."""
        found = self._thing(class_name(word))
        if not self._is_known(found.frame) and (name := self._meant(found.frame, self._names())):
            found = dataclasses.replace(found, frame=name, how=TOLD)
        if found.how != BY_NAME:
            self._note(found)
        return found

    def _thing(self, word: str) -> Found:
        *first, last = words_in(word) or [word]
        for name in dict.fromkeys((word, "".join([*first, singular(last)]))):
            if self._is_known(name):
                return Found(word=word, frame=name)
            if name in household_words()["things"]:
                return Found(word=word, frame=household_words()["things"][name], how=ANOTHER_WORD)
        one = "".join([*first, singular(last)])
        return (
            self._filled(word)
            or self._described(word)
            or self._misspelled(word)
            or self._misspelled(one)
            or Found(word=word, frame=one)
        )

    def _misspelled(self, word: str) -> Found | None:
        """Before anybody describes it, since a model would gladly describe a Refridgerator as something new."""
        others = household_words()["things"]
        name = misspelled(word, [*self._names(), *others])
        return Found(word=word, frame=others.get(name, name), how=MISSPELLED) if name else None

    def _meant(self, word: str, names: Iterable[str]) -> str | None:
        """What somebody says that a word is only another name for.  It is asked once for each word."""
        if word not in self._told:
            name = self.knowledge.adviser.meaning_of(word, tuple(names))
            self._told[word] = name if name != word else None
            if self._told[word]:
                self.knowledge.aliases[word] = name  # for good, so that nobody has to be asked again
        return self._told[word]

    def _described(self, word: str) -> Found | None:
        """RedCup is a cup that is red."""
        first, *rest = words_in(word)
        attributes = household_words()["attributes"] | {n: [HOW_MANY, count] for n, count in NUMBERS.items()}
        for length in (1, 2):  # the bathroom floor, and that of the living room
            if "".join(words_in(word)[:length]) in household_words()["rooms"] and rest[length - 1 :]:
                inner = self._thing("".join(rest[length - 1 :]))
                return (
                    dataclasses.replace(inner, word=word, how=WITH_ATTRIBUTES) if self._is_known(inner.frame) else None
                )
        if not rest or first.lower() not in attributes:
            return None
        inner, said = self._thing("".join(rest)), attributes[first.lower()]
        is_counted = first.lower() in NUMBERS
        if not is_counted and inner.how == BY_NAME and not self._is_known(inner.frame):
            return None  # a hot dog is a frame of its own, or somebody has to say what a cold frame is
        having = (tuple(said),) if said else ()
        return Found(word=word, frame=inner.frame, how=WITH_ATTRIBUTES, having=(*having, *inner.having))

    def _filled(self, word: str) -> Found | None:
        """GlassOfWater is a glass with water in it, and a PieceOfCake is cake."""
        vessel, of, content = word.partition("Of")
        if len(words_in(vessel)) > 1 and words_in(vessel)[0].lower() in household_words()["attributes"]:
            return None  # a warm slice of bread is a slice of bread first, and warm
        content = content.removeprefix("The")
        if not of or not vessel or not content[:1].isupper():
            return None
        inside = self._thing(content)
        if singular(vessel) in household_words()["portions"]:
            return Found(word=word, frame=inside.frame, how=WITH_ATTRIBUTES, having=inside.having)
        outside = self._thing(vessel)
        if not self._can_be(outside.frame, self.knowledge.kind("Vessel")):
            return dataclasses.replace(outside, word=word, how=SORT_OF)  # the leg of a table is not filled with it
        return Found(
            word=word, frame=outside.frame, how=WITH_ATTRIBUTES, having=(*outside.having, (FILLED_WITH, inside.frame))
        )

    def nearest(self, word: str, parent: type[Entity]) -> Found | None:
        """The frame to use for something that nobody could describe, as long as it can be a ``parent``."""
        parts = words_in(word)
        for start in range(len(parts)):
            general = self._thing("".join(parts[start:]))
            if self._is_known(general.frame) and self._can_be(general.frame, parent):
                return Found(word=word, frame=general.frame, how=SORT_OF, having=general.having)
        return None

    def container_of(self, substance: str, parent: type[Entity] = Item) -> str:
        """What one takes hold of to get at a substance: for milk a milk carton, or else any carton."""
        kept_in = self.knowledge.slots(self.knowledge.kind(substance))["kept_in"].typical
        vessel = class_name(kept_in) if kept_in else "Vessel"
        for name in (f"{substance}{vessel}", vessel):
            found = self._thing(name)
            if self._is_known(found.frame) and self._can_be(found.frame, parent):
                return found.frame
        return "Vessel"

    def substance(self, *, category: str | None) -> str | None:
        """The frame for what a thing was called if that is no thing, but what is in it: milk for a carton that is called Milk."""
        if not category:
            return None
        name = self.knowledge.canonical(category)
        self.get_to_know(name)
        return name if self._is_known(name) and self.knowledge.is_kind_of(name, Substance.__name__) else None

    def inside(self, *, substance: str, categories: Iterable[str]) -> Having:
        """
        What tells the thing that a substance is in from others of its kind, if one is there that was named after it.

        :param categories: what the things that are there are called.
        """
        inside = (self.substance(category=each) for each in categories)
        is_there = any(each and self.knowledge.is_kind_of(each, substance) for each in inside)
        return ((FILLED_WITH, substance),) if is_there else ()

    # Actions ---------------------------------------------------------------------------

    def action(self, word: str, target: str | None = None) -> str:
        """The name of the action that a verb means when it is done to such a target."""
        name = word
        if not self._is_known_action(name):
            name = household_words()["actions"].get(name, name)
        for kind, special in household_words()["by_target"].get(name, ()):
            if (
                target
                and self.knowledge.knows(target)
                and self.knowledge.knows(kind)
                and self.knowledge.is_kind_of(target, kind)
            ):
                name = special
                break
        if not self._is_known_action(name):
            name = misspelled(name, self._action_names()) or self._meant(name, self._action_names()) or name
        if name != word:
            how = ANOTHER_WORD if word in household_words()["actions"] or self._is_known_action(word) else MISSPELLED
            how = ANOTHER_WORD if word in household_words()["by_target"] else how
            self._note(Found(word=word, frame=name, how=how))
        return name

    # Helpers ---------------------------------------------------------------------------

    def get_to_know(self, name: str) -> None:
        """Have it described now if that takes no asking, so that it can be told what sort of thing it is."""
        above = name
        while not self.knowledge.knows(above):
            if (above := self.knowledge.describer.parent_of(above)) is None:
                return
        self.knowledge.kind_or_new(name, self.knowledge.kind(above))

    def get_to_know_all(self, found: Found) -> None:
        """The frame, and those that its attributes refer to, such as the water in a glass of water."""
        for name in (found.frame, *(value for _, value in found.having if isinstance(value, str))):
            self.get_to_know(name)

    def took(self, word: str, frame: str) -> None:
        """Somebody else had a reason to take a word for a frame, such as milk for the carton that it is in."""
        self._note(Found(word=word, frame=frame, how=STANDS_FOR))

    def _note(self, found: Found) -> None:
        self.noted[found.word] = found

    def _names(self) -> Iterable[str]:
        return dict.fromkeys([*(kind.__name__ for kind in self.knowledge.kinds), *self.knowledge.describer.kind_names])

    def _action_names(self) -> Iterable[str]:
        known = (action.__name__ for action in self.knowledge.actions)
        return dict.fromkeys([*known, *self.knowledge.describer.written_actions])

    def _is_known(self, name: str) -> bool:
        return self.knowledge.knows(name) or name in self.knowledge.describer.kind_names

    def _is_known_action(self, name: str) -> bool:
        return self.knowledge.knows_action(name) or name in self.knowledge.describer.written_actions

    def _can_be(self, name: str, parent: type[Entity]) -> bool:
        while not self.knowledge.knows(name):
            if (above := self.knowledge.describer.parent_of(name)) is None:
                return False
            name = above
        return issubclass(self.knowledge.kind(name), parent)


def misspelled(word: str, options: Iterable[str]) -> str | None:
    """The name that somebody most likely wanted to write, if only one name is a slip away."""
    if len(word) < SHORTEST or word in household_words()["no_slips"]:
        return None
    near = [name for name in dict.fromkeys(options) if name[0] == word[0] and _is_a_slip(word, name)]
    return near[0] if len(near) == 1 else None


def _is_a_slip(word: str, name: str) -> bool:
    """
    Whether one letter is missing, too many or swapped with the next one.  Another letter in its place only counts in a
    long word, since heaping is not heating.
    """
    short, long = sorted((word, name), key=len)
    first = next((i for i, (a, b) in enumerate(zip(short, long)) if a != b), len(short))
    if len(long) - len(short) == 1:
        return short[first:] == long[first + 1 :] and first < len(short)  # a cup and cups are no slip
    if len(long) != len(short) or short == long:
        return False
    is_swapped = short[first : first + 2] == long[first : first + 2][::-1] and short[first + 2 :] == long[first + 2 :]
    return is_swapped or len(word) >= LONG and short[first + 1 :] == long[first + 1 :]
