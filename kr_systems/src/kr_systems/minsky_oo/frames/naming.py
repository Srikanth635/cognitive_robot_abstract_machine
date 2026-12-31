"""
How frames and slots are spelled, so that the same word gives the same frame whoever says it: a camera, a map, a
person or a language model.
"""

from __future__ import annotations

import re

CAMEL_CASE = re.compile(r"[A-Z][A-Za-z0-9]*")
SNAKE_CASE = re.compile(r"[a-z][a-z0-9_]*")

AUXILIARIES = ("is", "are", "was", "has", "been", "being", "currently", "already", "still", "now")
"""Words in the name of a yes-or-no slot that say nothing."""
OPPOSITES = {
    "closed": "open", "shut": "open", "dirty": "clean", "unclean": "clean", "whole": "broken", "intact": "broken",
    "unused": "used", "absent": "present", "missing": "present", "blunt": "sharp", "dull": "sharp",
}  # fmt: skip
"""Pairs of words of which one is the other's no.  A frame needs only the second."""


def class_name(words: str) -> str:
    """``milk_carton``, ``milk carton`` and ``MILK-CARTON`` are MilkCarton.  What is spelled like a class stays."""
    if CAMEL_CASE.fullmatch(words) and not (len(words) > 3 and words.isupper()):
        return words
    parts = [part for part in re.split(r"[^A-Za-z0-9]+", words) if part]
    return "".join(part.capitalize() if part.isupper() else part[0].upper() + part[1:] for part in parts)


def snake_case(name: str) -> str:
    """The way slots are written: ScrewCap is screw_cap."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def is_a_sort_of(name: str, general: str) -> bool:
    """Whether a name says that it is one: a MilkCarton is a sort of Carton, but a CartonOpener is not."""
    words, last = (re.findall(r"[A-Z][a-z0-9]*", each) for each in (name, general))
    return len(words) > len(last) > 0 and words[-len(last) :] == last


def root(slot: str) -> tuple[str, bool]:
    """
    What a yes-or-no slot is about, and whether yes means that or its opposite: ``is_opened`` is ``open`` and
    ``closed`` is the opposite of it.
    """
    words = [word for word in slot.lower().split("_") if word not in AUXILIARIES] or [slot]
    is_so = "not" not in words
    word = "_".join(word for word in words if word != "not") or slot
    if word in OPPOSITES:
        return OPPOSITES[word], not is_so
    return word, is_so


def is_same_property(one: str, other: str) -> bool:
    """Whether two yes-or-no slots answer the same question, be it with yes and no the other way round."""
    first, second = root(one)[0], root(other)[0]
    if first == second:
        return True
    if any(slot.startswith("has_") and not slot.endswith("ed") for slot in (one, other)):
        return False  # a banana that has a peel is not peeled
    return any(a in (f"{b}ed", f"{b}d") for a, b in ((first, second), (second, first)))
