"""
Every number that is a matter of judgement, in one place.  A knowledge base has one :class:`Settings`, and
everybody who works with it reads them from there.  What is a law of nature or belongs to a frame is not in here.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path

from kr_systems.knowledge_systems.frames.boundary.files import read_json
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import FileError
from kr_systems.knowledge_systems.frames.frame_classes.records import unpack


@dataclass(frozen=True, kw_only=True)
class Learning:
    """How evidence shifts what is typical."""

    prior_weight: float = 2.0
    """How many real observations a fully confident default is worth."""
    tolerance: float = 0.2
    """Relative distance within which two numbers count as agreeing."""
    sure_of_a_person: float = 0.99
    """How sure one is of what a person said."""
    seen_beyond: int = 2
    """How often something has to be seen beyond the usual range for the range to take it in."""
    far_off: float = 2.5
    """How many times more or less than usual something may be before one wonders whether it is that at all.  Once is an exception."""
    trusted_after: int = 3
    """How often a generated frame has to fit before it is no longer provisional."""
    most_seen: int = 100
    """How many observations are kept per slot, room and source.  The oldest are forgotten first."""
    most_happenings: int = 300
    """How many happenings are remembered."""


@dataclass(frozen=True, kw_only=True)
class Recognising:
    """What a thing is, going by its looks."""

    good: float = 0.08
    """A frame this close is taken without looking at others."""
    normal: dict[str, float] = field(default_factory=lambda: {"weight": 0.55})
    """Deviation that is normal variation, where it is not ``usually_normal``.  Vessels may be full."""
    usually_normal: float = 0.2
    excusable: dict[str, float] = field(default_factory=lambda: {"weight": 0.75})
    """The same for a single difference that can be excused, if it is the only one."""
    usually_excusable: float = 0.35
    sure_of_name: float = 0.7
    """Below this, what the camera calls a thing is checked against its looks."""
    word: float = 0.5
    """How much it counts if something looks otherwise than such things always do, as a red carton of milk does."""
    always: float = 0.8
    """How usual a look must be for another one to be a difference that needs an excuse."""
    for_the_purpose: float = 0.05
    """How much closer a frame counts that is of use for what is to be done."""
    unlike: float = 0.25
    """How much it counts against a substitute that something else that is known of both is different."""
    near: float = 0.9
    """How far apart two frames may be for one to be tried instead of the other."""
    neighbours: int = 3
    """How many such frames are shown for one."""

    def normal_for(self, slot: str) -> float:
        """The deviation of this slot that is normal variation."""
        return self.normal.get(slot, self.usually_normal)


@dataclass(frozen=True, kw_only=True)
class Excusing:
    """Why something is taken for what it is not quite like."""

    always_has_one: float = 0.85
    """How usual a part must be for it to be odd that it is missing."""
    broken_if_missing: float = 0.5
    broken_if_damaged: float = 0.9
    toy_at_most: float = 0.65
    """How large a toy is, as a part of the real thing."""
    toy_alike: float = 1.25
    """How much its proportions may be different."""
    sure_of_toy: float = 0.7


@dataclass(frozen=True, kw_only=True)
class Borrowing:
    """Taking the defaults for something new from what looks like it."""

    trust: float = 0.5
    """How much of the confidence is kept."""
    max_distance: float = 0.35
    mismatch: float = 0.2
    """What a yes-or-no feature that differs adds to the distance."""


@dataclass(frozen=True, kw_only=True)
class Family:
    """Moving a kind to another parent, once enough of it was seen."""

    enough: int = 3
    handle: float = 0.2
    """What a handle that one has and the other has not adds to the distance."""
    close: float = 0.35
    clearly: float = 0.6
    """The new parent must be closer than this share of the distance to the old one."""


@dataclass(frozen=True, kw_only=True)
class Rooms:
    good: float = 0.1
    acceptable: float = 0.5
    unexpected: float = 0.3
    """How much a surface counts against a sort of room that usually has none."""
    matters: float = 0.3
    clearly: float = 0.3
    """How far ahead of the next sort of room it must be for anything to be learned from it."""


@dataclass(frozen=True, kw_only=True)
class Situations:
    good: float = 0.1
    acceptable: float = 0.4
    certain: float = 0.7
    """How well one must fit for anything to be learned from it."""
    matters: float = 0.3
    """What a terminal must weigh for it to count as a difference."""
    excusable: float = 0.7
    known_next: float = 0.4
    """How sure one must be of what comes next to say so."""
    at_once: int = 3
    """How many of them can be told apart in one room at the same time."""
    usual_place: float = 0.5
    """A thing is out of place if it is usually kept elsewhere, with at least this confidence."""


@dataclass(frozen=True, kw_only=True)
class Adapting:
    """Making a frame out of what was seen several times and fits none."""

    times: int = 3
    most_named: int = 2
    """How many of its terminals are in the name of a new frame."""
    at_first: float = 0.7
    """How sure one is of a new terminal."""
    enough: float = 0.5
    """What the signs that two rooms share must weigh."""
    most: float = 0.6
    """Which share of all signs that must be."""


@dataclass(frozen=True, kw_only=True)
class Stories:
    good: float = 0.1
    matters: float = 0.3
    """What a stage must weigh for it to count as a difference that nobody saw it."""
    times: int = 3
    longest: int = 6
    nobody_saw: float = 0.5
    """How much it counts that a stage was not seen, since nobody may have looked."""


@dataclass(frozen=True, kw_only=True)
class Caring:
    """Merging and splitting frames."""

    enough: int = 3
    """How often each of two cases must have been seen."""
    apart: float = 1.4
    """How much larger the smallest of the one case must be than the largest of the other."""
    together: float = 1.25
    """How much the largest and the smallest of the same case may differ."""


@dataclass(frozen=True, kw_only=True)
class Asking:
    """When a person is asked."""

    patience: int = 3
    """How often something else must be seen than what the person said."""
    enough: int = 4
    """How many readings of something critical there must be before their disagreement counts."""


@dataclass(frozen=True, kw_only=True)
class Believing:
    """How sure one is of what was not seen, or not seen well."""

    unseen: float = 0.5
    """That a thing is as a frame says, if nothing is known of it."""
    well_seen: float = 0.8
    """Below this, an action that rests on an observation says so."""
    well_enough: float = 0.5
    """How sure one must be of a thing to take it as what is meant, when there are others."""
    if_unknown: float = 0.5
    """The chance that a condition holds that nobody can check."""


@dataclass(frozen=True, kw_only=True)
class Trusting:
    """Checking what a language model says."""

    at_most: float = 0.6
    """How sure one is of something plausible, however sure the model says it is."""
    far: float = 4.0
    """How many times more than its relatives a thing may have, or less, before that is odd."""
    far_in_size: float = 2.5
    """The same for how large it is, and for how much it weighs for its size, if there are enough relatives."""
    rather_far: float = 2.0
    """Beyond this it is only doubtful.  It is also how far its proportions may be from those of anything else of its form."""
    odd_word: float = 0.03
    """How rarely its relatives have such a word, for example a place, before that is odd."""
    doubtful_word: float = 0.08
    """Below this it is only doubtful."""
    family: int = 3
    """How many relatives there must be for a yes or no to be odd, or for a size to be compared closely."""
    large_family: int = 8
    """How many of a family have to say nothing of a slot for that to mean something."""
    unanimous: float = 0.8
    """How sure they must be of it."""
    careless: float = 0.35
    """How likely something has to be that does harm if it is wrong, such as that a cup does not break."""
    alike: float = 1.6
    """How many times larger one of two answers to the same question may be."""
    enough: float = 2.0
    """What observations must weigh to confirm or dispute something."""


@dataclass(frozen=True, kw_only=True)
class Picturing:
    """How much the picture of an input shows."""

    most_runners_up: int = 3
    """How many other explanations a picture shows."""


@dataclass(frozen=True, kw_only=True)
class Settings:
    learning: Learning = field(default_factory=Learning)
    recognising: Recognising = field(default_factory=Recognising)
    excusing: Excusing = field(default_factory=Excusing)
    borrowing: Borrowing = field(default_factory=Borrowing)
    family: Family = field(default_factory=Family)
    rooms: Rooms = field(default_factory=Rooms)
    situations: Situations = field(default_factory=Situations)
    adapting: Adapting = field(default_factory=Adapting)
    stories: Stories = field(default_factory=Stories)
    caring: Caring = field(default_factory=Caring)
    asking: Asking = field(default_factory=Asking)
    believing: Believing = field(default_factory=Believing)
    trusting: Trusting = field(default_factory=Trusting)
    picturing: Picturing = field(default_factory=Picturing)

    @classmethod
    def load(cls, path: Path) -> Settings:
        """
        From a JSON file that gives only what is to be different, such as ``{"learning": {"trusted_after": 5}}``.

        :raises FileError: if the file is damaged, or has something in it that is no setting.
        """
        data, given = read_json(path), {}
        groups = {f.name: f.default_factory for f in dataclasses.fields(cls)}
        if not isinstance(data, dict):
            raise FileError(f"{path} has to hold an object with groups of settings.")
        for name, values in data.items():
            if name not in groups or not isinstance(values, dict):
                raise FileError(f"{path}: {name} is no group of settings. There are {', '.join(groups)}.")
            group = groups[name]
            for key, value in values.items():
                if problem := _problem(group, key, value):
                    raise FileError(f"{path}: {name}.{key} {problem}")
            given[name] = dataclasses.replace(
                group(), **{key: _unpacked(group, key, value) for key, value in values.items()}
            )
        return cls(**given)


def _problem(group: type, name: str, value: typing.Any) -> str | None:
    """What is wrong with one setting, or None."""
    current = getattr(group(), name, None)
    if name not in {f.name for f in dataclasses.fields(group)}:
        return f"is no setting. There are {', '.join(f.name for f in dataclasses.fields(group))}."
    numbers = value.values() if isinstance(current, dict) and isinstance(value, dict) else [value]
    if isinstance(current, dict) and not isinstance(value, dict):
        return "has to be an object with numbers."
    if any(isinstance(n, bool) or not isinstance(n, int | float) or n < 0 for n in numbers):
        return "has to be a number that is not negative."
    if isinstance(current, int) and not isinstance(value, int):
        return "has to be a whole number."
    return None


def _unpacked(group: type, name: str, value: typing.Any) -> typing.Any:
    return unpack(typing.get_type_hints(group)[name], value)
