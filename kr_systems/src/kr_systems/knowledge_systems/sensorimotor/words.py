"""The words that phases and events are described in, and where a statement is from."""

from __future__ import annotations

import enum
import math
import typing
from dataclasses import dataclass

from krrood.exceptions import DataclassException

from kr_systems import KnowledgeError, NotDescribed

FLANAGAN_2006 = "Flanagan, Bowman and Johansson 2006"
JOHANSSON_2009 = "Johansson and Flanagan 2009"
OURS = "ours"
"""What neither paper says.  Whatever a language model said has the name of the model instead."""


class SensorimotorError(KnowledgeError):
    """Something is wrong with what somebody asked or said."""


class NoSuchAction(SensorimotorError, NotDescribed):
    """There are no phases for an action, and the text says why."""


class Role(enum.StrEnum):
    """What something is in an action."""

    HAND = "hand"
    OBJECT = "object"
    """What the action is about."""
    SUPPORT = "support"
    """What a thing rests on."""
    OTHER_SUPPORT = "other support"
    """What it is put on in the end, in an action that takes it from one support to another.  No model is asked about it, since such an action is joined from others."""
    TOOL = "tool"
    """What is held to do something to the object."""
    GOAL = "goal"
    """What the held thing is brought to, if it is not put down on it."""
    CONTENTS = "contents"
    """What is in the object and runs out of it.  Ours: the papers have only solid things."""


@dataclass(kw_only=True)
class CannotTakePart(SensorimotorError, DataclassException):
    """Somebody named a thing for a part that it cannot play, by what the digital twin says that it is."""

    action: str
    """What was to be done."""
    role: Role
    """The part."""
    is_a: str
    """What the thing is."""

    def error_message(self) -> str:
        return f"The {self.role} of {self.action!r} cannot be a {self.is_a}."

    def suggest_correction(self) -> str:
        return f"Name another thing as the {self.role}, or correct what the digital twin says of this one."


@dataclass(kw_only=True)
class NoSuchProperty(SensorimotorError, DataclassException):
    """Somebody asked about a property that no prediction rests on, which would otherwise look as if nothing was known of it."""

    name: str

    def error_message(self) -> str:
        return f"There is no property {self.name!r}."

    def suggest_correction(self) -> str:
        return f"Use one of these: {', '.join(Property)}."


@dataclass(kw_only=True)
class ImpossibleValue(SensorimotorError, DataclassException):
    """Somebody gave a value for a property that no thing can have."""

    property: str
    value: typing.Any

    def error_message(self) -> str:
        return f"The {self.property} cannot be {self.value!r}."

    def suggest_correction(self) -> str:
        return "Give a number in SI units, such as 0.3 for a weight of 300 g, and a fill level from 0 to 1."


class Sense(enum.StrEnum):
    TOUCH = "touch"
    SIGHT = "sight"
    SOUND = "sound"


class Force(enum.StrEnum):
    GRIP = "grip"
    """What the fingers press with, across the surface."""
    LOAD = "load"
    """What pulls along the surface, such as the weight when something is lifted."""


class Change(enum.StrEnum):
    """What a force does during a phase, or at the event that ends it."""

    NONE = "none"
    """There is no such force."""
    STARTS = "starts"
    RISES = "rises"
    FOLLOWS_LOAD = "follows the load"
    STAYS = "stays the same"
    FALLS = "falls"
    REACHES_WEIGHT = "reaches the weight"
    PASSES_TO_OTHER = "passes to what is touched"
    ENDS = "ends"


class Way(enum.StrEnum):
    """How something moves in a phase."""

    TOWARDS = "towards"
    AWAY = "away from"
    UP = "up"
    DOWN = "down"
    ALONG = "along"
    AROUND = "around"
    TILTS = "tilts"
    OPENS = "opens"
    CLOSES = "closes"
    PRESSES = "presses"
    PULLS = "pulls"
    STAYS = "stays where it is"


class Relation(enum.StrEnum):
    """What a condition says of one or two things."""

    HOLDS = "holds"
    TOUCHES = "touches"
    IS_FREE_OF = "does not touch"
    RESTS_ON = "rests on"
    IS_IN = "is in"
    IS_ABOVE = "is above"
    IS = "is"
    """A state of the first thing alone, which is said in words, such as open or upright."""


class Property(enum.StrEnum):
    """What a prediction can rest on, and what an event can tell of a thing."""

    WEIGHT = "weight"
    FRICTION = "friction"
    SHAPE = "shape"
    POSITION = "position"
    FILL_LEVEL = "fill level"
    STIFFNESS = "stiffness"

    def can_be(self, value: typing.Any) -> bool:
        """Whether a value is a number in SI units that a thing can have."""
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
            return False
        match self:
            case Property.POSITION:
                return True
            case Property.FILL_LEVEL:
                return 0 <= value <= 1
            case _:
                return value > 0


def property_called(name: str) -> Property:
    """:raises NoSuchProperty: if there is none of that name."""
    if name not in {*Property}:
        raise NoSuchProperty(name=name)
    return Property(name)


class Source(enum.StrEnum):
    """Where a prediction of a property comes from.  Earlier times, the kind and cues are named in the paper of 2009."""

    WORLD = "the digital twin"
    """What the world says of the thing itself.  Ours, and it comes before all others."""
    THIS_THING = "earlier times with this thing"
    ITS_KIND = "what was learned of its kind"
    CUE = "a cue"
    """What somebody can tell without touching it, such as what a thing of that size usually weighs."""
    NOTHING = "nothing"


class Outcome(enum.StrEnum):
    """What comparing a predicted event with what really happened gave."""

    NOT_YET = "not yet"
    AS_PREDICTED = "as predicted"
    MISSING = "missing"
    TOO_EARLY = "too early"
    TOO_LATE = "too late"
    BEFORE_ITS_TURN = "before its turn"
    """It happened although an event that comes before it had not."""
    NOT_SAID = "nobody said"
    """The action went on without anybody saying whether it came: it is a goal state, or nobody looked at the things that it is about."""
    UNWANTED = "unwanted"
    """A disturbance, such as a slip, that did happen."""
