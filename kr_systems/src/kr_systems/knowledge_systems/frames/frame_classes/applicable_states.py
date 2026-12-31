"""
Which states apply to a thing, as small classes that are added to its kind, like ``HasDoors`` in the semantic digital twin:
``class Apple(Item, HasCutState, HasPeeledState)``.  An apple is peeled or not, and for a mug that is no question.

They say how such a thing is described, and nothing about what somebody can do with it.  Whether this robot can open that jar is not for a
frame to say.  Each class is called like its state: ``HasOpenState`` brings the slot ``open``.

States that anything can be in, such as being held, hot, wet, covered or broken, have no such class.  Something can get into a state that
nobody expected of it.  The state then turns out to apply, see ``KnowledgeBase.learn_applicable_state``.
"""

from __future__ import annotations

import inspect
import typing


class HasState:
    """A state applies to some things only.  Subclasses are found by themselves."""

    __slots__ = ()

    states: typing.ClassVar[tuple[str, ...]] = ()
    """The slots for what only such things are or are not."""
    advice: typing.ClassVar[tuple[str, ...]] = ()
    """Slots that say how they are best brought into that state.  Only such things have them, and nothing that is done changes them."""
    unless: typing.ClassVar[str] = ""
    """If this is usually true of a thing, the state does not apply to it, although it does to the rest of its family."""


class HasOpenState(HasState):
    """It is open or closed."""

    __slots__ = ()
    states = ("open",)


class HasSwitchedOnState(HasState):
    """It is switched on or off."""

    __slots__ = ()
    states = ("switched_on",)


class HasLoadedState(HasState):
    """It is loaded with things or not, as a dishwasher is."""

    __slots__ = ()
    states = ("loaded",)


class HasMadeState(HasState):
    """It is made or not, as a bed is."""

    __slots__ = ()
    states = ("made",)


class HasCutState(HasState):
    """It is whole or cut into pieces."""

    __slots__ = ()
    states = ("cut",)


class HasPeeledState(HasState):
    """It still has its skin or shell, or is peeled."""

    __slots__ = ()
    states = ("peeled",)


class HasGratedState(HasState):
    """It is whole or grated into shreds."""

    __slots__ = ()
    states = ("grated",)


class HasCrackedState(HasState):
    """Its shell is whole, or cracked to get at the inside."""

    __slots__ = ()
    states = ("cracked",)


class HasSqueezedState(HasState):
    """The liquid in it is pressed out or not."""

    __slots__ = ()
    states = ("squeezed",)


class HasCookedState(HasState):
    """It is raw, or boiled, fried or baked."""

    __slots__ = ()
    states = ("cooked",)


class HasToastedState(HasState):
    """It is browned in a toaster or not."""

    __slots__ = ()
    states = ("toasted",)


class HasReadyState(HasState):
    """It is made, brewed or put together and ready to be eaten or drunk, or not yet."""

    __slots__ = ()
    states = ("ready",)


class HasSpreadState(HasState):
    """Something soft is spread on it or not."""

    __slots__ = ()
    states = ("spread",)


class HasWashedState(HasState):
    """It is washed with water and used again, so it is washed or not."""

    __slots__ = ()
    states = ("washed",)
    advice = ("washing_care",)
    unless = "single_use"


class HasFoldedState(HasState):
    """It is folded, and stays so, or not."""

    __slots__ = ()
    states = ("folded",)


class HasSmoothState(HasState):
    """It is creased, or smooth after ironing."""

    __slots__ = ()
    states = ("smooth",)


class HasStackedState(HasState):
    """It stands or lies in a stack of its like or not."""

    __slots__ = ()
    states = ("stacked",)


class HasShakenState(HasState):
    """It is shaken, to mix, loosen or get out what is in it, or not."""

    __slots__ = ()
    states = ("shaken",)


class HasSortedState(HasState):
    """There are many, and they are in order or not."""

    __slots__ = ()
    states = ("sorted",)


class HasWateredState(HasState):
    """It grows, or stays fresh, with water, and has been given some or not."""

    __slots__ = ()
    states = ("watered",)


class HasWornState(HasState):
    """Somebody wears it, or it is put away."""

    __slots__ = ()
    states = ("worn",)


class HasLitState(HasState):
    """It burns with a flame, as a candle does, or not."""

    __slots__ = ()
    states = ("lit",)


class HasLockedState(HasState):
    """It is locked with a key or not."""

    __slots__ = ()
    states = ("locked",)


APPLICABLE_STATES: dict[str, type[HasState]] = {each.__name__: each for each in HasState.__subclasses__()}
NEEDED_FOR: dict[str, str] = {state: name for name, each in APPLICABLE_STATES.items() for state in each.states}
"""For every state that does not apply to all things, the class that brings it."""
ONLY_FOR: dict[str, str] = NEEDED_FOR | {slot: name for name, each in APPLICABLE_STATES.items() for slot in each.advice}
"""The same for every slot that not all things have."""


def applicable_states_of(kind: type) -> tuple[str, ...]:
    """What applies to it according to its class, with what it inherits."""
    return tuple(name for name, each in APPLICABLE_STATES.items() if issubclass(kind, each))


def explained() -> str:
    """All of them with what they mean, for whoever has to choose."""
    return " ".join(f"{name}: {inspect.cleandoc(each.__doc__)}" for name, each in APPLICABLE_STATES.items())
