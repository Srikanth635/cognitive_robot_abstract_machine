"""
What an action takes for granted, and which action to try when it does not hold.
"""

from __future__ import annotations

import abc
import enum
import inspect
import typing
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.expressions import Comparison, Expression, Fixed, Sign, SlotOf
from kr_systems.knowledge_systems.frames.frame_classes.frame import Reading, UnknownValue, View

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
    from kr_systems.knowledge_systems.frames.frame_classes.making import Maker


class Verdict(enum.Enum):
    SATISFIED = "satisfied"
    VIOLATED = "violated"
    UNKNOWN = "unknown"


@dataclass(frozen=True, kw_only=True)
class Check:
    """The result of holding an expectation against an action."""

    verdict: Verdict
    readings: tuple[Reading, ...]


class Expectation(abc.ABC):
    """A condition on an action and the things it involves."""

    @abc.abstractmethod
    def holds(self, action: View) -> bool:
        """Whether the condition is true, reading slots through the view."""

    @property
    @abc.abstractmethod
    def formula(self) -> Expression:
        """The condition as an object, for whoever wants to reason about it instead of working it out."""

    @property
    def is_repairable(self) -> bool:
        """Whether some action would make it true."""
        return False

    def repair(self, action: Action, imagination: Maker) -> Action:
        """The action that would make it true.  Only call this if there is one."""
        raise NotImplementedError(f"Nothing repairs this: {self}.")

    def check(self, action: Action) -> Check:
        readings: list[Reading] = []
        try:
            verdict = Verdict.SATISFIED if self.holds(View(action, readings)) else Verdict.VIOLATED
        except UnknownValue:
            verdict = Verdict.UNKNOWN
        return Check(verdict=verdict, readings=tuple(readings))


class WrittenExpectation(Expectation):
    """
    An expectation written as a method of an action class.  Use it as a decorator::

        @expects
        def hand_is_empty(self) -> bool:
            "the hand is empty"
            return self.robot.hand_empty

        @hand_is_empty.otherwise
        def empty_hand(self) -> Action:
            return EmptyingHand(robot=self.robot)
    """

    def __init__(self, condition: typing.Callable[[typing.Any], bool]):
        self._condition = condition
        self._repair: typing.Callable[[typing.Any], Action] | None = None

    def otherwise(self, repair: typing.Callable[[typing.Any], Action]) -> typing.Callable[[typing.Any], Action]:
        self._repair = repair
        return repair

    def holds(self, action: View) -> bool:
        return self._condition(action)

    @property
    def formula(self) -> Expression:
        return _written(self._condition(Tracing())).canonical()

    @property
    def usual_repair(self) -> Action | None:
        """The action that would make it true, with a :class:`Tracing` for each thing that takes part in it."""
        return self._repair(Tracing()) if self._repair else None

    @property
    def is_repairable(self) -> bool:
        return self._repair is not None

    def repair(self, action: Action, imagination: Maker) -> Action:
        return self._repair(action)

    def __str__(self) -> str:
        return inspect.cleandoc(self._condition.__doc__ or self._condition.__name__)


expects = WrittenExpectation


class Tracing:
    """
    Stands in for an action to find out what a method reads.  Whatever is asked of it is another of these, and comparing two
    gives a :class:`~kr_systems.knowledge_systems.frames.frame_classes.expressions.Comparison` instead of an answer.
    """

    def __init__(self, *path: str):
        self._path = path

    @property
    def slot(self) -> SlotOf:
        role, *slots = self._path
        return SlotOf(role, ".".join(slots))

    def __getattr__(self, name: str) -> Tracing:
        if name.startswith("_"):
            raise AttributeError(name)
        return Tracing(*self._path, name)

    def __bool__(self) -> bool:
        raise TypeError("An expectation has to be a single comparison or a slot that is true.")

    __hash__ = None


def _comparing(sign: Sign) -> typing.Callable[[Tracing, typing.Any], Comparison]:
    return lambda one, other: Comparison(_written(one), sign, _written(other))


for _name, _sign in {
    "__eq__": Sign.IS, "__ne__": Sign.IS_NOT, "__lt__": Sign.LESS, "__le__": Sign.AT_MOST, "__gt__": Sign.MORE,
    "__ge__": Sign.AT_LEAST,
}.items():  # fmt: skip
    setattr(Tracing, _name, _comparing(_sign))


def _written(value: typing.Any) -> Expression:
    if isinstance(value, Tracing):
        return value.slot
    return value if isinstance(value, Expression) else Fixed(value)
