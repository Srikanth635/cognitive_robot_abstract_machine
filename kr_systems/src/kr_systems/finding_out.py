"""
How every system deals with what it does not know, in one order: look, recall, work it out, ask, and only then say that it is not known.

Each :class:`Answer` says which of these steps it came from and how far it can be relied on.  Here it is about a property of a thing, and
in :mod:`kr_systems.finding_out_actions` about a whole action.
"""

from __future__ import annotations

import abc
import contextlib
import dataclasses
import enum
import functools
import re
from dataclasses import dataclass

import typing_extensions as typing
from krrood.entity_query_language.predicate import symbolic_function

from kr_systems.statements import Evidence, Statement, Trust
from kr_systems.unknown import NOT_KNOWN

# %% Steps


class Step(enum.StrEnum):
    """Where an answer came from, in the order in which the steps are tried."""

    LOOKED = "looked"
    """The world says so of this very thing."""
    TRIED = "tried"
    """It was learned earlier by doing something with it, such as lifting it."""
    RECALLED = "recalled"
    """It is stored for such things."""
    WORKED_OUT = "worked out"
    """It follows by rules, or from a more general kind."""
    ASKED = "asked"
    """A language model was asked just now.  The next time it is recalled."""
    NOT_KNOWN = "not known"
    """None of the steps gave an answer."""


class Trial(enum.StrEnum):
    """What a robot can do carefully to learn something that nobody knows."""

    LIFTING = "lift it gently"
    GRIPPING = "grip it gently"
    LOOKING_CLOSELY = "look at it from close by"

    @classmethod
    def telling(cls, *, property_name: str) -> Trial | None:
        """
        :param property_name: The property that is not known.
        :return: What would tell it, or None if none of these does.
        """
        told_by = {
            cls.LIFTING: {"weight", "empty_weight", "mass", "empty_mass", "full_mass", "measured_mass"},
            cls.GRIPPING: {"deformable", "crushable", "hard", "slippery", "friction_in_hand"},
            cls.LOOKING_CLOSELY: {
                "length", "width", "height", "grip_width", "opening_width", "colour", "form", "has_handle", "opening", "transparent",
                "fill_level", "base_radius", "inner_radius", "inner_height",
            },
        }  # fmt: skip
        return next(
            (trial for trial, names in told_by.items() if property_name in names), None
        )


# %% Answers


@dataclass(frozen=True, kw_only=True)
class Answer(Statement):
    """What was found out, and how."""

    value: typing.Any = NOT_KNOWN
    """The answer itself, as the system keeps it."""
    step: Step = Step.NOT_KNOWN
    """Where the answer came from."""
    because: str = ""
    """The reason, for people."""
    source: Statement | None = None
    """The stored statement that it was taken from, if there is one."""
    is_carried_over: bool = False
    """Whether it was said of something more general or similar, and is only taken to hold here."""
    evidence: tuple[Evidence, ...] = ()
    """What was observed of it."""

    @property
    def is_known(self) -> bool:
        """Whether any step gave an answer, which can be that the question makes no sense here."""
        return self.step is not Step.NOT_KNOWN

    @property
    def said_by(self) -> str | None:
        """The language model whose word it rests on, or None."""
        return None if self.source is None else self.source.said_by

    @property
    def is_hypothesis(self) -> bool:
        """Also so for what was only carried over."""
        return (
            self.is_carried_over
            or self.source is not None
            and self.source.is_hypothesis
        )

    @property
    def trust(self) -> Trust:
        """As that of its source, but what was carried over is a guess at most, and nothing that is not known can be relied on."""
        if not self.is_known:
            return Trust.DOUBTED
        found = super().trust if self.source is None else self.source.trust
        if self.step is Step.LOOKED:
            found = max(found, Trust.SIMULATED)
        return min(found, Trust.GUESSED) if self.is_carried_over else found


@dataclass(frozen=True, kw_only=True)
class Finding(Answer):
    """What was found out about one property of one thing."""

    thing_name: str
    """What tells the thing from others, or for a kind its name."""
    property_name: str
    """What was asked about it."""
    trial: Trial | None = None
    """If it is not known, what a robot could do to learn it."""
    affected_actions: tuple[str, ...] = ()
    """If it is not known, the actions for which it matters, so that care is only needed there."""


# %% Names


def words_in(name: str) -> list[str]:
    """
    :param name: The name, in words or like that of a class.
    :return: Its words as they are written.
    """
    return re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", name)


def spelled_as_class(words: typing.Iterable[str]) -> str:
    """
    :param words: The words of a name.
    :return: The same name like that of a class, so ``coffee mug`` as ``CoffeeMug``.
    """
    return "".join(each[0].upper() + each[1:] for each in words)


def more_general_names(name: str) -> tuple[str, ...]:
    """
    What a name says that something is a sort of: a ``stainless coffee mug`` is a ``CoffeeMug`` and a ``Mug``.

    :param name: The name, in words or like that of a class.
    :return: The names of the more general kinds like those of classes, the closest first.
    """
    words = words_in(name)
    return tuple(spelled_as_class(words[first:]) for first in range(1, len(words)))


def describing_words(name: str) -> tuple[str, ...]:
    """
    :param name: The name, in words or like that of a class.
    :return: The words before the last one in small letters, which say what it is like or what it is for.
    """
    return tuple(each.lower() for each in words_in(name)[:-1])


# %% The order


@dataclass(frozen=True, kw_only=True)
class TriedOut:
    """What was learned of one property by doing something with the thing."""

    value: typing.Any
    """What was measured."""
    evidence: Evidence
    """Who observed it, and where."""


class GoesInOrder(abc.ABC):
    """A system that asks nobody before it has tried everything else."""

    @property
    @abc.abstractmethod
    def _may_ask(self) -> bool:
        """Whether somebody has allowed to ask a model now."""

    @abc.abstractmethod
    def _without_asking(self) -> contextlib.AbstractContextManager[None]:
        """Nobody is asked anything as long as it lasts."""

    def _first_answer[AnAnswer: Answer](
        self,
        *,
        steps: typing.Iterable[typing.Callable[[], AnAnswer | None]],
        ask: typing.Callable[[], AnAnswer | None],
    ) -> AnAnswer | None:
        """
        :param steps: What can be done without a model, in the order in which it is tried.
        :param ask: What is done last, and only while a model can be asked.
        :return: The first answer that any of them gives, or None.
        """
        with self._without_asking():
            for step in steps:
                if (found := step()) is not None:
                    return found
        if not self._may_ask or (found := ask()) is None:
            return None
        return dataclasses.replace(found, step=Step.ASKED)


class FindsOut(GoesInOrder):
    """
    A system that goes through the same steps for everything that it is asked::

        found = system.find_out(thing="coffee mug", property_name="weight")
        found.value, found.step, found.because
    """

    _trials: dict[tuple[str, bool, str], TriedOut] | None = None
    """
    What was learned by acting, by the name, whether that is the name of a kind, and the property.  None if that is nothing so far.
    """

    def find_out(self, *, thing: typing.Any, property_name: str) -> Finding:
        """
        What is known of a property of a thing, and how.  With a variable it is a part of the query, like every symbolic function of EQL.

        :param thing: Anything that the system can be asked about, also if it has never heard of it.
        :param property_name: The name of the property.
        :return: The answer of the first step that has one.  A model is only asked while that is allowed.
        """
        return _found_out(system=self, thing=thing, property_name=property_name)

    def learn_by_acting(
        self,
        *,
        thing: typing.Any,
        property_name: str,
        value: typing.Any,
        source: str,
        is_simulation: bool = True,
    ) -> Finding:
        """
        Keeps what was learned by doing something with a thing, also if nothing else is known of it.  It is kept as long as this object.

        :param value: What was measured, in the unit of the property.
        :param source: Who or what observed it.
        :param is_simulation: Whether nothing real was looked at.
        :return: What is known of it from now on.
        """
        if self._trials is None:
            self._trials = {}
        name = self._name_of(thing=thing)
        evidence = Evidence(
            agrees=True,
            what=f"{property_name} {value} of {name}",
            source=source,
            is_simulation=is_simulation,
        )
        tried = TriedOut(
            value=self._typed(property_name=property_name, value=value),
            evidence=evidence,
        )
        self._trials[(name, isinstance(thing, (str, type)), property_name)] = tried
        return self.find_out(thing=thing, property_name=property_name)

    # %% What each system does in a step

    @abc.abstractmethod
    def _name_of(self, *, thing: typing.Any) -> str:
        """
        :return: What tells the thing from others, or for a kind its name, the same however that is written.
        """

    @abc.abstractmethod
    def _typed(self, *, property_name: str, value: typing.Any) -> typing.Any:
        """
        :return: The value as the system keeps it for that property.
        :raises KnowledgeError: If there is no such property, or it cannot have that value.
        """

    @abc.abstractmethod
    def _look(self, *, thing: typing.Any, property_name: str) -> Finding | None:
        """
        :return: What the world says of this very thing, or None.
        """

    @abc.abstractmethod
    def _recall(self, *, thing: typing.Any, property_name: str) -> Finding | None:
        """
        :return: What is stored for exactly such things, or None.
        """

    @abc.abstractmethod
    def _work_out(self, *, thing: typing.Any, property_name: str) -> Finding | None:
        """
        :return: What follows from something more general, or None.
        """

    @abc.abstractmethod
    def _actions_affected_by(self, *, property_name: str) -> tuple[str, ...]:
        """
        :return: The names of the actions for which a property matters.
        """

    # %% The order itself

    def _go_through_steps(self, *, thing: typing.Any, property_name: str) -> Finding:
        """
        :return: As :meth:`find_out`, outside of a query.
        """
        looked, tried, recalled, worked_out = (
            functools.partial(step, thing=thing, property_name=property_name)
            for step in (self._look, self._recall_trial, self._recall, self._work_out)
        )
        return self._first_answer(
            steps=(looked, tried, recalled, worked_out), ask=recalled
        ) or Finding(
            thing_name=self._name_of(thing=thing), property_name=property_name, because="nobody has said",
            trial=Trial.telling(property_name=property_name), affected_actions=self._actions_affected_by(property_name=property_name),
        )  # fmt: skip

    def _recall_trial(self, *, thing: typing.Any, property_name: str) -> Finding | None:
        """
        :return: What was learned earlier by acting on this thing, or None.
        """
        name = self._name_of(thing=thing)
        tried = self._trials and self._trials.get(
            (name, isinstance(thing, (str, type)), property_name)
        )
        if not tried:
            return None
        return Finding(
            thing_name=name, property_name=property_name, value=tried.value, step=Step.TRIED,
            because=f"{tried.evidence.source} observed it", evidence=(tried.evidence,),
        )  # fmt: skip


@symbolic_function
def _found_out(*, system: FindsOut, thing: typing.Any, property_name: str) -> Finding:
    """
    :return: What a system finds out of a thing, which can be a variable.
    """
    return system._go_through_steps(thing=thing, property_name=property_name)


__all__ = [
    "Answer",
    "Finding",
    "FindsOut",
    "GoesInOrder",
    "Step",
    "Trial",
    "describing_words",
    "more_general_names",
    "spelled_as_class",
    "words_in",
]
