"""
The one place where the systems ask for facts about the world as it is now.

It knows no world.  :class:`WorldFacts` is what a system is given, and whatever answers
builds on it: the world agent for the digital twin, or :class:`GivenFacts` in a test. A
question is a predicate or a query of the entity query language, as in CRAM::

    world.ask(SupportedBy(supported=milk.root, supporting=table.root)).holds
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import Enum, IntEnum, StrEnum, auto

from krrood.entity_query_language.core.base_expressions import SymbolicExpression
from krrood.exceptions import DataclassException
from krrood.patterns.called_positionally import called_positionally
from krrood.patterns.mixin import Mixin
from typing_extensions import Any, Hashable

from kr_systems.errors import KnowledgeError

# %% what an answer is


class FactSource(StrEnum):
    """
    Where a fact comes from.
    """

    MEASURED = "measured"
    """
    Read from where things are and what shape they have.
    """

    NOTED = "noted"
    """
    Somebody wrote it down, and nobody has measured it.
    """

    INFERRED = "inferred"
    """
    CRAM's rules have recognised what something is, and nobody has said it.
    """

    NOT_SEEN = "not seen"
    """
    Nobody could look, such as into a drawer that is shut.
    """

    SEVERAL = "several"
    """
    A query used predicates that each have a source of their own.

    Whoever needs it asks them one by one.
    """

    @property
    def is_from_the_world(self) -> bool:
        """
        Whether the world itself says it, so that it stays the same while no version of
        the world rises.
        """
        return self in (FactSource.MEASURED, FactSource.INFERRED)


class ChangesWith(IntEnum):
    """
    What has to change before the answer to a question can be another one, the strictest
    last.
    """

    WHAT_THERE_IS = auto()
    """
    Only what there is, such as how large things are, and not where they are.
    """

    WHERE_THINGS_ARE = auto()
    """
    Also where something is, which is so for any question that does not say otherwise.
    """

    ANYTHING = auto()
    """
    Also what changes without a version of the world that rises, such as a note.
    """


class StaysWhileThingsMove(Mixin):
    """
    A question whose answer only depends on what there is, and not on where it is.
    """


class CanChangeUnnoticed(Mixin):
    """
    A question whose answer somebody can change without any version of the world that
    rises, so it is looked up each time.
    """


class TellsItsSource(Mixin, ABC):
    """
    A predicate or function whose answer is not always measured.
    """

    @property
    @abstractmethod
    def source(self) -> FactSource:
        """
        Where the answer comes from.
        """


@dataclass(frozen=True, kw_only=True)
class Moment:
    """
    A moment of a world, told by its two versions.

    As long as both are the same, nothing has changed of which the world tells.
    """

    model_version: int
    """
    The version of what there is.
    """

    state_version: int
    """
    The version of where everything is.
    """

    def still_counts(self, *, now: Moment, changes_with: ChangesWith) -> bool:
        """
        :param now: The moment of the same world now.
        :param changes_with: What an answer depends on.
        :return: Whether the answer that was given at this moment still holds.
        """
        match changes_with:
            case ChangesWith.WHAT_THERE_IS:
                return self.model_version == now.model_version
            case ChangesWith.WHERE_THINGS_ARE:
                return self == now
            case _:
                return False


@dataclass(frozen=True, eq=False, kw_only=True)
class WorldFact:
    """
    The answer to one question about the world.
    """

    question: Any
    """
    The predicate or query, as it was asked.
    """

    holds: Any
    """
    What the answer is: yes or no, a value, the objects that a query found, or
    ``NOT_KNOWN``.
    """

    source: FactSource
    """
    Where it comes from.
    """

    moment: Moment
    """
    When it was so.
    """

    asked_by: str
    """
    Who asked.
    """


# %% what can go wrong


@dataclass(kw_only=True)
class NobodyGaveThatFact(KnowledgeError, DataclassException):
    """
    Raised when a stand-in is asked something that it was given no answer for.
    """

    question: Any
    """
    What was asked.
    """

    def error_message(self) -> str:
        return f"Nobody gave an answer to {self.question!r}."

    def suggest_correction(self) -> str:
        return "Give the stand-in the answer before the system asks."


# %% whoever answers


@dataclass(eq=False, kw_only=True)
class WorldFacts(ABC):
    """
    Answers questions about a world as it is now, and keeps what it answered.

    The same question gets the same answer until something changes that it depends on,
    which :meth:`what_changes` tells. An error is raised as an error, and never becomes
    something that is not known.
    """

    facts: list[WorldFact] = field(default_factory=list, init=False)
    """
    Every answer so far, which can be the domain of a variable.
    """

    _current: dict[Hashable, WorldFact] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The answers that still hold, by the question.
    """

    _told: dict[Hashable, WorldFact] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The same for each who asked later, by the question and who it was.
    """

    _current_moment: Moment | None = field(default=None, init=False, repr=False)
    """
    When the answers that still hold were given.
    """

    @property
    @abstractmethod
    def moment(self) -> Moment:
        """
        The moment of the world now.
        """

    @abstractmethod
    def _look(self, *, question: Any) -> tuple[Any, FactSource]:
        """
        :return: What the answer is now, and where it comes from.
        """

    @called_positionally
    def ask(self, question: Any, *, asked_by: str = "somebody") -> WorldFact:
        """
        :param question: A predicate, a function or a query about the world.
        :param asked_by: Who wants to know.
        :return: The answer.
        """
        now = self.moment
        if now != self._current_moment:
            self._forget_what_changed(now=now)
        key = self._key(question=question)
        known = self._current.get(key)
        if known is None or self._changes_unnoticed(fact=known):
            holds, source = self._look(question=question)
            if known is not None and self._is_same(
                known=known, holds=holds, source=source
            ):
                return self._told_to(asked_by=asked_by, known=known)
            self._told = {
                told: each for told, each in self._told.items() if told[0] != key
            }
            known = WorldFact(
                question=question,
                holds=holds,
                source=source,
                moment=now,
                asked_by=asked_by,
            )
            self._current[key] = known
            self.facts.append(known)
        return self._told_to(asked_by=asked_by, known=known)

    def what_changes(self, *, question: Any) -> ChangesWith:
        """
        :return: What has to change before a question can have another answer.
        """
        if isinstance(question, CanChangeUnnoticed):
            return ChangesWith.ANYTHING
        if isinstance(question, StaysWhileThingsMove):
            return ChangesWith.WHAT_THERE_IS
        return ChangesWith.WHERE_THINGS_ARE

    def _changes_unnoticed(self, *, fact: WorldFact) -> bool:
        """
        :return: Whether an answer has to be looked up each time.
        """
        return (
            not fact.source.is_from_the_world
            or self.what_changes(question=fact.question) is ChangesWith.ANYTHING
        )

    def _forget_what_changed(self, *, now: Moment) -> None:
        """
        Drops the answers that may be others by now.
        """
        self._current = {
            key: each
            for key, each in self._current.items()
            if each.moment.still_counts(
                now=now, changes_with=self.what_changes(question=each.question)
            )
        }
        self._told = {
            told: each for told, each in self._told.items() if told[0] in self._current
        }
        self._current_moment = now

    @classmethod
    def _is_same(cls, *, known: WorldFact, holds: Any, source: FactSource) -> bool:
        """
        :return: Whether an answer is the one that was given before.
        """
        return known.source is source and cls._key_of_value(
            value=known.holds
        ) == cls._key_of_value(value=holds)

    def _told_to(self, *, asked_by: str, known: WorldFact) -> WorldFact:
        """
        :return: The same answer, noted once for each who asked.
        """
        if known.asked_by == asked_by:
            return known
        key = self._key(question=known.question), asked_by
        if key not in self._told:
            self._told[key] = replace(known, asked_by=asked_by)
            self.facts.append(self._told[key])
        return self._told[key]

    def _key(self, *, question: Any) -> Hashable:
        """
        Two predicates are the same question if they are of one class and ask about the
        same objects. A query is only the same as itself.

        :return: What tells one question from another.
        """
        if isinstance(question, SymbolicExpression) or not is_dataclass(question):
            return id(question)
        # The entity query language adds fields of its own, which cannot be given.
        given = vars(question)
        return type(question), *(
            self._key_of_value(value=given[each.name])
            for each in fields(question)
            if each.init and not each.name.startswith("_")
        )

    @staticmethod
    def _key_of_value(*, value: Any) -> Hashable:
        """
        :return: A number, word or class as it is, and which object it is for anything
            else, also inside of a list.
        """
        if isinstance(value, list | tuple):
            return tuple(WorldFacts._key_of_value(value=each) for each in value)
        if value is None or isinstance(value, bool | int | float | str | Enum | type):
            return type(value), value
        return id(value)


@dataclass(eq=False, kw_only=True)
class GivenFacts(WorldFacts):
    """
    Takes the place of a world in a test: it only knows what it was given.
    """

    version: int = field(default=0, init=False)
    """
    Rises whenever something is given.
    """

    _given: dict[Hashable, tuple[Any, Any, FactSource]] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The question, the answer and its source.
    """

    @property
    def moment(self) -> Moment:
        return Moment(model_version=self.version, state_version=0)

    def give(
        self, *, question: Any, holds: Any, source: FactSource = FactSource.MEASURED
    ) -> None:
        """
        Says what the answer to a question is from now on.
        """
        self._given[self._key(question=question)] = question, holds, source
        self.version += 1

    def _look(self, *, question: Any) -> tuple[Any, FactSource]:
        given = self._given.get(self._key(question=question))
        if given is None:
            raise NobodyGaveThatFact(question=question)
        return given[1:]
