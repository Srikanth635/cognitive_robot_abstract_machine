"""
What is done about an action that nobody has described, in the same order as for the properties of a thing.

An action in words, such as "pick up the mug", goes by the general action that it is one of, or by a similar one that is known in words.
Only if there is neither is a model asked.
"""

from __future__ import annotations

import abc
import contextlib
import functools
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

import typing_extensions as typing
from krrood.entity_query_language.predicate import symbolic_function

from kr_systems.errors import NotDescribed
from kr_systems.finding_out import Answer, GoesInOrder, Step, words_in
from kr_systems.statements import Statement
from kr_systems.systems import KnowledgeSystem
from kr_systems.unknown import DOES_NOT_APPLY

# %% Answers


@dataclass(frozen=True, kw_only=True)
class ActionFinding(Answer):
    """What was found out about one action.  Its value is what the system says of actions, such as their phases."""

    action_name: str
    """What was asked about, as it was said."""
    taken_from: str | None = None
    """The name of the known action that the answer describes, if that is another one."""

    @property
    def description(self) -> typing.Any:
        """
        :return: What the system says of the action.
        :raises NotDescribed: If that is nothing.
        """
        if self.source is None:
            raise NotDescribed(self.because)
        return self.value

    @property
    def caveat(self) -> str:
        """What to add to everything that is said of the action, for people.  Empty if it is described itself."""
        return f" (a guess: {self.because})" if self.is_carried_over else ""


# %% Names of actions


class TellsActions(abc.ABC):
    """A system that understands which action somebody means."""

    @abc.abstractmethod
    def action_meant_by(self, *, words: str) -> str | None:
        """
        :param words: What is to be done, such as "put the mug on the table".
        :return: The name of the one action that is meant, such as ``Placing``, without asking anybody.  None if that is not clear.
        """


def says_several_actions(*, words: str) -> bool:
    """
    :return: Whether the words tell of one thing that is done after another.
    """
    return re.search(r"\b(?:and|then)\b|[,;]", words.lower()) is not None


def is_said_by(*, action_name: str, words: str) -> bool:
    """
    :param action_name: The name of a general action, such as ``PickingUp``.
    :param words: What is to be done, such as "pick the mug up".
    :return: Whether the words begin with the verb of that action, and have the rest of its name.
    """
    gerund, *particles = (each.lower() for each in words_in(action_name))
    said, *others = (each.lower() for each in words_in(words)) if words else ("",)
    stem = gerund.removesuffix("ing")
    return said in (gerund, stem, f"{stem}e") and {*particles} <= {*others}


def _without_articles(words: str) -> str:
    """
    :return: The words in small letters, without articles and what ends the sentence.
    """
    plain = re.sub(r"\b(?:an?|the|my|your|some)\b", " ", words.lower())
    return " ".join(plain.split()).rstrip(" .!?")


@dataclass(frozen=True, kw_only=True)
class SimilarAction:
    """A known action that another one can be taken for."""

    name: str
    """What it is called."""
    counterparts: dict[str, str] = field(default_factory=dict)
    """Who takes the place of whom in it, by the names of those who take part in the known one."""

    @classmethod
    def from_words(
        cls, *, words: str, name: str, participants: typing.Iterable[str]
    ) -> SimilarAction | None:
        """
        Says the same with other things: to pour water from a bottle into a glass is like pouring milk from a carton into a mug.

        :param words: What is to be done.
        :param name: The name of the known action, which is in words too.
        :param participants: Who takes part in the known one.
        :return: Who stands for whom, or None if the words say something else.
        """
        verb, _, rest = _without_articles(name).partition(" ")
        longest_first = sorted(map(re.escape, participants), key=len, reverse=True)
        between, *others = (
            re.split(rf"\b({'|'.join(longest_first)})\b", rest)
            if longest_first
            else (rest,)
        )
        named, literal = others[::2], others[1::2]
        if len({*named}) < len(named):
            return None
        word = r"(?!(?:and|then|from|into|in|onto|on|of|off|out|to|with|at)\b)\w+"
        a_thing = f"({word}(?: {word}){{0,2}})"
        pattern = a_thing.join(map(re.escape, (f"{verb} {between}", *literal)))
        if (found := re.fullmatch(pattern, _without_articles(words))) is None:
            return None
        return cls(
            name=name, counterparts=dict(zip(named, found.groups(), strict=True))
        )

    @property
    def same_things(self) -> int:
        """How many of those who take part are called the same in both."""
        return sum(each == other for each, other in self.counterparts.items())

    def parts_for(
        self, *, things: typing.Mapping[str, typing.Any]
    ) -> dict[str, typing.Any]:
        """
        :param things: The things themselves, by the names that whoever asks has for them.
        :return: The same by the names in the known action.  Somebody of whom only the word is known is that word.
        """
        left = dict(things)
        parts = {
            each: left.pop(other, other)
            for each, other in self.counterparts.items()
            if each not in left
        }
        return parts | left


# %% The order


class FindsOutActions(KnowledgeSystem, GoesInOrder):
    """
    A system that describes actions, and goes through the same steps for every action that it is asked about::

        found = system.find_out(action="pick up the mug", object=mug)
        found.value, found.step, found.because
    """

    understands_words_by: TellsActions | None = None
    """Who says which action is meant if the verb is another one.  None if this system is on its own."""

    def find_out(self, *, action: str | type, **things: typing.Any) -> ActionFinding:
        """
        What is known of an action, and how.  With a variable it is a part of the query, like every symbolic function of EQL.

        :param action: The name of an action, or what is done in plain words.
        :param things: Who takes part, by the names that the system has for them.
        :return: The answer of the first step that has one.  A model is only asked while that is allowed.
        :raises KnowledgeError: If the action is known, but nobody of such a name can take part in it.
        """
        return _action_found_out(system=self, action=action, **things)

    # %% What each system says

    @abc.abstractmethod
    def _described(
        self, *, action: str | type, things: typing.Mapping[str, typing.Any]
    ) -> Statement:
        """
        :return: What the system says of an action.
        :raises NotDescribed: If that is nothing.
        """

    @abc.abstractmethod
    def _name_known_by(
        self, *, action: str | type, participants: typing.Collection[str]
    ) -> str:
        """
        :return: The name under which an action would be stored whose participants are called like this.
        """

    @abc.abstractmethod
    def _participants_of(self, *, name: str) -> tuple[str, ...] | None:
        """
        :return: What those who take part are called, or None if there is no usable description of that name.
        """

    @property
    @abc.abstractmethod
    def _general_actions(self) -> tuple[str, ...]:
        """The names of the actions that are known whatever takes part in them, such as ``PickingUp``."""

    @property
    @abc.abstractmethod
    def _actions_in_words(self) -> tuple[str, ...]:
        """The names of those that were described in plain words."""

    @property
    @abc.abstractmethod
    def unusable(self) -> dict[str, str]:
        """Why a stored description is not used, by the name of its action."""

    @abc.abstractmethod
    def _entry(self, *, name: str) -> dict[str, typing.Any] | None:
        """
        :return: What is stored under a name, with who said it.  None if that is nothing.
        """

    def _why_not_described(self, *, name: str) -> str:
        """
        :return: Why there is no description of an action, for people.
        """
        if (why := self.unusable.get(name)) is not None:
            return why
        if (entry := self._entry(name=name)) is not None:
            return f"{entry['model']} says that this is {entry['answer']['found']!r}"
        problems = {} if self._asking is None else self._asking.problems
        return problems.get(name, "nobody has described it")

    def _why_it_makes_no_sense(self, *, name: str) -> str | None:
        """
        :return: Why the system can have nothing to say of an action, whoever is asked.  None if it can.
        """
        return None

    # %% The order itself

    def _go_through_steps(
        self, *, action: str | type, things: typing.Mapping[str, typing.Any]
    ) -> ActionFinding:
        """
        :return: As :meth:`find_out`, outside of a query.
        """
        things = {
            each.replace("_", " "): thing
            for each, thing in things.items()
            if thing is not None
        }
        said = action if isinstance(action, str) else action.__name__
        found = self._first_answer(
            steps=(
                functools.partial(
                    self._recall_action, said=said, action=action, things=things
                ),
                functools.partial(self._work_out_action, said=said, things=things),
            ),
            ask=functools.partial(
                self._describe_anyhow, said=said, action=action, things=things
            ),
        )
        if found is not None:
            return found
        name = self._name_known_by(action=action, participants=things)
        if self._participants_of(name=name) is not None:
            self._described(action=action, things=things)
        return ActionFinding(
            action_name=said, because=self._why_not_described(name=name)
        )

    def _describe_anyhow(
        self, *, said: str, action: str | type, things: typing.Mapping[str, typing.Any]
    ) -> ActionFinding | None:
        """
        :return: What the system says of exactly this action, which can take a question to a model, or None.
        """
        with contextlib.suppress(NotDescribed):
            described = self._described(action=action, things=things)
            return ActionFinding(
                action_name=said, value=described, source=described, step=Step.RECALLED, because="it is described itself",
            )  # fmt: skip
        return None

    def _recall_action(
        self, *, said: str, action: str | type, things: typing.Mapping[str, typing.Any]
    ) -> ActionFinding | None:
        """
        :return: What is stored of exactly this action with such participants, or None.
        """
        name = self._name_known_by(action=action, participants=things)
        if (why := self._why_it_makes_no_sense(name=name)) is not None:
            return ActionFinding(
                action_name=said, value=DOES_NOT_APPLY, step=Step.RECALLED, because=why
            )
        participants = self._participants_of(name=name)
        if participants is None or not things.keys() <= {*participants}:
            return None
        return self._describe_anyhow(said=said, action=action, things=things)

    def _work_out_action(
        self, *, said: str, things: typing.Mapping[str, typing.Any]
    ) -> ActionFinding | None:
        """
        :return: What is known of the closest action that this one can be taken for, or None.
        """
        for similar in self._similar_actions(words=said):
            because = f"it is taken for {similar.name!r}"
            found = self._recall_action(
                said=said, action=similar.name, things=similar.parts_for(things=things)
            )
            if found is not None:
                return ActionFinding(
                    action_name=said, value=found.value, source=found.source, step=Step.WORKED_OUT, is_carried_over=True, taken_from=similar.name,
                    because=because if found.source is not None else f"{because}: {found.because}",
                )  # fmt: skip
        return None

    def _similar_actions(self, *, words: str) -> Iterator[SimilarAction]:
        """
        :return: The known actions that one in words can be taken for, the closest first.  Those that share a thing with it come before the
            general one, and those that only sound alike after it.
        """
        alike = [
            found
            for name in self._actions_in_words
            if (participants := self._participants_of(name=name)) is not None
            and (
                found := SimilarAction.from_words(
                    words=words, name=name, participants=participants
                )
            )
            is not None
        ]
        alike.sort(key=lambda each: each.same_things, reverse=True)
        yield from (each for each in alike if each.same_things or not each.counterparts)
        if (general := self._general_action_in(words=words)) is not None:
            yield SimilarAction(name=general)
        yield from (
            each for each in alike if each.counterparts and not each.same_things
        )

    def _general_action_in(self, *, words: str) -> str | None:
        """
        :return: The name of the general action that one in words is one of, or None if it is none or several.
        """
        if says_several_actions(words=words):
            return None
        named = next(
            (
                each
                for each in self._general_actions
                if is_said_by(action_name=each, words=words)
            ),
            None,
        )
        if named is not None or self.understands_words_by is None:
            return named
        meant = self.understands_words_by.action_meant_by(words=words)
        return meant if meant in self._general_actions else None


@symbolic_function
def _action_found_out(
    *, system: FindsOutActions, action: str | type, **things: typing.Any
) -> ActionFinding:
    """
    :return: What a system finds out of an action, which can be a variable, and so can everybody who takes part.
    """
    return system._go_through_steps(action=action, things=things)


__all__ = ["ActionFinding", "FindsOutActions", "SimilarAction", "TellsActions"]
