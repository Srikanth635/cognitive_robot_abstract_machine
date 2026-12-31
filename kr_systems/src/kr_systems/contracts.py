"""
What is agreed on whenever a language model is asked something.  A :class:`Contract` says what goes in, how the question is put, what form the
answer has, and what is checked before anybody relies on it.  Everything that any system asks is a subclass of it, and :func:`settle` is
the only way to ask.

What a model may say is up to the model.  What is laid down is only how it is asked, what an answer looks like, and what cannot be right.
"""

from __future__ import annotations

import abc
import dataclasses
import json
import time
import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from kr_systems.errors import NoAnswer, Unreadable
from kr_systems.forms import Schema, violations


@dataclass(frozen=True, kw_only=True)
class Question:
    """A question as it is sent."""

    subject: str
    """What it is about, such as ``thing Vase``.  It is not part of the text."""
    system: str
    text: str
    form: Mapping[str, typing.Any]
    """The JSON schema of the answer."""


@dataclass(frozen=True, kw_only=True)
class Usage:
    """What one answer took, in tokens."""

    read: int = 0
    written: int = 0


@dataclass(frozen=True, kw_only=True)
class Call:
    """One time that a model was asked something."""

    contract: str
    subject: str
    attempt: int
    """1 for the first time, and more if something was wrong with the answer before."""
    seconds: float
    usage: Usage | None
    """None if it is not known, or if nobody was asked because the answer was there already."""
    problems: tuple[str, ...]
    """What was wrong with the answer.  Empty if nothing was."""
    answer: typing.Any = None


class Model(abc.ABC):
    """Something that answers a question with data in the agreed form."""

    name: str = "a model"
    """It is kept with every answer, so that what it said can be found again."""

    @abc.abstractmethod
    def answer(self, question: Question) -> tuple[typing.Any, Usage | None]:
        """
        :raises NoAnswer: if there is no usable answer to this question.
        :raises NobodyThere: if it is no use to ask anything else either.
        """

    def note(self, call: Call) -> None:  # noqa: B027
        """Is told of every call, once it is clear whether the answer can be used.  Most models do not care."""


class Contract[About, Answer](abc.ABC):
    """
    One sort of question.  A system has one for each thing it wants to know.  ``About`` is what it is put about, such as the name of a thing, and
    ``Answer`` what an answer is made into.
    """

    task: typing.ClassVar[str]
    """Who the model is to be and what is wanted of it, in a sentence or two."""
    rules: typing.ClassVar[Sequence[str]] = ()
    """What holds for every answer."""
    attempts: typing.ClassVar[int] = 2
    """How often it is put at most, until nothing is wrong with the answer."""
    keeps_what_is_right: typing.ClassVar[bool] = False
    """Whether an answer in which something is still wrong is used without that.  :meth:`read` has to leave it out then."""

    @property
    def name(self) -> str:
        """What it is called in the list of calls."""
        return type(self).__name__

    # What goes in ------------------------------------------------------------------------------------

    @abc.abstractmethod
    def subject(self, about: About) -> str:
        """What is asked about, for messages and for prepared answers."""

    def background(self, about: About) -> dict[str, str]:
        """What the model has to know, by section.  Empty sections are left out."""
        return {}

    @abc.abstractmethod
    def request(self, about: About) -> str:
        """What it is to do."""

    @abc.abstractmethod
    def schema(self, about: About) -> Schema:
        """The form of the answer."""

    # What comes out ----------------------------------------------------------------------------------

    def broken(self, about: About, data: typing.Any) -> list[str]:
        """How an answer departs from the agreed form.  A contract that also accepts other forms, and tells in :meth:`read`, says so here."""
        return violations(self.schema(about), data)

    def tidied(self, data: typing.Any) -> typing.Any:
        """An answer of the agreed form without slips that are no reason to ask again."""
        return data

    @abc.abstractmethod
    def read(self, about: About, data: typing.Any) -> Answer:
        """
        The answer as an object of the system.

        :raises NoAnswer: if the data does not have the agreed form, as in a file that somebody changed.
        """

    def check(self, about: About, answer: Answer) -> list[str]:
        """What cannot be right in the answer, as sentences that the model can act on."""
        return []

    # How it is put -----------------------------------------------------------------------------------

    def system(self) -> str:
        rules = "\n".join(f"{number}. {rule}" for number, rule in enumerate(self.rules, 1))
        return f"{self.task}\n\n<rules>\n{rules}\n</rules>" if rules else self.task

    def question(self, about: About) -> Question:
        sections = [f"<{name}>\n{text}\n</{name}>" for name, text in self.background(about).items() if text]
        return Question(
            subject=self.subject(about),
            system=self.system(),
            text="\n\n".join([*sections, self.request(about)]),
            form=self.schema(about),
        )

    def once_more(self, question: Question, data: typing.Any, problems: Sequence[str]) -> Question:
        """The same again, with the answer that was wrong, so that what was right about it is not lost."""
        if data is None:
            return question
        wrong = "\n".join(f"- {each}" for each in problems)
        text = (
            f"{question.text}\n\n<earlier_answer>\n{json.dumps(data, ensure_ascii=False)}\n</earlier_answer>\n\n"
            f"This earlier answer cannot be right:\n{wrong}\nGive the whole answer again with that put right, and keep the rest."
        )
        return dataclasses.replace(question, text=text)

    def judge(self, about: About, data: typing.Any) -> tuple[typing.Any, list[str]]:
        """
        The answer as it is kept, and what cannot be right in it.

        :raises NoAnswer: if it does not have the agreed form.
        """
        if broken := self.broken(about, data):
            raise Unreadable(*broken)
        data = self.tidied(data)
        return data, self.check(about, self.read(about, data))


@dataclass(kw_only=True)
class Settled:
    """What came of a question."""

    data: typing.Any = None
    """The last answer that has the agreed form, or None."""
    problems: list[str] = field(default_factory=list)
    """What was wrong the last time.  Empty if nothing was."""
    failure: NoAnswer | None = None
    """Why there was no answer the last time."""


def settle[About](
    model: Model,
    contract: Contract[About, typing.Any],
    about: About,
    *,
    attempts: int | None = None,
    may_ask: Callable[[], bool] = lambda: True,
    note: Callable[[Call], None] = lambda call: None,
) -> Settled:
    """
    Puts a question, and puts it again with what was wrong until the answer keeps the contract.

    :param attempts: how often at most, if not as often as the contract says.
    :param may_ask: is asked before every attempt.
    :param note: is told of every call.
    """
    question = asked = contract.question(about)
    settled = Settled()
    for attempt in range(1, (attempts or contract.attempts) + 1):
        if not may_ask():
            break
        data, usage, problems, settled.failure = None, None, [], None
        started, seconds = time.monotonic(), None
        try:
            data, usage = model.answer(asked)
            seconds = time.monotonic() - started
            data, problems = contract.judge(about, data)
            settled.data = data
        except NoAnswer as error:
            settled.failure, problems = error, error.problems
        settled.problems = [*dict.fromkeys(problems)]
        call = Call(
            contract=contract.name,
            subject=contract.subject(about),
            attempt=attempt,
            seconds=round(time.monotonic() - started if seconds is None else seconds, 2),
            usage=usage,
            problems=tuple(settled.problems),
            answer=data,
        )
        model.note(call)
        note(call)
        if not problems or settled.failure is not None and not settled.failure.is_worth_another_try:
            break
        asked = contract.once_more(question, data, settled.problems)
    return settled
