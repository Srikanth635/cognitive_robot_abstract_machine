"""
What is agreed on whenever a language model is asked something.  A contract says what goes in,
how the question is put, what form the answer has, and what is checked before anybody relies on
it.  That is the same in all systems and comes from the core, down to asking again with what was
wrong.  Everything a model is ever asked here is a subclass of :class:`Contract`, and :func:`ask` is
the only way to ask it.
"""

from __future__ import annotations

import abc
import dataclasses
import inspect
import json
import typing
from collections.abc import Sequence
from dataclasses import dataclass

import kr_systems as core
from kr_systems import Call, Usage, record

from kr_systems.knowledge_systems.frames.frame_classes.exceptions import (
    DescriberError,
    OutsideError,
    UnreachableError,
    UnreadableError,
)
from kr_systems.knowledge_systems.frames.frame_classes.expressions import canonical
from kr_systems.knowledge_systems.frames.frame_classes.records import violations
from kr_systems.knowledge_systems.frames.language.agreement import Vote
from kr_systems.knowledge_systems.frames.language.scope import CONFIDENCES, CONVENTIONS, OUTSIDE, SCOPE, with_way_out

__all__ = [
    "Answer", "Call", "Contract", "LanguageModel", "Prompt", "Question", "Spoken", "Usage", "ask", "in_order", "record", "spoken", "tidied",
    "with_complaint",
]  # fmt: skip

CONDITIONS = ("condition", "given", "until")
"""The fields of any answer that hold an expression which is true or false."""

WHO = (
    "You supply common-sense knowledge for a household robot with one hand. Whatever you say holds for the ordinary case in general, and "
    "what is seen later takes its place."
)
"""Who the model is, in every question."""

REQUEST = "request"
KNOWN = "known_"
"""How the names of sections begin that list what there is to choose from or to connect to."""
SECTIONS = (
    "examples", "frame", "so_far", "measured", "clues", "what_happened", "what_was_said", "instruction", "scenario", "event", "text", "statements",
    REQUEST, "your_last_answer", "problems_with_your_last_answer",
)  # fmt: skip
"""
Every other section that a question can have, in the order in which they come: what is known in general, examples, what this is about,
what was said or seen, and in the end what is wanted.
"""

Question = typing.TypeVar("Question")
Answer = typing.TypeVar("Answer")


@dataclass(frozen=True, kw_only=True)
class Prompt:
    """The text of a question, in named sections, so that every prompt is built the same way."""

    system: str
    sections: dict[str, str]
    """In this order.  Each becomes a tag with its text."""
    title: str = ""
    """The contract and what is asked about.  It is not part of the text."""
    voice: int = 1
    """Which time it is that the same is asked, if several answers are held against each other.  Not in the text."""

    def __str__(self) -> str:
        return "\n\n".join(f"<{name}>\n{text}\n</{name}>" for name, text in self.sections.items() if text)

    def with_section(self, name: str, text: str) -> Prompt:
        return dataclasses.replace(self, sections={**self.sections, name: text})


@dataclass(frozen=True, kw_only=True)
class PromptQuestion(core.Question):
    """A prompt as a question of the core, which still knows its sections."""

    prompt: Prompt

    @classmethod
    def of(cls, prompt: Prompt, form: dict[str, typing.Any]) -> PromptQuestion:
        return cls(subject=prompt.title, system=prompt.system, text=str(prompt), form=form, prompt=prompt)


class LanguageModel(abc.ABC):
    """Something that answers a prompt with data in a given form."""

    name: str = "a language model"
    """Which one it is, so that what it said can be found again."""
    voices: int = 1
    """How often it is asked the same at most, until more than half of that agree.  1 if its first word counts."""
    usage: Usage | None = None
    """What the last answer took, if it is known."""

    def note(self, call: Call) -> None:
        """Is told of every call, once it is clear whether the answer can be used.  Most models do not care."""

    @abc.abstractmethod
    def answer(self, prompt: Prompt, schema: dict[str, typing.Any]) -> typing.Any:
        """
        :raises UnreachableError: if nobody answers, whatever is asked.
        :raises UnreadableError: if the answer cannot be read.
        :raises DescriberError: if there is no answer to this question.
        """


class Contract(core.Contract[Question, Answer], abc.ABC, typing.Generic[Question, Answer]):
    """
    One sort of question about frames.  It adds to that of the core what all questions here have in common: the household that they are about,
    sections in one order, and the vote if a model has several voices.
    """

    attempts = 3
    task: typing.ClassVar[str]
    """What is wanted of the model in this sort of question, in a sentence.  Who it is to be is the same in all of them."""
    rules: typing.ClassVar[tuple[str, ...]] = ()
    """What holds for every answer."""
    may_be_outside: typing.ClassVar[bool] = False
    """Whether it asks for a new frame, which may turn out to have no place in a household."""

    beside: typing.ClassVar[tuple[str, ...]] = ()
    """Fields of the answer that may differ between two answers that come to the same, besides numbers and wording."""
    more_voices: typing.ClassVar[int] = 0
    """How much more often than other questions it is put if the first answers do not agree, because all the others build on it."""
    is_asked_once: typing.ClassVar[bool] = False
    """Whether one voice is enough, because it is a second opinion itself and is held against what was said before."""
    is_separable: typing.ClassVar[bool] = False
    """Whether the answer is a mere list, of which each item is right or wrong by itself."""

    @abc.abstractmethod
    def background(self, question: Question) -> dict[str, str]:
        """What the model has to know, by section.  See :data:`SECTIONS`."""

    def tidied(self, data: typing.Any) -> typing.Any:
        return tidied(data)

    def vote(self, answers: list[typing.Any]) -> Vote:
        """Several answers to the same question, held against each other."""
        return Vote(answers=tuple(answers), beside=self.beside, is_separable=self.is_separable)

    def system(self) -> str:
        conventions, rules = (_listed(lines) for lines in (CONVENTIONS, self.rules))
        return f"<role>\n{WHO} {self.task}\n</role>\n\n<scope>\n{SCOPE}\n</scope>\n\n<conventions>\n{conventions}\n</conventions>" + (
            f"\n\n<rules>\n{rules}\n</rules>" if rules else ""
        )

    def prompt(self, question: Question) -> Prompt:
        return Prompt(
            system=self.system(),
            sections=in_order({**self.background(question), REQUEST: self.request(question)}),
            title=f"{type(self).__name__}: {self.subject(question)}",
        )

    def question(self, about: Question) -> PromptQuestion:
        return PromptQuestion.of(self.prompt(about), self.schema(about))

    def once_more(self, question: PromptQuestion, data: typing.Any, problems: Sequence[str]) -> PromptQuestion:
        return PromptQuestion.of(with_complaint(question.prompt, data, problems), question.form)


def in_order(sections: dict[str, str]) -> dict[str, str]:
    """
    The sections of a question in the order that all questions have.

    :raises ValueError: if there is one that no other question would know.
    """
    if strange := [name for name in sections if not name.startswith(KNOWN) and name not in SECTIONS]:
        raise ValueError(f"No question has a section {', '.join(strange)}. There are {KNOWN}... and {', '.join(SECTIONS)}.")
    return dict(sorted(sections.items(), key=lambda one: SECTIONS.index(one[0]) if one[0] in SECTIONS else -1))


def _listed(lines: tuple[str, ...]) -> str:
    return "\n".join(f"- {inspect.cleandoc(line)}" for line in lines)


def tidied(data: typing.Any, name: str = "") -> typing.Any:
    """
    An answer with every condition in it spelled in the one way that everybody looks for, and without a least and a most of
    what is no number.  They say nothing there, so they are no reason to ask again.  Confidences are brought to the steps that
    were asked for, and numbers to two digits.
    """
    if isinstance(data, dict):
        if isinstance(data.get("value"), bool | str):
            data = {key: value for key, value in data.items() if key not in ("least", "most")}
        return {key: tidied(value, key) for key, value in data.items()}
    if isinstance(data, list):
        return [tidied(item) for item in data]
    if isinstance(data, int | float) and not isinstance(data, bool):
        if name == "confidence" and 0 <= data <= 1:
            return min(CONFIDENCES, key=lambda step: (abs(step - data), step))
        return type(data)(f"{data:.2g}") if isinstance(data, float) else data
    return canonical(data) if name in CONDITIONS and isinstance(data, str) else data


def ask(
    model: LanguageModel | core.Model,
    contract: Contract[Question, Answer],
    question: Question,
    attempts: int | None = None,
    is_inside: bool = False,
) -> Answer:
    """
    Put a question, and put it again with what was wrong until the answer keeps the contract.  If the model has several
    voices, that is done until most of them agree in what matters.

    :param is_inside: whether it is settled that what is asked about has a place in a household, so that nobody can say otherwise.
    :raises DescriberError: if it never does.
    """
    model = spoken(model)
    accepted: list[typing.Any] = []
    failures: list[DescriberError] = []
    voices = 1 if contract.is_asked_once or model.voices == 1 else model.voices + contract.more_voices
    for voice in range(1, voices + 1):
        try:
            accepted.append(_ask_one(model, contract, question, attempts, voice, is_inside))
        except UnreachableError:
            if not accepted:
                raise
            break
        except DescriberError as failure:
            failures.append(failure)
        if len(failures) * 2 > voices or contract.vote(accepted).is_settled(voices):
            break
    if len(failures) > len(accepted):
        raise failures[0]
    vote, schema = contract.vote(accepted), contract.schema(question)
    if len(accepted) > 1 and not violations(schema, merged := vote.merged()):
        answer = contract.read(question, merged)
        if not contract.check(question, answer):  # what most say of one thing need not go with what they say of another
            return answer
    return contract.read(question, vote.typical())


def with_complaint(prompt: Prompt, answer: typing.Any, problems: Sequence[str]) -> Prompt:
    """
    The same question with the answer that was wrong, so that what was right about it is not lost and no earlier
    mistake comes back.
    """
    if answer is not None:
        prompt = prompt.with_section("your_last_answer", json.dumps(answer, ensure_ascii=False))
    complaint = "\n".join(f"- {problem}" for problem in problems)
    if answer is not None:
        complaint += "\nCorrect this everywhere in your last answer, and leave the rest of it as it is."
    return prompt.with_section("problems_with_your_last_answer", complaint)


class _Put(core.Contract[Question, Answer], typing.Generic[Question, Answer]):
    """A contract as it is put one time."""

    def __init__(self, contract: Contract[Question, Answer], voice: int, is_inside: bool):
        self._contract, self._voice = contract, voice
        self._may_be_outside = contract.may_be_outside and not is_inside

    @property
    def name(self) -> str:
        return self._contract.name

    def subject(self, question: Question) -> str:
        return self._contract.subject(question)

    def request(self, question: Question) -> str:
        return self._contract.request(question)

    def question(self, question: Question) -> PromptQuestion:
        prompt = dataclasses.replace(self._contract.prompt(question), voice=self._voice)
        return PromptQuestion.of(prompt, self.schema(question))

    def once_more(self, question: PromptQuestion, data: typing.Any, problems: Sequence[str]) -> PromptQuestion:
        return self._contract.once_more(question, data, problems)

    def schema(self, question: Question) -> dict[str, typing.Any]:
        schema = self._contract.schema(question)
        return with_way_out(schema) if self._may_be_outside else schema

    def tidied(self, data: typing.Any) -> typing.Any:
        return self._contract.tidied(data)

    def read(self, question: Question, data: typing.Any) -> Answer:
        return self._contract.read(question, data)

    def check(self, question: Question, answer: Answer) -> list[str]:
        return self._contract.check(question, answer)

    def judge(self, question: Question, data: typing.Any) -> tuple[typing.Any, list[str]]:
        outside = data.get(OUTSIDE) if self._may_be_outside and isinstance(data, dict) else None
        if isinstance(outside, str) and outside:
            raise OutsideError(f"{self.subject(question)} has no place in a household: {outside}")
        if outside == "":  # nothing speaks against it
            data = {name: value for name, value in data.items() if name != OUTSIDE}
        return super().judge(question, data)


class _Asked(core.Model):
    """A model of this system, as the core asks it."""

    def __init__(self, model: LanguageModel):
        self._model, self.name = model, model.name

    def answer(self, question: PromptQuestion) -> tuple[typing.Any, Usage | None]:
        answer = self._model.answer(question.prompt, dict(question.form))
        return answer, self._model.usage

    def note(self, call: Call) -> None:
        self._model.note(call)


class Spoken(LanguageModel):
    """A model of the core, such as one that another system uses too, as this system asks it."""

    def __init__(self, model: core.Model):
        self._model, self.name = model, model.name

    def answer(self, prompt: Prompt, schema: dict[str, typing.Any]) -> typing.Any:
        self.usage = None
        try:
            answer, self.usage = self._model.answer(PromptQuestion.of(prompt, schema))
        except core.NobodyThere as error:
            raise UnreachableError(str(error)) from error
        except core.Unreadable as error:
            raise UnreadableError(*error.problems) from error
        except core.NoAnswer as error:
            raise DescriberError(str(error)) from error
        return answer

    def note(self, call: Call) -> None:
        self._model.note(call)


def spoken(model: LanguageModel | core.Model) -> LanguageModel:
    """Any model, in the form that this system asks it in."""
    return Spoken(model) if isinstance(model, core.Model) else model


def _ask_one(
    model: LanguageModel, contract: Contract[Question, Answer], question: Question, attempts: int | None, voice: int, is_inside: bool
) -> typing.Any:
    """The data of an answer that keeps the contract."""
    settled = core.settle(_Asked(model), _Put(contract, voice, is_inside), question, attempts=attempts or contract.attempts)
    if settled.failure and not settled.failure.is_worth_another_try:
        raise settled.failure
    if settled.problems:
        raise DescriberError(f"No usable description of {contract.subject(question)}: {' '.join(settled.problems)}")
    return settled.data
