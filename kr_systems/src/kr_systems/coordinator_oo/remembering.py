"""
The model that is lent to a system. A system that asks the same in every step gets the
answer that it was content with before, without anybody being asked.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum

from kr_systems.knowledge_core import Learned, Model
from typing_extensions import TYPE_CHECKING, Any

from kr_systems.coordinator_oo.exceptions import NoUsefulAnswerBefore

if TYPE_CHECKING:
    from kr_systems.knowledge_core import Usage
    from kr_systems.knowledge_core.contracts import Call, Question


class KeptAnswers(StrEnum):
    """
    The parts of the file that the answers are kept in.
    """

    ANSWERS = "answers"
    """
    What a system could use.
    """

    NO_USE = "no use"
    """
    What it could not use, however often it asked.
    """


@dataclass(kw_only=True)
class GivenAnswer:
    """
    What a model has just answered, until the system says whether it can use it.
    """

    key: str
    """
    What the answer is kept by.
    """

    wanted: str
    """
    What was asked, without what was known.
    """

    answer: Any
    """
    The answer as data.
    """


@dataclass(kw_only=True)
class Remembering(Model):
    """
    Another model, whose answers are kept.

    A question that is put several times on purpose gets the first, the second and the
    third answer from before. If no answer was of use, there is none the next time.
    """

    model: Model
    """
    The model that is really asked.
    """

    kept: Learned
    """
    Where the answers are kept.
    """

    system: str
    """
    The name of the system that the model is lent to.
    """

    name: str = field(init=False)
    """
    The name of the model that is really asked.
    """

    asked: list[str] = field(default_factory=list, init=False)
    """
    What the model was really asked, by what it was about.
    """

    _times: Counter[str] = field(default_factory=Counter, init=False, repr=False)
    """
    How often each question was put.
    """

    _last: GivenAnswer | None = field(default=None, init=False, repr=False)
    """
    The answer that the system has not looked at yet.
    """

    _refused: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    """
    By question, the last answer that the system could not use.
    """

    def __post_init__(self) -> None:
        """
        Goes by the name of the model that is asked.
        """
        self.name = self.model.name

    def answer(self, question: Question) -> tuple[Any, Usage | None]:
        written = json.dumps(
            [question.system, question.text, question.form], ensure_ascii=False
        )
        digest = hashlib.sha256(written.encode()).hexdigest()[:16]
        self._times[digest] += 1
        times = self._times[digest]
        key = f"{self.system}: {question.subject}, time {times} [{digest}]"
        # what is asked comes last in the text, behind what is known and before an
        # earlier answer that was wrong
        text = question.text.partition("\n\n<earlier_answer>")[0].rpartition("\n\n")[2]
        wanted = f"{self.system}: {question.subject}: {text}"
        self._last = None
        if wanted in self.kept[KeptAnswers.NO_USE]:
            raise NoUsefulAnswerBefore(
                system_name=self.system, subject=question.subject
            )
        entry = self.kept[KeptAnswers.ANSWERS].get(key)
        if entry is not None:
            return entry["answer"], None
        self.asked.append(question.subject)
        answer, usage = self.model.answer(question)
        copied = json.loads(json.dumps(answer))
        self._last = GivenAnswer(key=key, wanted=wanted, answer=copied)
        return answer, usage

    def note(self, call: Call) -> None:
        """
        Keeps the answer to the last question once it is known whether it was of use.
        """
        self.model.note(call)
        if self._last is None:
            return
        given, self._last = self._last, None
        if call.problems:
            self._refused[given.wanted] = given.answer
            return
        self._refused.pop(given.wanted, None)
        self.kept.note(KeptAnswers.ANSWERS, given.key, given.answer, self.name)

    def keep_what_was_no_use(self) -> None:
        """
        Notes that the system had something to say all the same. Then there is no use in
        asking again and again what no model answers in a way that it can use.
        """
        for wanted, answer in self._refused.items():
            self.kept.note(KeptAnswers.NO_USE, wanted, answer, self.name)
        self._refused.clear()
