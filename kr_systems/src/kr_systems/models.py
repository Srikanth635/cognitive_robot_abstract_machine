"""Who can be asked: Claude, answers from a file, or answers that somebody prepared.  Nothing here knows what the questions are about."""

from __future__ import annotations

import datetime
import hashlib
import json
import typing
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

from kr_systems.contracts import Call, Model, Question, Usage
from kr_systems.errors import DamagedFile, NoAnswer, NobodyThere, Unreadable
from kr_systems.learned import write_json

if typing.TYPE_CHECKING:
    import anthropic

DEFAULT_MODEL = "claude-haiku-5-5"

ABOUT_THE_QUESTION = (400, 413, 422)
"""Status codes that say something about one question.  After any other, the next one would fare no better."""
TOO_LARGE = "compiled grammar is too large"
"""What the API says of a form that it cannot enforce.  The limit is lower for Haiku than for Sonnet."""
ONLY_JSON = "Answer with one JSON object and nothing else. It has to follow this JSON schema:"


@dataclass(kw_only=True)
class Claude(Model):
    """
    Claude through the API of Anthropic::

        Claude(client=anthropic.Anthropic())                                # Haiku 5.5
        Claude(client=anthropic.Anthropic(), model="claude-sonnet-5-6")
    """

    client: anthropic.Anthropic
    model: str = DEFAULT_MODEL
    effort: str = "medium"
    patience: float = 120.0
    """How many seconds to wait for an answer.  A robot stands still meanwhile."""

    def __post_init__(self) -> None:
        self.name = self.model
        self._in_words: set[str] = set()
        """The forms that are too large for the API to enforce with this model, so that they are written into the question."""

    def answer(self, question: Question) -> tuple[typing.Any, Usage]:
        form = json.dumps(question.form, sort_keys=True)
        if form not in self._in_words:
            try:
                return self._answer(question, is_enforced=True)
            except NoAnswer as error:
                if TOO_LARGE not in str(error):
                    raise
            self._in_words.add(form)
        return self._answer(question, is_enforced=False)

    def _answer(self, question: Question, is_enforced: bool) -> tuple[typing.Any, Usage]:
        """
        :param is_enforced: whether the API sees to the form.  Otherwise the model is only told of it, and whoever asked checks it.
        """
        import anthropic

        output: dict[str, typing.Any] = {"effort": self.effort}
        text = question.text
        if is_enforced:
            output["format"] = {"type": "json_schema", "schema": dict(question.form)}
        else:
            text += f"\n\n{ONLY_JSON}\n{json.dumps(question.form)}"
        # if Haiku declines a question, no other model can take over on the server
        fallback: dict[str, typing.Any] = (
            {}
            if self.model.startswith("claude-haiku")
            else {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        )
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=question.system,
                output_config=output,
                messages=[{"role": "user", "content": text}],
                timeout=self.patience,
                **fallback,
            )
        except anthropic.APIStatusError as error:
            kind = NoAnswer if error.status_code in ABOUT_THE_QUESTION else NobodyThere
            raise kind(f"The Claude API refused the question ({error.status_code}): {error.message}") from error
        except anthropic.APIConnectionError as error:
            raise NobodyThere(f"The Claude API could not be reached: {error}") from error
        except TypeError as error:  # how the SDK reports that it found no credentials
            raise NobodyThere(str(error)) from error
        if response.stop_reason == "schema_enforcement_failed":
            raise Unreadable("The answer did not have the agreed form (schema_enforcement_failed).")
        if response.stop_reason != "end_turn":
            raise NoAnswer(f"Claude gave no usable answer: {response.stop_reason}.")
        said = next((block.text for block in reversed(response.content) if block.type == "text"), "")
        try:
            data = json.loads(said if is_enforced else said[said.find("{") : said.rfind("}") + 1])
        except json.JSONDecodeError as error:
            raise Unreadable(f"The answer was no JSON: {error}.") from error
        return data, Usage(read=response.usage.input_tokens, written=response.usage.output_tokens)


@dataclass(kw_only=True)
class Prepared(Model):
    """
    Reads out answers that somebody wrote down, so that everything can be tried without a model.  They are checked like those of any other.
    """

    answers: Mapping[str, typing.Any]
    """By the subject of the question, such as ``thing Vase``.  A list is given out one after the other, and its last one again and again."""
    name: str = "prepared answers"
    asked: list[Question] = field(default_factory=list)

    def answer(self, question: Question) -> tuple[typing.Any, Usage]:
        before = sum(each.subject == question.subject for each in self.asked)
        self.asked.append(question)
        if question.subject not in self.answers:
            raise NoAnswer(f"No answer was prepared for {question.subject}.")
        answer = self.answers[question.subject]
        return (answer[min(before, len(answer) - 1)] if isinstance(answer, list) else answer), Usage()


@dataclass(kw_only=True)
class Recorded(Model):
    """Remembers answers in a file, so that a run can be repeated exactly, without asking and without a key."""

    path: Path
    model: Model | None = None
    """Who to ask about what is not in the file.  Without one, there is no answer to that."""

    def __post_init__(self) -> None:
        """:raises DamagedFile: if the file cannot be read."""
        self.path = Path(self.path)
        try:
            self._answers = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        except (OSError, ValueError) as error:
            raise DamagedFile(f"{self.path} holds no recorded answers: {error}.") from error
        self.name = self.model.name if self.model else f"answers in {self.path.name}"

    def answer(self, question: Question) -> tuple[typing.Any, Usage | None]:
        written = json.dumps([question.system, question.text, question.form], sort_keys=True)
        key, usage = hashlib.sha256(written.encode()).hexdigest(), None
        if key not in self._answers:
            if self.model is None:
                raise NoAnswer(f"{self.path.name} has no answer about {question.subject}.")
            answer, usage = self.model.answer(question)
            self._answers[key] = {"subject": question.subject, "answer": answer}
            write_json(self.path, self._answers)
        return self._answers[key]["answer"], usage


@dataclass(kw_only=True)
class Journal(Model):
    """Writes down every call to another model, one line of JSON for each, with what was wrong with the answer and the answer itself."""

    path: Path
    model: Model

    def __post_init__(self) -> None:
        self.path, self.name = Path(self.path), self.model.name
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def answer(self, question: Question) -> tuple[typing.Any, Usage | None]:
        return self.model.answer(question)

    def note(self, call: Call) -> None:
        self.model.note(call)
        now = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"time": now, **asdict(call)}, ensure_ascii=False) + "\n")
