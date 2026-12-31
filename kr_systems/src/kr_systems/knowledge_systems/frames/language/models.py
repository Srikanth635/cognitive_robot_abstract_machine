"""
The language models that contracts are put to.
"""

from __future__ import annotations

import collections
import datetime
import hashlib
import json
import typing
from dataclasses import dataclass
from pathlib import Path

import kr_systems as core
from kr_systems.models import DEFAULT_MODEL

from kr_systems.knowledge_systems.frames.boundary.files import read_json, write_json
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import DescriberError, FileError
from kr_systems.knowledge_systems.frames.frame_classes.records import pack
from kr_systems.knowledge_systems.frames.language.contracts import Call, LanguageModel, Prompt, Spoken, spoken

if typing.TYPE_CHECKING:
    import anthropic


@dataclass(kw_only=True)
class Claude(Spoken):
    """Claude as the core asks it, with the errors of this system."""

    client: anthropic.Anthropic
    model: str = DEFAULT_MODEL
    effort: str = "medium"
    patience: float = 120.0
    """How many seconds to wait for an answer.  A robot stands still meanwhile."""

    def __post_init__(self) -> None:
        super().__init__(core.Claude(client=self.client, model=self.model, effort=self.effort, patience=self.patience))

    def answer(self, prompt: Prompt, schema: dict[str, typing.Any]) -> typing.Any:
        for setting in ("model", "effort", "patience"):  # somebody may have changed one since
            setattr(self._model, setting, getattr(self, setting))
        return super().answer(prompt, schema)


@dataclass(kw_only=True)
class Recorded(LanguageModel):
    """
    Remembers answers in a file, so that a run can be repeated exactly, without asking and
    without a key.
    """

    path: Path
    model: LanguageModel | None = None
    """Who to ask about what is not in the file.  Without one, that is an error."""

    def __post_init__(self) -> None:
        self._answers = read_json(self.path) if self.path.exists() else {}
        self.name = self.model.name if self.model else f"answers in {self.path.name}"

    def answer(self, prompt: Prompt, schema: dict[str, typing.Any]) -> typing.Any:
        again = [prompt.voice] if prompt.voice > 1 else []
        question = json.dumps([prompt.system, str(prompt), schema, *again], sort_keys=True)
        key = hashlib.sha256(question.encode()).hexdigest()
        self.usage = None
        if key not in self._answers:
            if self.model is None:
                raise DescriberError(f"{self.path.name} has no answer to this: {prompt.sections['request']}")
            answer = self.model.answer(prompt, schema)
            self.usage = self.model.usage
            self._answers[key] = {"request": prompt.sections["request"], "answer": answer}
            write_json(self.path, self._answers)
        return self._answers[key]["answer"]


@dataclass(kw_only=True)
class Prepared(LanguageModel):
    """
    Reads out answers that a person wrote, in place of a model, so that everything a model is asked can be tried without
    one.  What it says is examined like the word of any model.
    """

    path: Path = Path(__file__).with_name("prepared_answers.json")
    name: str = "answers written by hand, no model"

    def __post_init__(self) -> None:
        self._answers = read_json(self.path)

    def answer(self, prompt: Prompt, schema: dict[str, typing.Any]) -> typing.Any:
        if prompt.title not in self._answers:
            raise DescriberError(f"No answer was prepared to {prompt.title}.")
        return self._answers[prompt.title]


@dataclass(kw_only=True)
class Journal(LanguageModel):
    """
    Writes down every call to another model, one line of JSON for each: when it was, what was asked, how long it
    took and how many tokens, what was wrong with the answer, and the answer itself.
    """

    path: Path
    model: LanguageModel

    def __post_init__(self) -> None:
        """
        :raises FileError: if nothing can be written there.
        """
        self.name = self.model.name
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.open("a").close()
        except OSError as error:
            raise FileError(f"{self.path} cannot be written: {error.strerror}.") from error

    def answer(self, prompt: Prompt, schema: dict[str, typing.Any]) -> typing.Any:
        self.usage = None
        answer = self.model.answer(prompt, schema)
        self.usage = self.model.usage
        return answer

    def note(self, call: Call) -> None:
        self.model.note(call)
        now = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"time": now, **pack(call)}) + "\n")


VOICES = 3
"""How often the same is asked at most, unless somebody wants something else."""


@dataclass(kw_only=True)
class Agreeing(LanguageModel):
    """Another model, whose word only counts if it says the same again."""

    model: LanguageModel
    voices: int = VOICES
    """How often it is asked the same at most.  Once more than half of that agree, it is not asked again."""

    def __post_init__(self) -> None:
        self.name = self.model.name

    def answer(self, prompt: Prompt, schema: dict[str, typing.Any]) -> typing.Any:
        self.usage = None
        answer = self.model.answer(prompt, schema)
        self.usage = self.model.usage
        return answer

    def note(self, call: Call) -> None:
        self.model.note(call)


def steady(model: LanguageModel | core.Model) -> LanguageModel:
    """
    The same model, asked until two answers agree in what matters, unless it is set already how often it is asked.  No setting of a
    language model makes it say the same again, so this is what everybody gets who does not ask for anything else.
    """
    return model if isinstance(model, Agreeing) else Agreeing(model=spoken(model))


def summary(path: Path) -> str:
    """
    What a :class:`Journal` has in it, in a few lines.

    :raises FileError: if it is damaged.
    """
    try:
        calls = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        asked = collections.Counter(call["contract"].removesuffix("Contract").lower() for call in calls)
        paid = [call["usage"] for call in calls if call["usage"]]
        again = sum(call["attempt"] > 1 for call in calls)
        refused = sum(bool(call["problems"]) for call in calls)
        read, written = (sum(usage[side] for usage in paid) for side in ("read", "written"))
        seconds = sum(call["seconds"] for call in calls)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise FileError(f"{path} is no log of model calls, or a damaged one: {error!r}.") from error
    about = ", ".join(f"{name} {number}" for name, number in asked.most_common())
    return (
        f"{path}: {len(calls)} calls to the model ({about or 'none'}), {again} of them asked again, {refused} answers "
        f"that could not be used, {read:,} tokens read and {written:,} written, {seconds:.0f} seconds."
    )
