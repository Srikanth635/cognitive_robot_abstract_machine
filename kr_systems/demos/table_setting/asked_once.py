"""
Asks a paid model only what no earlier run has asked, so that repeating a run is free::

    AskedOnce(model=Claude(...), folder=Path("answers"))

Each question that is put for the first time is a line in ``calls.jsonl``, with its tokens.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kr_systems.knowledge_core.contracts import Call, Model, Question, Usage
from kr_systems.knowledge_core.errors import NoAnswer, NobodyThere


@dataclass(kw_only=True)
class AskedOnce(Model):
    """
    Keeps every answer in a file of its own, so that several runs can share a folder.

    If a run puts the same question again, that is another question, since some systems
    ask several times to see whether the answers agree.
    """

    model: Model
    """
    Who is asked what is not in the folder.
    """

    folder: Path
    """
    Where the answers are kept.
    """

    may_ask: bool = True
    """
    Whether anything new may be asked. If not, nothing is spent.
    """

    _times: Counter[str] = field(default_factory=Counter, init=False, repr=False)
    """
    How often this run has put each question.
    """

    def __post_init__(self) -> None:
        self.name = self.model.name
        self.folder.mkdir(parents=True, exist_ok=True)

    def answer(self, question: Question) -> tuple[Any, Usage | None]:
        written = json.dumps(
            [question.system, question.text, question.form], ensure_ascii=False
        )
        digest = hashlib.sha256(written.encode()).hexdigest()[:16]
        self._times[digest] += 1
        kept = self.folder / f"{digest}_{self._times[digest]}.json"
        if kept.exists():
            return json.loads(kept.read_text(encoding="utf-8"))["answer"], None
        about = {"subject": question.subject, "characters": len(written)}
        if not self.may_ask:
            self._log(**about, outcome="not asked")
            raise NobodyThere("Nothing new may be asked in this run.")
        try:
            answer, usage = self.model.answer(question)
        except NoAnswer as error:
            self._log(**about, outcome=str(error)[:200])
            raise
        self._log(**about, outcome="answered", read=usage.read, written=usage.written)
        whole = json.dumps(
            {"subject": question.subject, "answer": answer}, ensure_ascii=False
        )
        unfinished = kept.with_suffix(f".{os.getpid()}")
        unfinished.write_text(whole, encoding="utf-8")
        unfinished.replace(kept)
        return answer, usage

    def note(self, call: Call) -> None:
        """
        Passes on what became of the last answer.
        """
        self.model.note(call)

    def _log(self, **about: Any) -> None:
        """
        Writes down one question that no run had put before.
        """
        now = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
        with (self.folder / "calls.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps({"time": now, **about}, ensure_ascii=False) + "\n")
