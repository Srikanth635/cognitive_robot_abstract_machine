"""
What a prompt says beyond the query itself: the task the caller pursues, and what each
candidate of a slot is.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.entity_query_language.verbalization.rendering.source_documentation import (
    first_docstring_line,
)
from typing_extensions import Any

from llm_reasoner.prompt_structure import PromptBlock
from llm_reasoner.resolver.prompt_format import PromptSection


# %% intent
@dataclass(frozen=True, kw_only=True)
class Task:
    """
    What the caller is trying to achieve: intent the query does not carry, and which
    decides values no state of the world settles.
    """

    goal: str
    """
    What the caller is trying to achieve, in plain language.
    """

    constraints: str = ""
    """
    Preferences or restrictions the caller wants respected.
    """

    trials_worth: int | None = None
    """
    How many trials in hypothetical worlds resolving one query for the task is worth to
    the caller; ``None`` when the caller sets no number.
    """

    def block(self) -> PromptBlock:
        """
        :return: The task as a section of a prompt.
        """
        parts = [part.strip() for part in (self.goal, self.constraints) if part.strip()]
        return PromptBlock(section=PromptSection.TASK, body="\n\n".join(parts))


# %% candidate description
@dataclass(frozen=True, kw_only=True)
class ReprCandidateRenderer:
    """
    Describes a candidate of a slot to the model: an individual by its type name and
    representation, a kind by its name and what its docstring opens with.
    """

    max_length: int = 160
    """
    The longest description of an individual, beyond which it is cut.
    """

    truncation_mark: str = "…"
    """
    What ends a description that was cut.
    """

    def render(self, *, candidate: Any) -> str:
        """
        :param candidate: An individual or a kind a slot may be answered with.
        :return: Its description; lines after the first continue it.
        """
        if isinstance(candidate, type):
            return self._kind_description(kind=candidate)
        text = f"{type(candidate).__name__}  {candidate!r}"
        if len(text) <= self.max_length:
            return text
        return text[: self.max_length - len(self.truncation_mark)] + (
            self.truncation_mark
        )

    @staticmethod
    def _kind_description(*, kind: type) -> str:
        """
        :param kind: A class offered as a candidate.
        :return: Its name and the first line of its docstring, which is what tells one
            kind from another.
        """
        first_line = first_docstring_line(kind)
        if first_line is None:
            return kind.__name__
        return f"{kind.__name__}  {first_line}"
