"""What can go wrong in any of the systems.  Each system derives its own errors from these, so that one ``except`` can stand for all."""

from __future__ import annotations

import typing


class KnowledgeError(Exception):
    """Something is wrong with what somebody asked or said."""


class NotDescribed(KnowledgeError, LookupError):
    """A system was asked about an action or an event that nobody has described to it, and the text says why."""


class DamagedFile(KnowledgeError):
    """A file does not hold what it should."""


class NoAnswer(KnowledgeError):
    """There is no usable answer to one question."""

    is_worth_another_try: typing.ClassVar[bool] = True
    """Whether the same question can go better the next time."""

    @property
    def problems(self) -> list[str]:
        """What is wrong, as sentences."""
        return [str(self)]


class Unreadable(NoAnswer):
    """There is an answer, but not in the agreed form."""

    def __init__(self, *problems: str):
        super().__init__(" ".join(problems))
        self._problems = [*problems]

    @property
    def problems(self) -> list[str]:
        return self._problems


class NobodyThere(NoAnswer):
    """Nobody answers, whatever is asked."""

    is_worth_another_try = False
