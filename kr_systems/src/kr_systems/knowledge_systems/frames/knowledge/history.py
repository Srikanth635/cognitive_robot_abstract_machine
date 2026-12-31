"""
What happened to the frames in a knowledge base, one entry for every change.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class Entry:
    number: int
    frame: str
    """The name it had then."""
    change: str
    because: str = ""
    """The input that led to it, if any did."""
    before: dict[str, typing.Any] | None = None
    """The description that was replaced or given up, if there was one."""

    def __str__(self) -> str:
        because = f" ({self.because!r})" if self.because else ""
        return f"{self.number}. {self.frame}: {self.change}{because}"


@dataclass(frozen=True, kw_only=True)
class Case:
    """One frame that covered two sorts of things, which can be told apart by the value of a slot."""

    general: str
    slot: str
    limit: float
    below: str
    above: str

    def of(self, value: float) -> str:
        return self.below if value < self.limit else self.above


@dataclass(frozen=True, kw_only=True)
class Distinct:
    """Two frames that look alike, and are not the same all the same."""

    one: str
    other: str
