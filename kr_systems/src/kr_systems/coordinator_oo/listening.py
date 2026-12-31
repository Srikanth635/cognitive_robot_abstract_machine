"""
Systems that look on while a plan is tried out, and write down what they would have
changed.

A listener has no say. What it notes is not read by a model, by a guard, or by whoever
decides, and if it breaks, the plan goes on without it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from typing_extensions import Any


@dataclass(eq=False, kw_only=True)
class Note(ABC):
    """
    What a listener noticed about one action.
    """

    listener: str
    """
    The name of the listener.
    """

    action: str
    """
    The action, in words.
    """

    @property
    @abstractmethod
    def would_have_changed(self) -> bool | None:
        """
        Whether the plan would have gone another way, or None if the listener could not
        tell.
        """


@dataclass(eq=False, kw_only=True)
class Listener(ABC):
    """
    A system that looks on.
    """

    name: str
    """
    What it is called.
    """

    is_listening: bool = True
    """
    Whether it looks at the plans that begin from now on.
    """

    notes: list[Note] = field(default_factory=list, init=False)
    """
    What it noticed so far.
    """

    def join(self, *, executor: Any) -> None:
        """
        Looks on from now on at what an executor tries, if it listens at all.
        """
        if self.is_listening:
            self._join(executor=executor)

    @abstractmethod
    def _join(self, *, executor: Any) -> None:
        """
        Looks on. It may be called several times for one executor.
        """
