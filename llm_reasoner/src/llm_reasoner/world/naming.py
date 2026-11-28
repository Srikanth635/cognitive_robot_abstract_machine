"""
How the individuals of a world are named: by handles that stay the same across
questions.
"""

from __future__ import annotations

import weakref
from collections import Counter
from dataclasses import dataclass, field

from typing_extensions import Any

from llm_reasoner.world.exceptions import ExpiredHandle, UnknownHandle


# %% handles
@dataclass(kw_only=True)
class HandleRegistry:
    """
    Gives individuals handles that stay the same across questions, such as ``Cup#1``,
    without keeping an individual alive: a handle outlives its individual only to say
    that it has expired.
    """

    kind_separator: str = "#"
    """
    What separates the kind of an individual from its number in a handle.
    """

    handles_by_identity: dict[int, str] = field(default_factory=dict, init=False)
    """
    The handle of every live individual given one, by object identity.
    """

    individuals_by_handle: dict[str, weakref.ref] = field(
        default_factory=dict, init=False
    )
    """
    The individual every handle was given to, held weakly.
    """

    handles_given_per_kind: Counter[str] = field(default_factory=Counter, init=False)
    """
    How many handles each kind has been given, by the kind's name.
    """

    def handle_of(self, *, individual: Any) -> str:
        """
        :param individual: An individual of the world.
        :return: Its handle, given out on first asking and the same ever after.
        """
        identity = id(individual)
        if identity in self.handles_by_identity:
            return self.handles_by_identity[identity]
        kind_name = type(individual).__name__
        self.handles_given_per_kind[kind_name] += 1
        handle = (
            f"{kind_name}{self.kind_separator}{self.handles_given_per_kind[kind_name]}"
        )
        self.handles_by_identity[identity] = handle
        self.individuals_by_handle[handle] = weakref.ref(
            individual, lambda _: self.handles_by_identity.pop(identity, None)
        )
        return handle

    def is_live(self, *, handle: str) -> bool:
        """
        :param handle: A handle.
        :return: Whether it was given to an individual that still exists.
        """
        return (
            handle in self.individuals_by_handle
            and self.individuals_by_handle[handle]() is not None
        )

    def individual_of(self, *, handle: str) -> Any:
        """
        :param handle: A handle.
        :return: The individual it was given to.
        :raises UnknownHandle: When the handle was never given out.
        :raises ExpiredHandle: When its individual no longer exists.
        """
        error = self.naming_error(handle=handle)
        if error is not None:
            raise error
        return self.individuals_by_handle[handle]()

    def naming_error(self, *, handle: str) -> UnknownHandle | ExpiredHandle | None:
        """
        :param handle: A handle.
        :return: Why the handle names no individual, as the error reading it back
            raises; ``None`` when it names one.
        """
        if handle not in self.individuals_by_handle:
            return UnknownHandle(
                handle=handle, kind_name=self._kind_name_written_in(handle=handle)
            )
        if self.individuals_by_handle[handle]() is None:
            return ExpiredHandle(handle=handle)
        return None

    def _kind_name_written_in(self, *, handle: str) -> str | None:
        """
        :param handle: A handle, or text offered as one.
        :return: The name of the kind it is written for, or ``None`` when it is not
            written as handles are.
        """
        kind_name, separator, _ = handle.partition(self.kind_separator)
        return kind_name if separator and kind_name else None
