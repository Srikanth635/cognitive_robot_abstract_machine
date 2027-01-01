"""What nobody has said, and what makes no sense.  It is one object for all systems, so that they can stand in one query."""

from __future__ import annotations

import typing
from collections.abc import Iterator
from dataclasses import dataclass

from krrood.exceptions import DataclassException

from kr_systems.errors import KnowledgeError


@dataclass(kw_only=True)
class UnknownHasNoOrder(KnowledgeError, DataclassException, TypeError):
    """Raised when something is asked to be more or less than what is not known, as CRAM does for ``None``."""

    unknown: NotKnown
    """What is not known, or does not apply."""
    compared_with: typing.Any
    """What it was compared with."""

    def error_message(self) -> str:
        return f"A value that is {self.unknown!r} is neither more nor less than {self.compared_with!r}."

    def suggest_correction(self) -> str:
        return "Leave out what is not known before comparing or sorting, such as with `thing.weight != None` as the first condition."


class NotKnown:
    """
    What nobody has said.  In a query it is what ``None`` is in CRAM: ``thing.fragile == None`` finds it, and ``!= None`` leaves it out.
    It is different from every value and not true, and to ask whether it is more or less is an error.
    Whatever is asked of it is not known either.
    """

    def __eq__(self, other: object) -> bool:
        """It is the same as ``None`` and as everything else that is not known."""
        return other is None or isinstance(other, NotKnown)

    def __ne__(self, other: object) -> bool:
        """It is different from every value."""
        return not self == other

    def __contains__(self, other: object) -> bool:
        """Nothing is known to be in it."""
        return False

    def __lt__(self, other: object) -> bool:
        """
        :raises UnknownHasNoOrder: Always.
        """
        raise UnknownHasNoOrder(unknown=self, compared_with=other)

    __le__ = __gt__ = __ge__ = __lt__

    def __hash__(self) -> int:
        return hash(NotKnown)

    def __bool__(self) -> bool:
        return False

    def __iter__(self) -> Iterator[typing.Any]:
        return iter(())

    def __len__(self) -> int:
        """EQL asks for it to see whether a condition such as ``where(thing.fragile)`` is fulfilled."""
        return 0

    def __getattr__(self, name: str) -> NotKnown:
        if name.startswith("_"):
            raise AttributeError(name)
        return self

    def __call__(self, *_: typing.Any) -> NotKnown:
        return self

    def __repr__(self) -> str:
        return "not known"

    def __reduce__(self) -> str:
        """There is only one."""
        return "NOT_KNOWN"


class DoesNotApply(NotKnown):
    """What makes no sense for something, such as the width of water.  In a query it is like what is not known."""

    def __repr__(self) -> str:
        return "does not apply"

    def __reduce__(self) -> str:
        return "DOES_NOT_APPLY"


NOT_KNOWN = NotKnown()
DOES_NOT_APPLY = DoesNotApply()
