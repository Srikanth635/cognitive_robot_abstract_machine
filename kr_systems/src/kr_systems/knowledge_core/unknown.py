"""What nobody has said, and what makes no sense.  It is one object for all systems, so that they can stand in one query."""

from __future__ import annotations

import typing
from collections.abc import Iterator


class NotKnown:
    """
    What nobody has said.  In a query it is what ``None`` is in CRAM: ``thing.fragile == None`` finds it, and ``!= None`` leaves it out.
    Apart from that it is equal to nothing and different from nothing, neither more nor less, and not true, so a query passes over it.
    Whatever is asked of it is not known either.
    """

    def __eq__(self, other: object) -> bool:
        return other is None

    def __ne__(self, other: object) -> bool:
        return False

    __lt__ = __le__ = __gt__ = __ge__ = __contains__ = __ne__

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
