"""What can go wrong here.  The errors of asking a model are special cases of those that all systems share."""

import typing

from kr_systems.knowledge_core import KnowledgeError, NoAnswer, NobodyThere, Unreadable


class FrameError(KnowledgeError):
    """Base class of everything this package raises on purpose."""


class UnknownActionError(FrameError):
    """The instruction asks for something the robot has no skill for."""


class UnknownSituationError(FrameError):
    """There is no frame for what is said to be going on."""


class UnknownFrameError(FrameError):
    """There is no frame of that name."""


class DescriberError(FrameError, NoAnswer):
    """Whoever was asked to describe a new kind gave no usable answer."""

    is_worth_another_try: typing.ClassVar[bool] = False


class UnreachableError(DescriberError, NobodyThere):
    """Whoever was asked did not answer at all, so asking something else is pointless for now."""


class UnreadableError(DescriberError, Unreadable):
    """There was an answer, but not in a form that can be read.  Asking again may help."""

    is_worth_another_try = True


class OutsideError(DescriberError):
    """It has nothing to do with a household, so there will be no frame for it."""


class ContractError(FrameError):
    """Something crossed the border between two parts in a form that was not agreed on."""


class FileError(FrameError):
    """A file with what was learned, or with answers, is damaged or from another version."""


class GaveUp(FrameError):
    """It cannot be told what is meant, or there is nothing that will do."""
