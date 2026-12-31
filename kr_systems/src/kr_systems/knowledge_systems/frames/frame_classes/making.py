"""
What frames need from whoever makes instances of them.  They depend only on this, and the imagination provides it.
"""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
    from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame

AnyFrame = typing.TypeVar("AnyFrame")


class ActionSource(typing.Protocol):
    def action_or_new(self, name: str, goal: typing.Any = None) -> type[Action]: ...


class Maker(typing.Protocol):
    """Makes instances of frames, with what is typical in every slot that is not given."""

    knowledge: ActionSource

    def make(self, kind: type[AnyFrame], **roles: Frame) -> AnyFrame: ...
