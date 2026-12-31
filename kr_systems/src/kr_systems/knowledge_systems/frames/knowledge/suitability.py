"""
What is really of use for a role of an action, which is less than what can play it.  A mug is a vessel, and a vessel can play the
container of frying, but nobody fries in a mug.  What an action says of that comes first.  Otherwise the state that it changes tells:
only what is cut or whole can be cut.

This is advice.  What somebody asked for or was seen to do is not refused for it.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.applicable_states import NEEDED_FOR
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item, Robot, Surface
from kr_systems.knowledge_systems.frames.frame_classes.expressions import parse
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.generated import ActionDescription, GeneratedAction
from kr_systems.knowledge_systems.frames.knowledge.checks import role_kinds

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase

ANYTHING: tuple[type[Frame], ...] = (Entity, Item, Surface, Robot)
"""A role that takes these and says no more is open to everything, and says nothing about the thing."""


@dataclass(frozen=True, kw_only=True)
class Suited:
    """What is of use for one role, either by its family or by a state that applies to it."""

    families: tuple[str, ...] = ()
    state: str | None = None

    def takes(self, knowledge: KnowledgeBase, kind: str) -> bool:
        """Whether such a thing is one of them, as far as is known."""
        if any(knowledge.is_a_on_file(kind, family) for family in self.families):
            return True
        return self.state is not None and NEEDED_FOR[self.state] in knowledge.applicable_states(knowledge.kind(kind))

    def rules_out(self, knowledge: KnowledgeBase, kind: str) -> bool:
        """Whether it is none of them.  Of something that is only known to be a vessel or an item, nobody can tell: it may be a pan."""
        if self.takes(knowledge, kind) or knowledge.kind(kind) in ANYTHING or knowledge.is_bare(kind):
            return False
        return not any(knowledge.is_a_on_file(family, kind) for family in self.families)

    def __str__(self) -> str:
        if self.state:
            return f"what can be {self.state.replace('_', ' ')} or not"
        return " or ".join(self.families)


def suited_for(knowledge: KnowledgeBase, action: type[Action]) -> dict[str, Suited]:
    """For every role of an action that is not open to everything, what is of use for it."""
    described = action.described_by if issubclass(action, GeneratedAction) else None
    said = {role.name: role.fits for role in described.roles if role.fits} if described else {}
    found = {}
    for role, accepted in role_kinds(action).items():
        if role in said:
            found[role] = Suited(families=said[role])
        elif accepted not in ANYTHING:
            found[role] = Suited(families=(accepted.__name__,))
        elif described and (state := state_changed(described, role)):
            found[role] = Suited(state=state)
    return found


def state_changed(described: ActionDescription, role: str) -> str | None:
    """The state of who plays a role that the action is about, if it is one that does not apply to everything."""
    changed = (parse(aspect.slot) for aspect in described.after)
    return next((slot.slot for slot in changed if slot.role == role and slot.slot in NEEDED_FOR), None)
