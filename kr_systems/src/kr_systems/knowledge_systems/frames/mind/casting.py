"""
Gives the roles of an action that somebody spoke of to things, as far as they are known, and else to what is usual.
"""

from __future__ import annotations

import typing

from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Robot, Surface
from kr_systems.knowledge_systems.frames.frame_classes.frame import Status
from kr_systems.knowledge_systems.frames.frame_classes.slots import accepted_kind
from kr_systems.knowledge_systems.frames.knowledge.imagination import Imagination
from kr_systems.knowledge_systems.frames.reading.requests import Request

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.mind.mind import Mind


def cast(mind: Mind, request: Request, imagination: Imagination) -> Action:
    """An instance of the action, with imagined things in its roles."""
    roles: dict[str, Entity] = {"robot": imagination.the("Robot", Robot)}
    for role, designator in request.roles.items():
        kind = accepted_kind(request.action, role)
        if issubclass(kind, Surface):
            roles[role] = imagination.the(mind.places.meant(designator), kind)
        else:
            roles[role] = imagination.thing(designator, kind)
    if request.origin:
        said = Designator(kind=request.origin, is_definite=True)
        origin = imagination.the(mind.places.meant(said, request.roles[request.origin_of].kind), Surface)
        roles[request.origin_of].believe("location", origin, Status.STATED)
    action = imagination.make(request.action, **roles, **request.how)
    for role, confidence in request.supposed.items():
        action.believe(role, getattr(action, role), Status.DEFAULT, confidence)
    return action
