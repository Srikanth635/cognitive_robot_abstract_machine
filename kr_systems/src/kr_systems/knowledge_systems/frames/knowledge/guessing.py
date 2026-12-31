"""
The frame for an action that nobody can describe.  It says who takes part, and what one has to see to before one can do
anything at all to a thing.  That is little, and nothing in it is made up.
"""

from __future__ import annotations

from kr_systems.knowledge_systems.frames.frame_classes.entities import Item, Surface
from kr_systems.knowledge_systems.frames.frame_classes.generated import ActionDescription, GeneratedExpectation, RepairBy, Role
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Origin

FOUND = GeneratedExpectation(
    condition="target.present == True",
    sentence="the target is where it is believed to be",
    otherwise=RepairBy(action="Searching", target="target"),
)
AT_THING = GeneratedExpectation(
    condition="robot.location == target.location",
    sentence="the robot is where the target is",
    otherwise=RepairBy(action="Navigating", target="target.location"),
)
AT_PLACE = GeneratedExpectation(
    condition="robot.location == target",
    sentence="the robot is at the target",
    otherwise=RepairBy(action="Navigating", target="target"),
)
NEEDED = {Item.__name__: (FOUND, AT_THING), Surface.__name__: (AT_PLACE,)}
"""What has to hold, by what is acted on."""


def unknown_action(name: str, roles: dict[str, tuple[str, str]]) -> ActionDescription:
    """
    :param roles: for each role the word that introduces it, and the kind that can play it.
    """
    return ActionDescription(
        name=name,
        summary="Nobody could describe it.",
        roles=tuple(Role(name=role, kind=kind, prepositions=(word,)) for role, (word, kind) in roles.items()),
        parameters=(),
        new_slots=(),
        expectations=NEEDED.get(roles["target"][1], ()),
        steps=(),
        before=(),
        after=(),
        origin=Origin.BORROWED.value,
    )
