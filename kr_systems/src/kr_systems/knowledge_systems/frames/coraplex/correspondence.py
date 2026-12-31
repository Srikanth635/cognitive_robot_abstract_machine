"""
Which action of Coraplex belongs to which frame, and which of its fields fills which role.  It is written down as names, so
that nothing of Coraplex has to be imported.  If Coraplex renames something, this is the only file to change, and
:func:`check_against` says what.
"""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.coraplex.designators import Designator


@dataclass(frozen=True, kw_only=True)
class RoleField:
    """The field that says who plays a role."""

    path: str
    """With dots between the fields if it is in a nested action."""
    owner: str = ""
    """If the field holds something that belongs to what plays the role, how to get from there to it: a grasp names the
    object that it is on."""


@dataclass(frozen=True, kw_only=True)
class Translation:
    """An action of Coraplex that is one action for the frames too."""

    frame: str
    roles: Mapping[str, RoleField]
    stands_at: Mapping[str, str] = field(default_factory=dict)
    """Fields for where the robot stands, with the role whose place that is."""
    at: str = ""
    """The step of another action that this is, ending in a dot, if that has several."""

    def within(self, step: str) -> Translation:
        """The same for an action that is a step of another one."""
        roles = {role: RoleField(path=f"{step}.{own.path}", owner=own.owner) for role, own in self.roles.items()}
        stands_at = {f"{step}.{path}": role for path, role in self.stands_at.items()}
        return Translation(frame=self.frame, roles=roles, stands_at=stands_at, at=f"{step}.")


@dataclass(frozen=True, kw_only=True)
class Composite:
    """An action of Coraplex that is made of others."""

    steps: Mapping[str, str]
    """The fields with the steps that the frames have an action for, in their order, and the classes of these."""
    stands_at: Mapping[str, str] = field(default_factory=dict)
    """As for a :class:`Translation`, if there is only one such step."""
    same: tuple[str, ...] = ("target",)
    """Roles that one and the same thing plays in all steps."""


PICKING_UP = Translation(frame="PickingUp", roles={"target": RoleField(path="grasp_candidate", owner="graspable")})
PLACING = Translation(
    frame="Placing", roles={"target": RoleField(path="graspable"), "destination": RoleField(path="goal_pose")}
)

TRANSLATIONS: dict[str, Translation | Composite] = {
    "NavigateAction": Translation(frame="Navigating", roles={"target": RoleField(path="planar_goal_pose")}),
    "PickUpAction": PICKING_UP,
    "PlaceAction": PLACING,
    "PouringAction": Translation(
        frame="Pouring",
        roles={"source": RoleField(path="source_container"), "target": RoleField(path="target_container")},
    ),
    "MoveAndPickUpAction": Composite(
        steps={"pick_up": "PickUpAction"}, stands_at={"navigate.planar_goal_pose": "target"}
    ),
    "MoveAndPlaceAction": Composite(
        steps={"place": "PlaceAction"}, stands_at={"carry.navigate.planar_goal_pose": "destination"}
    ),
    "PickAndPlaceAction": Composite(steps={"pick_up": "PickUpAction", "place": "PlaceAction"}),
}
"""More can be added here, or given to the advisor."""


def steps_of(name: str, translations: Mapping[str, Translation | Composite] = TRANSLATIONS) -> list[Translation]:
    """What the frames have for an action of Coraplex, in order.  Empty if they have nothing for it."""
    match translations.get(name):
        case Translation() as single:
            return [single]
        case Composite() as composite:
            found = [step.within(at) for at, kind in composite.steps.items() for step in steps_of(kind, translations)]
            if len(found) == 1:  # the other steps only serve this one
                return [dataclasses.replace(found[0], stands_at=composite.stands_at, at="")]
            return found
    return []


def check_against(
    actions: Iterable[type], translations: Mapping[str, Translation | Composite] = TRANSLATIONS
) -> list[str]:
    """
    What is written down here and is not so in Coraplex, in sentences.  To be asked after Coraplex has changed.

    :param actions: the action classes of Coraplex, handed over by whoever has them.
    """
    problems, known = [], {action.__name__: action for action in actions}
    for name, translation in translations.items():
        if name not in known:
            problems.append(f"There is no {name}.")
            continue
        fields = {found.path for found in Designator.of_class(known[name]).fields}
        needed: typing.Iterable[str] = (
            path
            for step in steps_of(name, translations)
            for path in (*(role.path for role in step.roles.values()), *step.stands_at)
        )
        problems += [f"{name} has no field {path}." for path in needed if path not in fields]
    return problems
