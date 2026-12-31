"""
Actions that have a name in the other systems and in CRAM, and what their participants are called.  Only the question is written down here: what acts on what is what a model said
of them, as for anything else.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class NamedAction:
    """An action that is asked for by its name, with roles in the place of things."""

    name: str
    also_called: str
    """As CRAM calls it."""
    asked_as: str
    roles: tuple[str, ...]


ACTIONS = (
    NamedAction(
        name="PickingUp",
        also_called="PickUpAction",
        asked_as="a free hand takes an object that rests on a support, and lifts it off",
        roles=("hand", "object", "support"),
    ),
    NamedAction(
        name="Placing",
        also_called="PlaceAction",
        asked_as="a hand that already holds an object puts it down on a support, and lets go of it",
        roles=("hand", "object", "support"),
    ),
    NamedAction(
        name="Pouring",
        also_called="PouringAction",
        asked_as="a hand that already holds an object pours its contents into a goal, which is another vessel, and keeps holding the object",
        roles=("hand", "object", "contents", "goal"),
    ),
    NamedAction(
        name="Carrying",
        also_called="CarryAction",
        asked_as="a hand that already holds an object carries it from one place to another place, and keeps holding it there",
        roles=("hand", "object", "place", "other place"),
    ),
    NamedAction(
        name="Transporting",
        also_called="TransportAction",
        asked_as="a free hand takes an object from one support to another support, and lets go of it there",
        roles=("hand", "object", "support", "other support"),
    ),
    NamedAction(
        name="Opening",
        also_called="OpenAction",
        asked_as="a free hand opens a closed container by its door, and lets go of the door. The door is a part of the container",
        roles=("hand", "door", "container"),
    ),
    NamedAction(
        name="Closing",
        also_called="CloseAction",
        asked_as="a free hand closes an open container by its door, and lets go of the door. The door is a part of the container",
        roles=("hand", "door", "container"),
    ),
)


def action_called(name: str) -> NamedAction | None:
    wanted = _plain(name)
    return next((each for each in ACTIONS if wanted in (_plain(each.name), _plain(each.also_called))), None)


def _plain(name: str) -> str:
    return "".join(each for each in name.lower() if each.isalnum())
