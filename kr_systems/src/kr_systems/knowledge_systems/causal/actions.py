"""
Actions that have a name in the other systems and in CRAM, and what their participants are called.  Only the question is written down here: what acts on what is what a model said
of them, as for anything else.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from typing_extensions import Any

from kr_systems.knowledge_systems.causal.words import Mishap


@dataclass(frozen=True, kw_only=True)
class NamedAction:
    """An action that is asked for by its name, with roles in the place of things."""

    name: str
    also_called: str
    """As CRAM calls it."""
    asked_as: str
    roles: tuple[str, ...]
    """What those who take part are called."""
    signs: Mapping[Mishap, Mapping[str, str]] = field(default_factory=dict)
    """Which variable of its causal model has which value if something like that happened."""


@dataclass(frozen=True, kw_only=True)
class JoinedAction:
    """An action of CRAM that does others one after the other.  Nobody is asked about it: what makes it go wrong is what makes its parts go wrong."""

    name: str
    """What it is called here."""
    also_called: str
    """As CRAM calls it."""
    parts: tuple[str, ...]
    """The names of the actions that it consists of, the first one first."""

    @property
    def takes_it_away(self) -> bool:
        """Whether it takes something from one support and puts it on another one."""
        return {"PickingUp", "Placing"} <= {*self.parts}

    @property
    def roles(self) -> tuple[str, ...]:
        """Everybody who takes part in one of the parts."""
        found = dict.fromkeys(role for name in self.parts for role in action_called(name).roles)
        return (*found, "other support") if self.takes_it_away else (*found,)

    def things_in(self, part: str, *, things: Mapping[str, Any]) -> dict[str, Any]:
        """Who takes part in one of its parts, by the roles there.  What is put down after it was taken is put on the other support."""
        if self.takes_it_away and part == "Placing":
            things = {**things, "support": things.get("other support")}
        return {role: things[role] for role in action_called(part).roles if things.get(role) is not None}


ACTIONS = (
    NamedAction(
        name="Navigating",
        also_called="NavigateAction",
        asked_as="a robot drives to where it can reach a place, and stops there",
        roles=("robot", "place"),
        signs={Mishap.TOUCHED: {"robot bumps": "yes"}},
    ),
    NamedAction(
        name="PickingUp",
        also_called="PickUpAction",
        asked_as="a free hand takes an object that rests on a support, and lifts it off",
        roles=("hand", "object", "support"),
        signs={Mishap.LOST: {"lift result": "slips out"}, Mishap.TOUCHED: {"neighbours": "knocked"}},
    ),
    NamedAction(
        name="Placing",
        also_called="PlaceAction",
        asked_as="a hand that already holds an object puts it down on a support, and lets go of it",
        roles=("hand", "object", "support"),
        signs={Mishap.LOST: {"object held": "no"}, Mishap.TOUCHED: {"neighbours": "knocked"}},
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
        signs={Mishap.LOST: {"object dropped": "yes"}, Mishap.TOUCHED: {"object bumped": "yes"}},
    ),
    NamedAction(
        name="Transporting",
        also_called="TransportAction",
        asked_as="a free hand takes an object from one support to another support, and lets go of it there",
        roles=("hand", "object", "support", "other support"),
        signs={Mishap.LOST: {"object held": "dropped"}},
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


JOINED = (
    JoinedAction(name="MovingAndPickingUp", also_called="MoveAndPickUpAction", parts=("Navigating", "PickingUp")),
    JoinedAction(name="MovingAndPlacing", also_called="MoveAndPlaceAction", parts=("Carrying", "Placing")),
    JoinedAction(name="PickingAndPlacing", also_called="PickAndPlaceAction", parts=("PickingUp", "Placing")),
)


def joined_called(name: str) -> JoinedAction | None:
    """The joined action of this name, also as CRAM calls it."""
    wanted = _plain(name)
    return next((each for each in JOINED if wanted in (_plain(each.name), _plain(each.also_called))), None)


def _plain(name: str) -> str:
    return "".join(each for each in name.lower() if each.isalnum())
