"""
The actions that the system has an answer for when it is installed.  None of their phases is written down here: ``library.json`` holds what a model said to the
same question that is asked for any other action, see ``api-test/make_library.py``.
"""

from __future__ import annotations

import typing
from pathlib import Path

from kr_systems.knowledge_systems.sensorimotor.phases import Action
from kr_systems.knowledge_systems.sensorimotor.words import NoSuchAction

LIBRARY = Path(__file__).with_name("library.json")


class PickingUp(Action):
    ASKED_AS: typing.ClassVar[str] = "pick up a thing that stands on something, and raise it to the height at which it is carried"


class Placing(Action):
    ASKED_AS: typing.ClassVar[str] = "put a thing that is already in the hand down on a surface, and let go of it"


class Pouring(Action):
    """The object is held and poured from, the goal is poured into."""

    ASKED_AS: typing.ClassVar[str] = "pour a drink from a vessel that is already in the hand into another vessel, until enough is in it"


class Carrying(Action):
    """Moving or driving with something in the hand."""

    ASKED_AS: typing.ClassVar[str] = "carry a thing that is already in the hand to another place, and keep holding it there"


ACTIONS: tuple[type[Action], ...] = (PickingUp, Placing, Pouring, Carrying)
ALSO_CALLED = {"PickUpAction": PickingUp, "PlaceAction": Placing, "PouringAction": Pouring}
"""As CRAM calls them."""
WITHOUT_PHASES = {
    "navigating": "Driving with an empty hand touches nothing.  With something in the hand it is Carrying.",
}
WITHOUT_PHASES |= {"navigate action": WITHOUT_PHASES["navigating"]}


def class_of(name: str | type[Action]) -> type[Action] | None:
    if isinstance(name, type):
        return name if name in ACTIONS else ALSO_CALLED.get(name.__name__)
    return next((each for each in ACTIONS if plain(each.__name__) == plain(name)), None) or next(
        (each for called, each in ALSO_CALLED.items() if plain(called) == plain(name)), None
    )


def reason_for_none(name: str) -> str | None:
    return next((why for each, why in WITHOUT_PHASES.items() if plain(each) == plain(name)), None)


def plain(name: str) -> str:
    return "".join(each for each in name.lower() if each.isalnum())


def no_action(name: str, why: str | None = None) -> typing.NoReturn:
    raise NoSuchAction(f"There are no phases for {name!r}. {why or 'Nothing was learned of it.'}")
