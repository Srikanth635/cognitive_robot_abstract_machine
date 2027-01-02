"""
The actions, seen from the properties of the things that take part: what each role asks of a thing, which dispositions of it are brought out,
what changes, and what can go wrong.  In which order it is done, and how a hand moves, is not said here: that belongs to other systems.
"""

from __future__ import annotations

import functools
import typing
from dataclasses import dataclass

from kr_systems import Happening

from kr_systems.knowledge_systems.properties.values import NoSuchName

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.properties.dispositions import Disposition, Hazard


@dataclass(frozen=True, kw_only=True)
class Role:
    """A part that something plays in an action."""

    name: str
    meaning: str
    is_agent: bool = False
    """Played by whoever acts.  What that one is able to do is not judged here."""
    optional: bool = False
    undergoes: frozenset[Happening] = frozenset()
    """What happens to whatever plays it.  What can go wrong follows from that, and not from which action it is."""


@dataclass(frozen=True, kw_only=True)
class Change:
    """What is different afterwards for whatever plays a role."""

    role: str
    what: str
    becomes: str

    def __repr__(self) -> str:
        return f"{self.role}: {self.what} {self.becomes}"


@dataclass(kw_only=True, eq=False, repr=False)
class Action:
    """Something that is done with things."""

    roles: typing.ClassVar[tuple[Role, ...]] = ()
    changes: typing.ClassVar[tuple[Change, ...]] = ()
    summary: typing.ClassVar[str] = ""
    is_only_known_by_what_happens: typing.ClassVar[bool] = False
    """Whether nothing is laid down of it but what happens to the things, see :func:`action_with`."""
    called_before: typing.ClassVar[dict[str, str]] = {}
    """Names that its roles had before they were the same as in the frame generator.  They can still be used."""

    @property
    def name(self) -> str:
        return type(self).__name__

    @property
    def kind(self) -> str:
        return type(self).__name__

    @property
    def parts(self) -> list[tuple[type[Action], dict[str, str]]]:
        """
        The simple actions that it consists of, with the roles of each and what these are called here.  For a simple one, itself.
        """
        return [(type(self), {role.name: role.name for role in self.roles})]

    def is_a(self, kind: str | type) -> bool:
        return isinstance(self, kind if isinstance(kind, type) else type(action_called(kind)))

    def role(self, name: str) -> Role:
        """
        :raises NoSuchName: if it has no such role.
        """
        for each in self.roles:
            if each.name == self.called_before.get(name, name):
                return each
        raise NoSuchName(f"{self.name} has no role {name!r}, only {', '.join(each.name for each in self.roles)}.")

    def takes(self, disposition: Disposition | type[Disposition]) -> bool:
        """Whether that disposition affords it, or a part of it."""
        return self.role_of(disposition) is not None

    def role_of(self, disposition: Disposition | type[Disposition]) -> str | None:
        """What the bearer of that disposition plays in it, or None if the disposition does not afford it."""
        if self.is_only_known_by_what_happens:
            happening = disposition.is_asked_for_by
            return next((role.name for role in self.roles if happening is not None and happening in role.undergoes), None)
        return next(
            (roles[disposition.bearer_role] for action, roles in self.parts
             if disposition.affords is action and disposition.bearer_role in roles),
            None,
        )  # fmt: skip

    @property
    def needs(self) -> list[Need]:
        """What each role asks of a thing."""
        from kr_systems.knowledge_systems.properties.dispositions import ENABLING, Blockage

        return [
            Need(action=self, role=role, disposition=each)
            for each in ENABLING
            if (role := self.role_of(each)) and not issubclass(each, Blockage)
        ]

    @property
    def dangers(self) -> list[Danger]:
        """What can go wrong, and because of which disposition."""
        from kr_systems.knowledge_systems.properties.dispositions import HAZARDS

        return [
            Danger(action=self, during=name, role=role, hazard=hazard)
            for hazard in HAZARDS
            for name, role, undergoes in self.what_happens
            if undergoes & hazard.brought_out_by
        ]

    @property
    def what_happens(self) -> list[tuple[str, str, frozenset[Happening]]]:
        """For each simple action in it, what happens in that to whatever plays a role here."""
        if self.is_only_known_by_what_happens:
            return [(self.name, role.name, role.undergoes) for role in self.roles]
        return [
            (part.__name__, roles[role.name], role.undergoes) for part, roles in self.parts for role in part.roles if role.name in roles
        ]

    def happens_to(self, role: str) -> frozenset[Happening]:
        """Everything that happens to whatever plays a role, in all parts together."""
        return frozenset().union(*(undergoes for _, played, undergoes in self.what_happens if played == role))

    def brings_out(self, disposition: str | type[Disposition]) -> bool:
        """Whether something with that disposition can come to harm by it, such as ``action.brings_out("fragile")``."""
        wanted = disposition_called(disposition)
        return any(issubclass(each.hazard, wanted) for each in self.dangers)

    def __repr__(self) -> str:
        return self.name


@dataclass(frozen=True, kw_only=True, repr=False)
class Need:
    """What an action asks of whatever plays a role."""

    action: Action
    role: str
    disposition: type[Disposition]

    @property
    def trait(self) -> str:
        return self.disposition.trait

    @property
    def because(self) -> str:
        return " and ".join(each.words for each in self.disposition.rests_on)

    def is_met_by(self, thing: typing.Any) -> bool:
        return any(getattr(thing, each.trait) == True for each in self._what_will_do)

    def is_ruled_out_by(self, thing: typing.Any) -> bool:
        """Whether it is known that a thing has nothing that will do."""
        return all(getattr(thing, each.trait) is False for each in self._what_will_do)

    @property
    def _what_will_do(self) -> tuple[type[Disposition], ...]:
        return (self.disposition, *self.disposition.or_else)

    def __repr__(self) -> str:
        return f"{self.role} is {self.trait}: {self.because}"


@dataclass(frozen=True, kw_only=True, repr=False)
class Danger:
    """What can go wrong during an action, and because of what."""

    action: Action
    during: str
    """The simple action during which it happens."""
    role: str
    hazard: type[Hazard]

    @property
    def trait(self) -> str:
        return self.hazard.trait

    def __repr__(self) -> str:
        return f"{self.during}, {self.role} is {self.trait}: if {self.hazard.trigger}, {self.hazard.then}"


# Simple ones ----------------------------------------------------------------------------------------

TAKEN, LIFTED, HELD, SET_DOWN, LET_GO = Happening.TAKEN, Happening.LIFTED, Happening.HELD, Happening.SET_DOWN, Happening.LET_GO

HAND = Role(name="hand", meaning="what holds the target", is_agent=True)
AGENT = Role(name="agent", meaning="whoever moves", is_agent=True)


class PickingUp(Action):
    summary = "Something is taken into the hand and lifted."
    roles = (Role(name="target", meaning="what is picked up", undergoes=frozenset({TAKEN, LIFTED, HELD})), HAND)
    changes = (
        Change(role="target", what="what supports it", becomes="is the hand"),
        Change(role="hand", what="what is in it", becomes="is the target"),
    )
    called_before = {"item": "target"}


class Placing(Action):
    summary = "Something that is held is put down."
    roles = (
        Role(name="target", meaning="what is put down", undergoes=frozenset({HELD, SET_DOWN, LET_GO})),
        Role(name="destination", meaning="what it is put on"),
        HAND,
    )
    changes = (
        Change(role="target", what="what supports it", becomes="is the destination"),
        Change(role="hand", what="what is in it", becomes="is nothing"),
    )
    called_before = {"item": "target"}


class Pouring(Action):
    summary = "A liquid is let run from one vessel into another."
    roles = (
        Role(name="substance", meaning="what is poured"),
        Role(name="source", meaning="what it is poured from", undergoes=frozenset({HELD, Happening.EMPTIED})),
        Role(name="target", meaning="what it is poured into", undergoes=frozenset({Happening.FILLED})),
        HAND,
    )
    changes = (
        Change(role="source", what="the fill level", becomes="is lower"),
        Change(role="target", what="the fill level", becomes="is higher"),
        Change(role="substance", what="what holds it", becomes="is the target"),
    )


class Navigating(Action):
    summary = "Somebody goes or drives to another place, with or without something in the hand."
    roles = (
        Role(name="target", meaning="what one goes to, such as a table", optional=True),
        Role(name="ground", meaning="what one moves on"),
        Role(name="obstacle", meaning="what stands in the way", optional=True),
        Role(name="item", meaning="what is carried along", optional=True, undergoes=frozenset({HELD})),
        AGENT,
    )
    changes = (
        Change(role="agent", what="the place", becomes="is another one"),
        Change(role="item", what="the place", becomes="is another one"),
    )


class Cutting(Action):
    summary = "Something is divided with a blade."
    roles = (
        Role(name="target", meaning="what is cut", undergoes=frozenset({Happening.PRESSED})),
        Role(name="tool", meaning="what it is cut with", undergoes=frozenset({HELD})),
        Role(name="base", meaning="what it lies on meanwhile"),
        HAND,
    )
    changes = (
        Change(role="target", what="the whole", becomes="is in pieces"),
        Change(role="tool", what="the blade", becomes="is no longer clean"),
        Change(role="base", what="the top", becomes="is no longer clean"),
    )


class Wiping(Action):
    summary = "A surface is cleaned by rubbing it with something."
    roles = (
        Role(name="target", meaning="what is wiped", undergoes=frozenset({Happening.RUBBED})),
        Role(name="tool", meaning="what it is wiped with", undergoes=frozenset({HELD})),
        HAND,
    )
    changes = (
        Change(role="target", what="the surface", becomes="is clean"),
        Change(role="tool", what="the side that rubs", becomes="is no longer clean"),
    )


# Those that consist of others -------------------------------------------------------------------------


class MovingAndPickingUp(Action):
    """The item is not in the hand yet while one moves, so moving can do it no harm."""

    summary = "Somebody goes to something and picks it up."
    roles = (
        Role(name="target", meaning="what is picked up"),
        Role(name="ground", meaning="what one moves on"),
        Role(name="obstacle", meaning="what stands in the way", optional=True),
        HAND,
        AGENT,
    )
    changes = (*Navigating.changes[:1], *PickingUp.changes)

    called_before = {"item": "target"}

    @property
    def parts(self) -> list[tuple[type[Action], dict[str, str]]]:
        return [
            (Navigating, {"target": "target", "ground": "ground", "obstacle": "obstacle", "agent": "agent"}),
            (PickingUp, {"target": "target", "hand": "hand"}),
        ]


class Carrying(Action):
    summary = "Somebody goes to another place with something in the hand, which stays there."
    roles = (
        Role(name="target", meaning="what is carried"),
        Role(name="destination", meaning="what it is carried to"),
        Role(name="ground", meaning="what one moves on"),
        Role(name="obstacle", meaning="what stands in the way", optional=True),
        HAND,
        AGENT,
    )
    changes = (Navigating.changes[0], Change(role="target", what="the place", becomes="is another one"))

    @property
    def parts(self) -> list[tuple[type[Action], dict[str, str]]]:
        """One goes to the destination, and has the target with one."""
        moving = {
            "target": "destination",
            "item": "target",
            "ground": "ground",
            "obstacle": "obstacle",
            "agent": "agent",
        }
        return [(Navigating, moving)]


class MovingAndPlacing(Action):
    """The item is carried first and put down then, so both can do it harm."""

    summary = "Somebody carries something to a place and puts it down there."
    roles = (
        Role(name="target", meaning="what is carried and put down"),
        Role(name="destination", meaning="what it is put on"),
        Role(name="ground", meaning="what one moves on"),
        Role(name="obstacle", meaning="what stands in the way", optional=True),
        HAND,
        AGENT,
    )
    changes = (*Carrying.changes, *Placing.changes)
    called_before = {"item": "target"}

    @property
    def parts(self) -> list[tuple[type[Action], dict[str, str]]]:
        """It is carried to the destination and put down there."""
        return [*Carrying().parts, (Placing, {"target": "target", "destination": "destination", "hand": "hand"})]


ACTIONS: tuple[type[Action], ...] = (
    PickingUp, Placing, Pouring, Cutting, Wiping, Navigating, Carrying, MovingAndPickingUp, MovingAndPlacing,
)  # fmt: skip

MovingAround = Navigating
"""What it was called here before."""

OTHER_NAMES = {
    "PickUp": PickingUp, "Pick": PickingUp, "Picking": PickingUp, "Place": Placing, "Pour": Pouring,
    "Cut": Cutting, "Wipe": Wiping, "Moving": Navigating, "Navigate": Navigating, "Carry": Carrying, "MovingAround": Navigating,
    "MoveAndPickUp": MovingAndPickingUp, "MoveAndPlace": MovingAndPlacing,
}  # fmt: skip
"""What else they are called, among others by the actions of CRAM: PickUpAction, NavigateAction and so on."""


@functools.cache
def _action_kinds() -> dict[str, type[Action]]:
    from kr_systems.knowledge_systems.properties.things import plain

    return {plain(name): kind for name, kind in ({each.__name__: each for each in ACTIONS} | OTHER_NAMES).items()}


def action_with(name: str, happens: typing.Mapping[str, frozenset[Happening]]) -> Action:
    """
    An action that nothing is laid down of.  What it asks of the things, and what can go wrong, follows from what happens to them.

    :param happens: by role, what happens to whatever plays it.
    """
    try:
        return action_called(name)
    except NoSuchName:
        pass
    roles = tuple(
        Role(name=role, meaning=", ".join(each.words for each in sorted(undergoes)) or "what takes part", undergoes=undergoes)
        for role, undergoes in happens.items()
    )
    about = {"roles": roles, "is_only_known_by_what_happens": True, "summary": f"{name}: nothing more is laid down of it."}
    return type(name, (Action,), about)()


@functools.cache
def _only(kind: type[Action]) -> Action:
    return kind()


def action_called(named: typing.Any) -> Action:
    """
    An action by its name, its class, or that of the action in CRAM.

    :raises NoSuchName: if there is none.
    """
    from kr_systems.knowledge_systems.properties.things import did_you_mean, plain

    if isinstance(named, Action):
        return named
    if isinstance(named, type) and issubclass(named, Action) and named in ACTIONS:
        return _only(named)
    name = named if isinstance(named, str) else (named if isinstance(named, type) else type(named)).__name__
    kinds = _action_kinds()
    for spelled in (name, name.removesuffix("Action")):
        if kind := kinds.get(plain(spelled)):
            return _only(kind)
    known = [each.__name__ for each in ACTIONS]
    raise NoSuchName(f"There is no action {name!r}, only {', '.join(known)}.{did_you_mean(name, known)}")


def disposition_called(named: str | type[Disposition]) -> type[Disposition]:
    """
    A disposition by its class, by the name of that, or by its trait.

    :raises NoSuchName: if there is none.
    """
    from krrood.utils import recursive_subclasses

    from kr_systems.knowledge_systems.properties.dispositions import Disposition as Base
    from kr_systems.knowledge_systems.properties.things import did_you_mean

    if isinstance(named, type):
        return named
    found = [*recursive_subclasses(Base), Base]
    for kind in found:
        if named in (kind.__name__, kind.trait):
            return kind
    known = [each for kind in found for each in (kind.__name__, kind.trait) if each]
    raise NoSuchName(f"There is no disposition {named!r}.{did_you_mean(named, known)}")
