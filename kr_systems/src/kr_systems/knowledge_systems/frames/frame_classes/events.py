"""
Frames for what happens without the robot's doing.  An event changes what can be believed, and it
may leave something as nobody wants it.  That is written as an expectation, like those of actions:
whatever repairs it is what should be done about the event.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.background import Trait, traits
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Surface
from kr_systems.knowledge_systems.frames.frame_classes.expressions import paths
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.generated import (
    ActionDescription,
    Argument,
    GeneratedExpectation,
    NewSlot,
    RepairBy,
    Role,
)
from kr_systems.knowledge_systems.frames.frame_classes.records import documented
from kr_systems.knowledge_systems.frames.frame_classes.transitions import Aspect, Chance, Possibility, Transition


@dataclass(kw_only=True, eq=False)
class Event(Frame):
    """Something that happened."""

    described_by: typing.ClassVar[EventDescription]

    target: Entity
    """What it happened to."""
    origin: Surface | None = None
    """Where that was before."""

    def changes(self) -> list[tuple[Entity, str, typing.Any]]:
        """What is different now, as far as that can be told: a thing, its slot, and the new value."""
        return self.described_by.transition.carried_out_on(self)


@dataclass(frozen=True, kw_only=True)
class EventDescription:
    """Everything needed to make a class for a sort of event."""

    name: str = documented("CamelCase gerund, e.g. Falling.")
    summary: str
    roles: tuple[Role, ...] = documented(
        "What takes part. What it happens to is called target. Where that was before is always there as origin, "
        "and need not be described."
    )
    new_slots: tuple[NewSlot, ...] = ()
    before: tuple[Aspect, ...] = documented(
        "The frame before it: what the slots it is about usually hold until it happens."
    )
    after: tuple[Aspect, ...] = documented(
        "The frame after it: what the same slots certainly hold then. What this leaves out is as before."
    )
    possible: tuple[Possibility, ...] = documented(
        "The uncertain slots of the frame after it: what may be different as well, and is worth a look. Often none.",
        default=(),
    )
    expectations: tuple[GeneratedExpectation, ...] = documented(
        "What people want to be true again after it, each with the action that brings it about. Often none."
    )
    traits: tuple[Trait, ...] = traits()
    origin: str = "handwritten"

    @classmethod
    def of_action(cls, action: ActionDescription) -> EventDescription:
        """The same as an action of the robot, but somebody else did it.  Nothing has to be done about that."""
        return cls(
            name=action.name,
            summary=action.summary,
            roles=tuple(role for role in action.roles if not role.part_of),
            before=tuple(a for a in action.transition.before.aspects if not _is_about_the_robot(a)),
            after=tuple(a for a in action.after if not _is_about_the_robot(a)),
            expectations=(),
            traits=action.traits,
            origin=action.origin,
        )

    def as_action(self) -> ActionDescription:
        """In the form that the checks for actions understand."""
        return ActionDescription(
            name=self.name,
            summary=self.summary,
            roles=(*self.roles, Role(name="origin", kind=Surface.__name__, prepositions=ORIGIN_WORDS)),
            parameters=(),
            new_slots=self.new_slots,
            expectations=self.expectations,
            steps=(),
            before=self.before,
            after=self.after,
            traits=self.traits,
            origin=self.origin,
        )

    @property
    def transition(self) -> Transition:
        """The frame before it and the one after it."""
        return Transition.of([self.name], self.before, self.after, self.possible)

    def role_for(self, word: str) -> str | None:
        """The role that a preposition introduces."""
        named = next((role.name for role in self.roles if word in role.prepositions), None)
        return named or ("origin" if word in ORIGIN_WORDS else None)

    def make_class(self, kinds: typing.Callable[[str], type[Entity]]) -> type[Event]:
        fields = [
            (role.name, kinds(role.kind)) if role.name == "target" else (role.name, kinds(role.kind) | None, None)
            for role in self.roles
        ]
        namespace: dict[str, typing.Any] = {"__doc__": self.summary, "described_by": self}
        return dataclasses.make_dataclass(
            self.name, fields, bases=(Event,), namespace=namespace, kw_only=True, eq=False
        )


def _is_about_the_robot(aspect: Aspect) -> bool:
    """Whether it says what the robot is like or has in its hand, which is no matter if somebody else did it."""
    about = [aspect.slot.split("."), *(paths(aspect.holds) if aspect.holds else ())]
    return any(path[0] == "robot" or path[-1] == "held" for path in about)


ORIGIN_WORDS = ("off", "from", "out of")

BROKEN = NewSlot(kind="Item", name="broken", yes_or_no=True, transient=True, is_sign=True)
EMPTY = NewSlot(kind="Vessel", name="empty", yes_or_no=True, transient=True)
USED = NewSlot(kind="Item", name="used", yes_or_no=True, transient=True, is_sign=True)
"""Somebody has eaten or drunk from it, or worked with it, so that it has to be washed."""
CLEAN = NewSlot(kind="Surface", name="clean", yes_or_no=True)
WHOLE = GeneratedExpectation(
    condition="target.broken == False",
    sentence="nothing broken is lying about",
    otherwise=RepairBy(action="Discarding", target="target"),
)

EVENTS: tuple[EventDescription, ...] = (
    EventDescription(
        name="Falling",
        summary="Something drops down and ends up lower, usually on the floor.",
        roles=(
            Role(name="target", kind="Item", prepositions=("",)),
            Role(
                name="destination", kind="Surface", prepositions=("on", "onto", "to"), typical="Floor", confidence=0.9
            ),
        ),
        new_slots=(BROKEN, EMPTY, CLEAN),
        before=Aspect.all({"target.location": "origin", "target.broken": "False", "destination.clean": "True"}),
        after=Aspect.all({"target.location": "destination"}),
        possible=(
            Possibility(
                slot="target.broken",
                becomes=True,
                chances=(
                    Chance(kind="Item", confidence=0.2),
                    Chance(kind="Vessel", confidence=0.5),
                    Chance(kind="Glass", confidence=0.8),
                    Chance(kind="Plate", confidence=0.7),
                    Chance(kind="Cutlery", confidence=0.02),
                    # what it is made of tells more, if somebody has seen that
                    Chance(kind="GlassMaterial", confidence=0.85),
                    Chance(kind="CeramicMaterial", confidence=0.7),
                    Chance(kind="PlasticMaterial", confidence=0.05),
                    Chance(kind="Material", confidence=0.02),
                ),
                given="destination.hard == True",
            ),
            Possibility(
                slot="destination.clean",
                becomes=False,
                chances=(Chance(kind="Vessel", confidence=0.8),),
                given="target.empty == False",
            ),
        ),
        expectations=(
            GeneratedExpectation(
                condition="target.broken or target.location == origin",
                sentence="what fell is back where it was, unless it broke",
                otherwise=RepairBy(
                    action="Placing", target="target", others=(Argument(name="destination", value="origin"),)
                ),
            ),
            WHOLE,
            GeneratedExpectation(
                condition="destination.clean == True",
                sentence="the place where it fell is clean",
                otherwise=RepairBy(action="Wiping", target="destination"),
            ),
        ),
    ),
    EventDescription(
        name="Moving",
        summary="Somebody else puts something somewhere.",
        roles=(
            Role(name="target", kind="Item", prepositions=("",)),
            Role(name="destination", kind="Surface", prepositions=("on", "onto", "to", "into", "in")),
        ),
        before=Aspect.all({"target.location": "origin"}),
        after=Aspect.all({"target.location": "destination"}),
        expectations=(),
    ),
    EventDescription(
        name="Vanishing",
        summary="Something is not there any more, because somebody took it or it is lost.",
        roles=(Role(name="target", kind="Item", prepositions=("",)),),
        before=Aspect.all({"target.present": "True"}),
        after=Aspect.all({"target.present": "False"}),
        expectations=(),
    ),
    EventDescription(
        name="Breaking",
        summary="Something falls to pieces, and is of no use any more.",
        roles=(Role(name="target", kind="Item", prepositions=("",)),),
        new_slots=(BROKEN, EMPTY, CLEAN),
        before=Aspect.all({"target.location": "origin", "target.broken": "False", "origin.clean": "True"}),
        after=Aspect.all({"target.broken": "True"}),
        possible=(
            Possibility(
                slot="origin.clean",
                becomes=False,
                chances=(Chance(kind="Vessel", confidence=0.9),),
                given="target.empty == False",
            ),
        ),
        expectations=(
            WHOLE,
            GeneratedExpectation(
                condition="origin.clean == True",
                sentence="the place where it broke is clean",
                otherwise=RepairBy(action="Wiping", target="origin"),
            ),
        ),
    ),
    EventDescription(
        name="Spilling",
        summary="Food or drink gets onto a surface where it does not belong.",
        roles=(
            Role(name="target", kind="Substance", prepositions=("",)),
            Role(name="destination", kind="Surface", prepositions=("on", "onto", "over")),
        ),
        new_slots=(CLEAN,),
        before=Aspect.all({"destination.clean": "True"}),
        after=Aspect.all({"destination.clean": "False"}),
        expectations=(
            GeneratedExpectation(
                condition="destination.clean == True",
                sentence="the surface is clean again",
                otherwise=RepairBy(action="Wiping", target="destination"),
            ),
        ),
    ),
)
