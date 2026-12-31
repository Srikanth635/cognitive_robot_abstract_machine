"""
Frames for what usually happens one after another, such as a meal: the table is laid, people eat, they
leave, and somebody clears up.  A story is made of other frames.  Its stages are situations, events,
actions or end states, and they share what fills them: the dishes that were laid are the ones that are
used, and the ones that are cleared away.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.background import Trait, traits
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.records import documented
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot


@dataclass(frozen=True, kw_only=True)
class StoryRole:
    """Something that goes through a story."""

    name: str = documented("snake_case, e.g. dishes.")
    kind: str = documented("The most general known class that can play it.")


@dataclass(frozen=True, kw_only=True)
class Casting:
    """Where a role of the story is found in one of its stages."""

    role: str = documented("A role of the story.")
    terminal: str = documented(
        "What it fills there: a terminal of the situation, or a role of the event or action. With .location after "
        "it, the place where that is."
    )


@dataclass(frozen=True, kw_only=True)
class Stage:
    """One thing that happens in a story."""

    name: str = documented("snake_case, what it is to the story.")
    frame: str = documented("A known situation, event, action or end state, by its class name.")
    confidence: float = documented("0 to 1, how often such a story has this stage.")
    shares: tuple[Casting, ...] = documented("Who plays the roles of the story in it.", default=())


@dataclass(kw_only=True, eq=False)
class Story(Frame):
    """What usually happens one after another.  It has a yes-or-no slot for each stage."""

    described_by: typing.ClassVar[StoryDescription]
    """Including what is inherited."""


@dataclass(frozen=True, kw_only=True)
class StoryDescription:
    """Everything needed to make a :class:`Story`."""

    name: str = documented("CamelCase, e.g. Meal.")
    parent: str | None = documented(
        "A known story it is a special case of, or null. Roles and stages are inherited. A stage given here under "
        "the same name takes the place of the inherited one, and a new one comes after all of them.",
        default=None,
    )
    summary: str
    roles: tuple[StoryRole, ...] = documented("What several stages share.", default=())
    stages: tuple[Stage, ...] = documented("In the order in which they happen.")
    traits: tuple[Trait, ...] = traits()
    origin: str = "handwritten"

    def completed_by(self, general: StoryDescription) -> StoryDescription:
        """The same with everything it inherits."""

        def merged(one: tuple, other: tuple) -> tuple:
            return tuple({part.name: part for part in (*one, *other)}.values())

        return dataclasses.replace(
            self, roles=merged(general.roles, self.roles), stages=merged(general.stages, self.stages)
        )

    def make_class(self, parent: type[Story]) -> type[Story]:
        fields = [
            (
                stage.name,
                bool | None,
                field(default=True, metadata={"slot": Slot(typical=True, confidence=stage.confidence, yes_or_no=True)}),
            )
            for stage in self.stages
        ]
        whole = self if parent is Story else self.completed_by(parent.described_by)
        namespace = {"__doc__": self.summary, "described_by": whole}
        return dataclasses.make_dataclass(
            self.name, fields, bases=(parent,), namespace=namespace, kw_only=True, eq=False
        )


def _sharing(**roles: str) -> tuple[Casting, ...]:
    return tuple(Casting(role=role, terminal=terminal) for role, terminal in roles.items())


_AT_THE_TABLE = _sharing(dishes="used_dishes", people="people_at_table", table="used_dishes.location")

STORIES: tuple[StoryDescription, ...] = (
    StoryDescription(
        name="Meal",
        summary="A table is laid, people eat, they leave, and somebody clears up.",
        roles=(
            StoryRole(name="dishes", kind="Item"),
            StoryRole(name="people", kind="Person"),
            StoryRole(name="table", kind="Surface"),
        ),
        stages=(
            Stage(name="cooking", frame="CookingInProgress", confidence=0.4, shares=_sharing(people="cook")),
            Stage(
                name="laid", frame="TableLaid", confidence=0.8,
                shares=_sharing(dishes="clean_dishes", people="people_at_table", table="clean_dishes.location"),
            ),
            Stage(name="eating", frame="MealInProgress", confidence=0.95, shares=_AT_THE_TABLE),
            Stage(name="left", frame="MealFinished", confidence=0.8, shares=_AT_THE_TABLE),
            Stage(name="cleared", frame="ClearedRoom", confidence=0.8),
        ),
    ),
    StoryDescription(
        name="Breakfast",
        parent="Meal",
        summary="A meal in the morning.",
        stages=(
            Stage(name="cooking", frame="CookingInProgress", confidence=0.1, shares=_sharing(people="cook")),
            Stage(name="eating", frame="BreakfastInProgress", confidence=0.95, shares=_AT_THE_TABLE),
            Stage(name="left", frame="BreakfastFinished", confidence=0.8, shares=_AT_THE_TABLE),
        ),
    ),
    StoryDescription(
        name="Mishap",
        summary="Something falls, it lies there broken, and somebody sweeps it up.",
        roles=(StoryRole(name="thing", kind="Item"),),
        stages=(
            Stage(name="fall", frame="Falling", confidence=0.7, shares=_sharing(thing="target")),
            Stage(name="broken", frame="MishapHappened", confidence=0.95, shares=_sharing(thing="broken_things")),
            Stage(name="swept", frame="SweptRoom", confidence=0.9),
        ),
    ),
)  # fmt: skip
