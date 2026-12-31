"""
What to look at while an event goes on.  Pomarlan et al. 2023 and 2024 let a robot ask its perception only for what matters now: what has already been reached and is still needed
has to be watched, and what comes next has to be looked for.
"""

from __future__ import annotations

import enum
import typing
from dataclasses import dataclass, field

from kr_systems import Evidence, Statement

from kr_systems.knowledge_systems.image_schemas.events import Event, Scene
from kr_systems.knowledge_systems.image_schemas.schemas import ImageSchema


class Course(enum.StrEnum):
    """What is expected of an image schema when a scene goes over into the next one."""

    STAYS = "stays"
    BEGINS = "begins"
    ENDS = "ends"


@dataclass(eq=False, kw_only=True)
class Expected(Statement):
    """That an image schema goes on, begins or ends after a scene, and whether it is seen to hold now."""

    schema: ImageSchema
    course: Course
    needed_for: list[ImageSchema] = field(default_factory=list)
    """What is still to come and needs it."""
    holds: bool | None = None
    """None if the world says nothing of it."""
    said_by: str | None = None
    evidence: list[Evidence] = field(default_factory=list, repr=False)

    @property
    def is_missing(self) -> bool:
        """Whether something that should hold now is seen not to."""
        return self.course is not Course.BEGINS and self.holds is False

    def __str__(self) -> str:
        why = f", needed for {', '.join(map(str, self.needed_for))}" if self.needed_for else ""
        return f"{self.schema} {self.course}{why}"


def expected_after(event: Event, scene: Scene, looks: typing.Callable[[ImageSchema], bool | None] = lambda _: None) -> list[Expected]:
    """Empty for the last scene, since nothing comes after it."""
    if scene.number + 1 >= len(event.scenes):
        return []
    following = event.scenes[scene.number + 1]
    now, then = ({id(each): each for each in one.relations} for one in (scene, following))
    later = [each for each in event.schemas if each.begins > scene.number]

    def made(schema: ImageSchema, course: Course) -> Expected:
        needed_for = [each for each in later if any(needed is schema for needed in each.requires)]
        return Expected(schema=schema, course=course, needed_for=needed_for, holds=looks(schema), said_by=event.said_by)

    return [
        *(made(each, Course.BEGINS) for key, each in then.items() if key not in now),
        *(made(each, Course.ENDS) for key, each in now.items() if key not in then),
        *(made(each, Course.STAYS) for key, each in now.items() if key in then),
    ]
