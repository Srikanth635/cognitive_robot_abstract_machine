"""Holds what is seen against what was said of a scene.  Whoever looks says what holds, such as the folder ``digital_twin`` from a semantic digital twin."""

from __future__ import annotations

import typing
from collections.abc import Callable

from kr_systems import Evidence

from kr_systems.knowledge_systems.image_schemas.events import Event, Scene
from kr_systems.knowledge_systems.image_schemas.schemas import ImageSchema

Looks = Callable[[ImageSchema], bool | None]
"""Whether a schema holds now, or None if that cannot be seen."""


def fits(scene: Scene, others: typing.Iterable[Scene], looks: Looks) -> bool:
    """Whether the world looks like a scene: what holds in it is seen, and what only holds in the others is not."""
    here = {_key(each) for each in scene.relations}
    elsewhere = [each for other in others for each in other.relations if _key(each) not in here]
    seen, unseen = [looks(each) for each in scene.relations], [looks(each) for each in elsewhere]
    return any(each is not None for each in (*seen, *unseen)) and False not in seen and True not in unseen


def scenes_like_now(event: Event, looks: Looks) -> list[Scene]:
    """The scenes that the world could be in now.  There are several if they only differ in what cannot be seen."""
    return [scene for scene in event.scenes if fits(scene, event.scenes, looks)]


def compare(scene: Scene, looks: Looks, *, source: str, is_simulation: bool = True) -> list[ImageSchema]:
    """
    Adds what is seen now to every relation of a scene that is taken to go on, as evidence for or against it.

    :param source: who looked.
    :param is_simulation: whether nothing real was looked at.
    :return: the relations that are not so.  Those that nobody can see are not among them, see :func:`cannot_be_told`.
    """
    wrong = []
    for schema in scene.relations:
        holds = looks(schema)
        if holds is None:
            continue
        what = f"in scene {scene.number + 1}, {schema} {'holds' if holds else 'does not hold'}"
        schema.evidence.append(Evidence(agrees=holds, what=what, source=source, is_simulation=is_simulation))
        if not holds:
            wrong.append(schema)
    return wrong


def cannot_be_told(scene: Scene, looks: Looks) -> list[ImageSchema]:
    """What is said to hold in a scene, and nobody can see whether it does.  What only follows from something else is left out."""
    return [each for each in scene.relations if each.follows_from is None and looks(each) is None]


def _key(schema: ImageSchema) -> tuple[typing.Any, ...]:
    return type(schema), schema.named
