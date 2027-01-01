"""
Frames for KRROOD's entity query language (EQL), slot by slot, so that they are queried like everything else in CRAM, and
together with the semantic digital twin.  An answer needs nothing for this: its frames and slots are dataclasses already.
Stored knowledge consists of classes, which EQL does not look into, so it is laid out as objects.

::

    slot = variable(KnownSlot, known_slots(knowledge))
    light = entity(slot).where(slot.name == "weight", slot.typical < 0.2)

    match = variable(Match, matches(representation, reader))
    mugs = entity(match.annotation).where(match.frame.kind == "Mug")

For most questions ``asking.py`` is simpler.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from kr_systems.cram_interface.things import HasRootBody

from kr_systems.knowledge_systems import frames as frame_system
from kr_systems.knowledge_systems.frames import (
    FrameNode,
    KnowledgeBase,
    KnownFrame,
    Representation,
    household,
    known_frames,
)

from kr_systems.knowledge_systems.frames.digital_twin.describing import AnnotationDescriber
from kr_systems.knowledge_systems.frames.digital_twin.reading import WorldReader


@dataclass(frozen=True, kw_only=True, eq=False)
class Match:
    """A frame, and what it is about in the semantic digital twin."""

    frame: FrameNode | KnownFrame
    """One of an answer, or one that is stored and says what is typical of such things."""
    annotation: HasRootBody


def learn_library(knowledge: KnowledgeBase) -> None:
    """Take in everything that was written down for households, and what the annotations say of these things."""
    frame_system.learn_library(knowledge, AnnotationDescriber(other=household()))


def household_knowledge(learned: Path | None = None) -> KnowledgeBase:
    """
    What to start with: everything that is written down for households, so that nothing depends on what is met first.

    :param learned: a file with what was learned before, if there is one yet.  A guess in it gives way to what is written down.
    :raises FileError: if that file is damaged, or from another version.
    """
    describer = AnnotationDescriber(other=household())
    is_there = learned is not None and learned.exists()
    knowledge = KnowledgeBase.load(learned, describer) if is_there else KnowledgeBase(describer=describer)
    learn_library(knowledge)
    return knowledge


def matches(representation: Representation, reader: WorldReader) -> list[Match]:
    """The frames of an answer that are about something in the world, each with the annotation of that."""
    found = []
    for frame in representation.frames:
        name = frame.grounding.entity if frame.grounding else None
        if name is not None and (annotation := reader.find(name)) is not None:
            found.append(Match(frame=frame, annotation=annotation))
    return found


def typical_of(reader: WorldReader, knowledge: KnowledgeBase) -> list[Match]:
    """Everything that is in the room, places included, each with the stored frame for such things if there is one."""
    frames = {frame.name: frame for frame in known_frames(knowledge, reader.context) if frame.sort == "thing"}
    kinds = [(surface, reader.kind_of_surface(surface)) for surface in reader.surfaces().values()]
    kinds += [(thing, reader.kind_of_thing(thing)) for thing in reader.things()]
    return [Match(frame=frames[name], annotation=each) for each, name in kinds if name in frames]
