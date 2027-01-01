"""
The queries of the frames together with the semantic digital twin: its annotations and their classes can stand wherever a frame
or a name can, next to its own predicates::

    frames = Frames()
    mug = variable(Mug, world.semantic_annotations)
    entity(mug).where(frames.frame(mug).material == "ceramic", BelongsIn(thing=mug, place="Shelf"))
    set_of(action, mug).where(Causes(frame=action, state="held", of=mug))
"""

from __future__ import annotations

import typing
from collections.abc import Iterator
from dataclasses import dataclass

from krrood.entity_query_language.factories import variable
from kr_systems.cram_interface.things import HasRootBody
from kr_systems.cram_interface.world import SemanticAnnotation, World

from kr_systems.knowledge_systems import frames as frame_system
from kr_systems.knowledge_systems.frames import (
    NOT_KNOWN,
    AnswerFrames,
    FrameGenerator,
    KnowledgeBase,
    KnownFrame,
    KnownThing,
    NotKnown,
    use_otherwise,
)

from kr_systems.knowledge_systems.frames.digital_twin.correspondence import Correspondence, is_concept
from kr_systems.knowledge_systems.frames.digital_twin.describing import AnnotationDescriber
from kr_systems.knowledge_systems.frames.digital_twin.querying import Match, household_knowledge
from kr_systems.knowledge_systems.frames.digital_twin.reading import WorldReader, kind_of


class Frames(frame_system.Frames):
    """Everything that is stored, and what the annotations of the semantic digital twin have to do with it."""

    _correspondence = Correspondence()
    _latest: tuple[int, WorldReader] | None = None
    """Who read the world that was asked about last, and what the hash of that world was."""

    def _household(self) -> KnowledgeBase:
        return household_knowledge()

    def _recognise(self, anything: typing.Any) -> str | None:
        """
        The name of the frame for an annotation of the semantic digital twin, or for a class of these.  An annotation without a frame of
        its own goes by the closest one, as it does for the generator: a pencil by that of a pen.  What is annotated as a substance goes by what
        that is kept in.  A class without a frame is not known.
        """
        kind = anything if isinstance(anything, type) else type(anything)
        if not issubclass(kind, SemanticAnnotation):
            return super()._recognise(anything)
        if anything is kind:
            name = self._correspondence.frame_name(kind)
            is_unknown = self.catalogue.find(name) is None and is_concept(kind) and not self.catalogue.asking
            return None if is_unknown else self.catalogue.frame(name).name
        frame = self._annotated_as(annotation=anything)
        if frame is None or not frame.is_a("Substance"):
            return frame and frame.name
        return frame.vessels[0].name if frame.vessels else "Vessel"

    def _annotated_as(self, *, annotation: SemanticAnnotation) -> KnownThing | None:
        """The frame for what an annotation says that something is, which can be a substance."""
        kind, name = type(annotation), kind_of(annotation, self._correspondence)
        if (found := self.catalogue.find(name)) or not is_concept(kind):
            return found
        describer = AnnotationDescriber(other=self.knowledge.describer, correspondence=self._correspondence)
        if (closest := describer.closest_frame(knowledge=self.knowledge, annotation=kind)) is None:
            return None
        lineage = (general.__name__ for general in self.knowledge.kind(closest).lineage())
        return next(filter(None, map(self.catalogue.find, lineage)), None)  # what was learned since is not in these frames

    def _name_of(self, *, thing: typing.Any) -> str:
        """As :meth:`~kr_systems.knowledge_systems.frames.asking.frames.Frames._name_of`, and for something in a world what it is called there."""
        if isinstance(thing, SemanticAnnotation):
            return str(thing.name)
        return super()._name_of(thing=thing)

    def _kind_name_of(self, *, thing: typing.Any) -> str | None:
        """
        As :meth:`~kr_systems.knowledge_systems.frames.asking.frames.Frames._kind_name_of`, for an annotation by the frame that it stands for.
        What is annotated as a substance goes by what that is kept in.
        """
        kind = thing if isinstance(thing, type) else type(thing)
        if not issubclass(kind, SemanticAnnotation):
            return super()._kind_name_of(thing=thing)
        if not is_concept(kind):
            return None
        name = self._correspondence.frame_name(kind)
        known = self.catalogue.find(name)
        is_container = thing is not kind and known is not None and known.is_a("Substance") and bool(known.vessels)
        return known.vessels[0].name if is_container else name

    def _more_general(self, *, thing: typing.Any) -> Iterator[KnownFrame]:
        """As :meth:`~kr_systems.knowledge_systems.frames.asking.frames.Frames._more_general`, the closest frame for an annotation first."""
        name = self._kind_name_of(thing=thing)
        is_without_frame = isinstance(thing, SemanticAnnotation) and name is not None and self._exactly_named(name=name) is None
        if is_without_frame and (closest := self._annotated_as(annotation=thing)) is not None:
            yield closest
        yield from super()._more_general(thing=thing)

    def _in_its_world(self, thing: typing.Any) -> SeenThing | None:
        if not isinstance(thing, HasRootBody) or thing._world is None:
            return None
        return self._seen_thing(annotation=thing, name=self._reader_of(thing._world).name_of(thing))

    def _seen_thing(
        self, *, annotation: HasRootBody, name: str, stands_on: SeenThing | None = None
    ) -> SeenThing | None:
        """Something in a world with the frame for it, or None if there is none."""
        if (frame := self.catalogue.meant_by(annotation)) is None:
            return None
        said = self._annotated_as(annotation=annotation)
        contents = said if said is not None and said.is_a("Substance") else None
        return SeenThing(
            frame=frame, annotation=annotation, name=name, stands_on=stands_on, contents=contents, frames=self
        )

    def _said_by_world(self, thing: typing.Any, slot: str) -> typing.Any:
        """
        What the world says of the thing that an annotation is about, as that world is now::

            frames.frame(mug).material  # steel if somebody noted that, and else ceramic, as for any mug
            LocationOf(thing=mug)       # the table that it stands on, to be compared with an annotation or with the name of a kind
            BelongsIn(thing=mug, ...)   # still about where such things are kept
        """
        if not isinstance(thing, HasRootBody) or thing._world is None:
            return None
        reader = self._reader_of(thing._world)
        return self._place_of(thing, reader) if slot == "location" else reader.said_of(thing).get(slot)

    def _place_of(self, thing: HasRootBody, reader: WorldReader) -> SeenThing | NotKnown | None:
        if reader.is_held(thing):
            return NOT_KNOWN  # it is in no place, and certainly not where such things are kept
        surfaces = reader.surfaces()
        if any(surface is thing for surface in surfaces.values()):
            return None
        support = reader.support_of(thing, surfaces.values())
        return self._seen_thing(annotation=support, name=reader.name_of(support)) if support is not None else None

    def _reader_of(self, world: World) -> WorldReader:
        """The same one for as long as there is nothing else in the world, since it measures every body."""
        if self._latest is None or self._latest[0] != hash(world) or self._latest[1].world is not world:
            self._latest = hash(world), WorldReader(world=world, context="", includes_floor=True)
        return self._latest[1]

    def of_world(self, reader: WorldReader) -> AnswerFrames:
        """
        A frame of its own for everything in the semantic digital twin, without any instruction: every thing, place, door,
        handle and wall, with what was seen of it and what is usual, its parts, and what such things are used for::

            here = frames.of_world(WorldReader(world=world, context="kitchen"))
            part = here.things()
            entity(part).where(part.part_of == here.frame_of(fridge))

        :meth:`in_world` is about what is usual of what is there, and this is about the things themselves.
        """
        generator = FrameGenerator(knowledge=self.knowledge, learning=False)
        return self.in_answer(generator.recognise(reader.beliefs()).representation(), reader)

    def in_world(self, reader: WorldReader) -> SeenThing:
        """Everything that is in a room of the semantic digital twin, places included, as a variable of EQL."""
        surfaces = reader.surfaces()
        places = {}
        for name, surface in surfaces.items():
            if place := self._seen_thing(annotation=surface, name=name):
                places[name] = place
        on = {id(thing): name for name, things in reader.things_by_surface(surfaces).items() for thing in things}
        seen = list(places.values())
        for thing in reader.things():
            place = places.get(on.get(id(thing)))
            if found := self._seen_thing(annotation=thing, name=reader.name_of(thing), stands_on=place):
                seen.append(found)
        return variable(SeenThing, seen)


use_otherwise(Frames)


@dataclass(frozen=True, kw_only=True, eq=False, repr=False)
class SeenThing(Match):
    """
    Something in the semantic digital twin, with the stored frame for such things.  All that can be asked of that can be asked of this
    as well, such as ``seen.belongs_in("Fridge")`` or ``seen.material``, and it can be asked for: ``action.involves(seen)``.
    What the world says of a slot counts first, and ``seen.known`` is what is usual of such things.
    """

    frame: KnownThing
    name: str
    """What the frame system calls it."""
    stands_on: SeenThing | None = None
    """The place where it is.  None for a place, and for what is in the hand or on nothing."""
    contents: KnownThing | None = None
    """The substance that it was named after: milk for a carton that is annotated as milk."""

    frames: Frames | None = None
    """Who knows how to ask the world."""

    def __getattr__(self, name: str) -> typing.Any:
        if name.startswith("_") or "frame" not in self.__dict__:
            raise AttributeError(name)
        is_slot = name not in self.frame.__dict__ and not hasattr(type(self.frame), name)
        if is_slot and self.frames and (seen := self.frames.seen(self.annotation, name)) is not None:
            return seen
        return getattr(self.frame, name)

    @property
    def __class__(self) -> type:
        """It passes for an instance of the class of the frame as well, so ``HasType(variable=seen, types_=Vessel)`` finds vessels."""
        return self.frame.frame_class or type(self)

    def __repr__(self) -> str:
        return self.name

    def __eq__(self, other: object) -> bool:
        """It is the thing itself, or something with the frame that is meant: ``LocationOf(thing=mug) == table``, or ``== "Table"``."""
        if isinstance(other, HasRootBody):
            return self.annotation is other
        if type(other) is SeenThing:
            return self.annotation is other.annotation
        return self.name == other or self.frame == other or (self.contents is not None and self.contents == other)

    def __hash__(self) -> int:
        return hash(id(self.annotation))

    def is_a(self, kind: typing.Any) -> bool:
        """
        As for its frame, and for what is in it: a carton of milk is a vessel, and a drink as well.  For a class of annotations that has
        no frame, it is what ``isinstance`` says, as in CRAM.
        """
        if isinstance(kind, type) and issubclass(kind, SemanticAnnotation) and self.frames.catalogue.meant_by(kind) is None:
            return isinstance(self.annotation, kind)
        if self.frame.is_a(kind):
            return True
        return self.contents is not None and (self.contents.is_a(kind) or self.frames.catalogue.meant_by(kind) == "Vessel")

    @property
    def places(self) -> list[KnownFrame]:
        """Where it is usually kept, the likeliest first.  With a box of cereal that goes by the cereal, and a milk carton has a place of its own."""
        if self.contents is None or self.frame.name.startswith(self.contents.name):
            return self.frame.places
        knowledge = self.frames.knowledge
        if (said := knowledge.describer.place_of_contents(knowledge, self.contents.name)) is None:
            return self.frame.places
        names = (said.value, *(value for value, _ in said.others))
        return [place for place in map(self.frames.catalogue.find, names) if place]

    def belongs_in(self, place: typing.Any) -> bool:
        """Whether it is usually kept there, by its :attr:`places`."""
        return self.frame.is_in_one_of(place=place, homes=self.places)

    def could_go_in(self, place: typing.Any) -> bool:
        """Whether it is usually kept there, or could be if nothing of that is there."""
        return self.frame.is_in_one_of(place=place, homes=[*self.places, *self.frame.other_homes()])

    @property
    def known(self) -> KnownThing:
        """What is stored of such things in general."""
        return self.frame

    @property
    def is_in_place(self) -> bool | NotKnown:
        """Whether it is where such things are usually kept.  Not known if it is nowhere, or nobody said where that is."""
        if self.stands_on is None or not (usual := self.places):
            return NOT_KNOWN
        place = self.stands_on.frame
        return any(place.is_a(each) or each.is_a(place) for each in usual)
