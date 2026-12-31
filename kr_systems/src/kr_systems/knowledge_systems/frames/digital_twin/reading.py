"""
Asks the world agent what is in a world of the semantic digital twin, and says it in the words of the frame generator, as
a ``Beliefs``.  It only says what is in that world.  What is not in there is left out, so that the frames fill it with
their defaults.
"""

from __future__ import annotations

import re
import typing
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from kr_systems import NotKnown, WorldFacts
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Agent
from semantic_digital_twin.semantic_annotations.mixins import (
    HasFillLevel,
    HasMovableJoint,
    HasRootBody,
    HasSupportingSurface,
    IsGraspable,
)
from semantic_digital_twin.semantic_annotations.natural_language import (
    NaturalLanguageDescription,
    NaturalLanguageWithTypeDescription,
)
from semantic_digital_twin.semantic_annotations.part_whole.furniture_parts import (
    HasDoors,
)
from semantic_digital_twin.semantic_annotations.part_whole.relationship import HasParts
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    BottleCap,
    Container,
    Cooktop,
    Door,
    DrinkingContainer,
    Floor,
    Furniture,
    Handle,
    Human,
    KitchenIsland,
    Lid,
    Microwave,
    Oven,
    Rim,
    Room,
    Sink,
    UnknownObject,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Color
from semantic_digital_twin.world_description.world_entity import (
    Body,
    SemanticAnnotation,
)

from kr_systems.world.world_agent import (
    AnnotationsOf,
    Box,
    BoxAround,
    CarrierOf,
    DistanceBeside,
    FillLevelOf,
    GapBelow,
    HangsFrom,
    HeightOfTopOf,
    IsOpen,
    IsShutAway,
    MassOf,
    MovesWith,
    NotedOf,
    PartsOf,
    PositionOf,
    RestsOn,
    RoomInside,
    RoomOf,
    ShownColor,
    WholesOf,
    agent_for,
)

from kr_systems.knowledge_systems.frames import Beliefs, Component, Look, Sighting, Someone, Value

from kr_systems.knowledge_systems.frames.digital_twin.annotations import DescribedSurface, HouseholdState, NamedSpot
from kr_systems.knowledge_systems.frames.digital_twin.correspondence import Correspondence

MM = 1000.0
"""The semantic digital twin measures in metres, and the frames in millimetres."""
ML = 1e6
"""Cubic metres there, millilitres here."""
PLACES = Sink | Cooktop | Oven | Microwave | KitchenIsland
"""Where things are put as well, although the annotations do not say that these support anything."""
PARTS = (Handle, Rim, BottleCap, Lid)
"""What belongs to a thing and is not one by itself, although it can be grasped.  A lid is one while it is off."""
HUES = (
    (15, "red"), (42, "orange"), (70, "yellow"), (165, "green"), (195, "turquoise"), (255, "blue"), (300, "purple"), (345, "pink"),
    (360, "red"),
)  # fmt: skip
"""Up to which angle on the wheel of colours people use which word."""
TOLERANCE = 0.05
"""In m.  Two surfaces whose distance differs by less are equally near."""

Annotated = typing.TypeVar("Annotated", bound=SemanticAnnotation)


@dataclass(kw_only=True)
class WorldReader:
    """
    What can be said about one room of a world.

    :param room: the room that is meant.  Without one it is the room that the robot is in, or everything there is.
    """

    world: World
    context: str
    """Which room this is.  What is learned about places is kept apart by this name."""
    room: Room | None = None
    reach: float = 1.0
    """In m.  How far from a surface the robot, or a person, still counts as being at it."""
    sees_parts: bool = True
    """Whether caps are told as things of their own."""
    includes_floor: bool = False
    """Whether the floor is told as a surface even if nothing lies on it."""
    includes_shut: bool = True
    """Whether furniture is told that has to be opened first.  Nothing is said of what is in there."""
    destination: str | None = None
    """Where the robot was sent.  Of several surfaces above each other, it is at this one."""
    correspondence: Correspondence = field(default_factory=Correspondence)
    facts: WorldFacts | None = None
    """Whom to ask about that world.  Without one it is the world agent for it."""
    _by_name: tuple[int, dict[str, list[HasRootBody]]] | None = field(default=None, repr=False)
    """All annotations by their full names, and the version of the world that this is about."""

    # The whole ----------------------------------------------------------------------------

    def beliefs(self, looking_at: Iterable[str] | None = None, visit: str | None = None) -> Beliefs:
        """
        :param looking_at: the surfaces that are in view.  Without that, all that are not shut.
        :param visit: which visit to the room this is, if that is known.
        """
        surfaces = self.usable_surfaces()
        wanted = [n for n, s in surfaces.items() if not self.is_shut(s)] if looking_at is None else list(looking_at)
        on = self.things_by_surface(surfaces)
        room = self.room_of_robot()
        components = self.components(surfaces)
        return Beliefs(
            context=self.context,
            room=self.sort_of_room(room) if room else None,
            surfaces={name: self.kind_of_surface(surface) for name, surface in surfaces.items()},
            inside=self._wholes(surfaces, components),
            components={name: self._component(each, surfaces, components) for name, each in components.items()},
            robot=self.name_of(self.robot) if self.robot else None,
            robot_at=self.robot_at(surfaces),
            held=self.held(),
            views={name: self._look(surfaces[name], on[name]) for name in wanted},
            people=self.people(surfaces),
            visit=visit,
        )

    def annotations(self, kind: type[Annotated]) -> list[Annotated]:
        return [annotation for annotation in self.world.semantic_annotations if isinstance(annotation, kind)]

    def ask(self, question: typing.Any) -> typing.Any:
        """What the world agent says, or None if that is not known or does not apply."""
        holds = (self.facts or agent_for(self.world)).ask(question, asked_by="frames").holds
        return None if isinstance(holds, NotKnown) else holds

    # Names --------------------------------------------------------------------------------

    def name_of(self, annotation: HasRootBody) -> str:
        """
        What it is called in the beliefs, and so in the answer.  That is its full name in the world, prefix included.  If
        something else has the same full name, the id of its body is added, so that no two things are ever mixed up.
        """
        name = str(annotation.name)
        others = {other.root.id for other in self._named().get(name, ()) if other.root.id != annotation.root.id}
        return f"{name}#{annotation.root.id}" if others else name

    def find(self, name: str) -> HasRootBody | None:
        """The way back: the annotation of what an answer calls by this name."""
        surface = self.surfaces().get(name)
        among = [*self.things(), *self.annotations(HasRootBody)]
        return surface or next((annotation for annotation in among if self.name_of(annotation) == name), None)

    def _named(self) -> dict[str, list[HasRootBody]]:
        version = hash(self.world)  # it is another one after every change of what there is
        if self._by_name is None or self._by_name[0] != version:
            by_name: dict[str, list[HasRootBody]] = {}
            for annotation in self.annotations(HasRootBody):
                by_name.setdefault(str(annotation.name), []).append(annotation)
            self._by_name = version, by_name
        return self._by_name[1]

    # The room -----------------------------------------------------------------------------

    @property
    def robot(self) -> AbstractRobot | None:
        return next(iter(self.annotations(AbstractRobot)), None)

    def room_of_robot(self) -> Room | None:
        if self.room or not self.robot:
            return self.room
        return self.ask(RoomOf(thing=self.robot))

    def sort_of_room(self, room: Room) -> str | None:
        """The frame for such rooms, by its annotation or else by what it is called."""
        if type(room) is not Room and self.correspondence.annotation(type(room).__name__) is type(room):
            return self.correspondence.frame_name(type(room))
        called = self.correspondence.annotation(str(room.name.name))
        return called.__name__ if called and issubclass(called, Room) else None

    # Surfaces -----------------------------------------------------------------------------

    def surfaces(self) -> dict[str, HasRootBody]:
        """Everything in the room that things can be on or in, by name.  The floor counts if something lies on it."""
        room = self.room_of_robot()
        found: dict[str, HasRootBody] = {}
        for surface in self.annotations(HasRootBody):
            if not isinstance(surface, HasSupportingSurface | PLACES) or isinstance(surface, Floor):
                continue
            if isinstance(surface, IsGraspable) and not isinstance(surface, Furniture):  # a plate, but not a drawer
                continue
            if self._is_only_a_frame(surface):
                continue
            if room is None or self._is_at(room.floor, surface):
                found[self._new_name(surface, found)] = surface
        for floor in [room.floor] if room else self.annotations(Floor):
            if self.includes_floor or any(
                self.support_of(thing, [*found.values(), floor]) is floor for thing in self.things()
            ):
                found[self._new_name(floor, found)] = floor
        return found

    def usable_surfaces(self) -> dict[str, HasRootBody]:
        """Those that a robot can put things on, or take them from."""
        return {n: s for n, s in self.surfaces().items() if self.includes_shut or not self.is_shut(s)}

    def _is_only_a_frame(self, surface: HasRootBody) -> bool:
        """
        Whether things are only in its shelves and drawers, which are listed by themselves.  An island with drawers can be annotated like that as well, and has things on top.
        """
        inside = [*getattr(surface, "shelf_layers", ()), *getattr(surface, "drawers", ())]
        if not inside or getattr(surface, "doors", ()):
            return False
        return not any(
            self.ask(RestsOn(thing=thing, carrier=surface)) for thing in self.things() if not isinstance(thing, Door)
        )

    def _new_name(self, annotation: HasRootBody, taken: typing.Container[str]) -> str:
        """One body can be annotated as two surfaces."""
        name = self.name_of(annotation)
        return name if name not in taken else f"{name}#{annotation.id}"

    def kind_of_surface(self, surface: HasRootBody) -> str:
        return kind_of(surface, self.correspondence)

    def components(self, surfaces: dict[str, HasRootBody]) -> dict[str, HasRootBody]:
        """
        What else has an annotation: walls, doors, handles and legs, and furniture of which only the drawers are surfaces.
        What belongs to a thing that can be carried is told with that thing, and an opening is nothing that is there.
        """
        room, known = self.room_of_robot(), {each.root.id for each in (*surfaces.values(), *self.things())}
        found: dict[str, HasRootBody] = {}
        for each in self.annotations(HasRootBody):
            if isinstance(each, Floor) and room is not None and each is not room.floor:
                continue
            if isinstance(each, Agent | HasFillLevel | HouseholdState | NamedSpot | UnknownObject):
                continue
            if each.root.id in known or self._is_carried(each) or kind_of(each, self.correspondence) is None:
                continue
            if room is None or self._is_at(room.floor, each):
                found[self._new_name(each, found)] = each
        return found

    def _is_carried(self, part: HasRootBody) -> bool:
        """Whether it is on something that can be picked up, or on the robot."""
        carried = {each.root.id for each in (*self.things(), *self.annotations(Agent))}
        return any(each.root.id in carried for each in self.ask(HangsFrom(thing=part)))

    def _component(
        self, each: HasRootBody, surfaces: dict[str, HasRootBody], components: dict[str, HasRootBody]
    ) -> Component:
        names = {id(other): name for name, other in (*surfaces.items(), *components.items())}
        state = {"open": self._is_open(each)} if isinstance(each, HasMovableJoint) and each.movable_joint else {}
        whole = names.get(id(self._owner_of(each, names)))
        return Component(kind=kind_of(each, self.correspondence), part_of=whole, state=state)

    def _owner_of(self, part: HasRootBody, names: dict[int, str]) -> HasRootBody | None:
        """What lists it among its parts, or else the closest thing that carries it."""
        above = [each for each in self.ask(HangsFrom(thing=part)) if not isinstance(each, Floor)]
        return next((each for each in (*self.ask(WholesOf(part=part)), *above) if id(each) in names), None)

    def _wholes(self, surfaces: dict[str, HasRootBody], components: dict[str, HasRootBody]) -> dict[str, str]:
        """The furniture that each shelf, drawer or other surface is a part of, by its name or else by its kind."""
        names = {id(each): name for name, each in (*surfaces.items(), *components.items())}
        found = {}
        for name, surface in surfaces.items():
            if (whole := self._whole_of(surface)) is not None:
                found[name] = names.get(id(whole)) or self.kind_of_surface(whole)
        return found

    def _whole_of(self, surface: HasRootBody) -> HasRootBody | None:
        """The closest piece of furniture that carries it."""
        above = self.ask(HangsFrom(thing=surface))
        kinds = Furniture | HasSupportingSurface
        return next((each for each in above if isinstance(each, kinds) and not isinstance(each, Floor)), None)

    def is_shut(self, surface: HasRootBody) -> bool:
        """Whether one has to open something before one can see what is in there."""
        return self.ask(IsShutAway(furniture=surface))

    def _is_open(self, part: HasMovableJoint) -> bool:
        """Something without a joint cannot be shut."""
        return self.ask(IsOpen(part=part)) is not False

    def look(self, name: str) -> Look:
        """What there is to see on a surface."""
        surfaces = self.surfaces()
        return self._look(surfaces[name], self.things_by_surface(surfaces)[name])

    def _look(self, surface: HasRootBody, things: list[HasRootBody]) -> Look:
        seen = self._noted(surface, "clean")
        if isinstance(surface, HasMovableJoint) or (isinstance(surface, HasDoors) and surface.doors):
            seen["open"] = not self.is_shut(surface)
        return Look(things=[self.sighting(thing) for thing in things], surface_state=seen)

    # Where things are ---------------------------------------------------------------------

    def things(self) -> list[HasRootBody]:
        """Everything that could be picked up, once each, although a body may have several annotations."""
        parts = {id(part) for whole in self.annotations(HasParts) for part in whole.parts}
        found: dict[typing.Any, list[HasRootBody]] = {}
        for thing in self.annotations(HasRootBody):
            if isinstance(thing, (IsGraspable, UnknownObject, NaturalLanguageDescription)):
                is_part = isinstance(thing, PARTS) and not (isinstance(thing, Lid) and self._is_loose(thing))
                if not isinstance(thing, Furniture) and not is_part and id(thing) not in parts:
                    found.setdefault(thing.root.id, []).append(thing)
        return [min(same, key=self._vagueness) for same in found.values()]

    def _is_loose(self, lid: Lid) -> bool:
        """Whether it covers nothing at the moment, and lies about like any other thing."""
        above = lid.root.parent_kinematic_structure_entity
        return not any(isinstance(a, IsGraspable) for a in self._annotations_of(above)) if above else True

    def _vagueness(self, thing: HasRootBody) -> int:
        """Of several annotations of one body, a word says more than nothing, and a class more than a word."""
        if isinstance(thing, UnknownObject):
            return 3
        if isinstance(thing, NaturalLanguageDescription):
            return 2
        return 0 if isinstance(thing, Container) else 1  # milk that is in a carton is handled as the carton

    def things_by_surface(self, surfaces: dict[str, HasRootBody]) -> dict[str, list[HasRootBody]]:
        names = {id(surface): name for name, surface in surfaces.items()}
        on: dict[str, list[HasRootBody]] = {name: [] for name in surfaces}
        held = self._in_hand()
        for thing in self.things():
            if thing not in held and (support := self.support_of(thing, surfaces.values())) is not None:
                on[names[id(support)]].append(thing)
        return on

    def support_of(self, thing: HasRootBody, surfaces: Iterable[HasRootBody]) -> HasRootBody | None:
        """
        What a thing is on.  Whatever was put there with ``add_object`` hangs from it in the kinematic structure.  For
        everything else it is worked out from what touches it from below.
        """
        return self.ask(CarrierOf(thing=thing, among=[*surfaces]))

    def held(self) -> Sighting | None:
        in_hand = self._in_hand()
        return self.sighting(in_hand[0]) if in_hand else None

    def _in_hand(self) -> list[HasRootBody]:
        """What moves along with the robot without being a part of it."""
        robot = self.robot
        return [each for each in self.things() if self.ask(MovesWith(thing=each, carrier=robot))] if robot else []

    # Who is where -------------------------------------------------------------------------

    def robot_at(self, surfaces: dict[str, HasRootBody] | None = None) -> str | None:
        """The surface in front of the robot, or None if there is none or no robot."""
        surfaces = self.usable_surfaces() if surfaces is None else surfaces
        return self._nearest(self.ask(PositionOf(thing=self.robot)), surfaces, self.destination) if self.robot else None

    def _nearest(self, where: np.ndarray, surfaces: dict[str, HasRootBody], preferred: str | None = None) -> str | None:
        near = {name: self.distance_to(where, s.root) for name, s in surfaces.items() if not isinstance(s, Floor)}
        name = min(near, key=lambda each: (round(near[each], 3), -self._top_of(surfaces[each]), each), default=None)
        if name is not None and near[name] <= self.reach:
            is_as_near = preferred in near and near[preferred] <= near[name] + TOLERANCE
            return preferred if is_as_near else name
        return next((name for name, s in surfaces.items() if isinstance(s, Floor)), None)

    def _top_of(self, surface: HasRootBody) -> float:
        """Of a worktop and the drawers below it, somebody stands at the worktop."""
        return self.ask(HeightOfTopOf(thing=surface)) or 0.0

    def surface_near(self, where: np.ndarray) -> str | None:
        """The surface that somebody who stands at a point is at."""
        return self._nearest(where, self.usable_surfaces())

    def surface_under(self, where: np.ndarray) -> str | None:
        """The surface that something at a point is on or in.  Of several above each other, it is the closest one."""
        asked = {name: self.ask(GapBelow(point=where, thing=each)) for name, each in self.usable_surfaces().items()}
        gaps = {name: gap for name, gap in asked.items() if gap is not None}
        name = min(gaps, key=lambda each: (gaps[each], each), default=None)
        return name if name is not None and gaps[name] <= self.reach else None

    def people(self, surfaces: dict[str, HasRootBody] | None = None) -> list[Someone] | None:
        """Everybody who is annotated.  None if there is nobody, since that may only mean that nobody has looked."""
        surfaces = self.usable_surfaces() if surfaces is None else surfaces
        found = []
        for human in self.annotations(Human):
            spot = self._spot_of(human)
            at = self._nearest(self.ask(PositionOf(thing=human)), surfaces)
            found.append(Someone(name=self.name_of(human), at=at, seat=spot.label if spot else None))
        return found or None

    # Single things ------------------------------------------------------------------------

    def sighting(self, thing: HasRootBody) -> Sighting:
        spot = self._spot_of(thing)
        return Sighting(
            name=self.name_of(thing),
            category=self.kind_of_thing(thing),
            features=self._features(thing),
            state=self._moment(thing),
            spot=spot.label if spot else None,
            parts=self._seen_parts(thing) if self.sees_parts else {},
        )

    def said_of(self, annotation: HasRootBody) -> dict[str, Value]:
        """
        Everything that the world says of one thing or place, by the names of slots.  What it does not say is left out.  More than in a
        :meth:`sighting`, since a camera does not see what something weighs.
        """
        said: dict[str, Value] = {}
        if any(thing.root.id == annotation.root.id for thing in self.things()):
            said |= self._features(annotation) | self._moment(annotation)
            if (extent := self.extent_of(annotation.root)) is not None:
                said["length"] = rounded(max(extent.size[:2]) * MM)
            if (mass := self.ask(MassOf(thing=annotation))) is not None:
                said["weight"] = rounded(mass)
        if (color := self.ask(ShownColor(thing=annotation))) is not None:
            said["colour"] = word_for(color)
        if self.robot is not None:
            said["held"] = self.is_held(annotation)
        if isinstance(annotation, HasMovableJoint) and annotation.movable_joint or getattr(annotation, "doors", ()):
            said["open"] = not self.is_shut(annotation)
        return said | self._noted(annotation, "used", "broken", "clean", "material", "has_handle")

    def _noted(self, thing: HasRootBody, *names: str) -> dict[str, Value]:
        """What somebody noted of it under these names, in whatever annotation."""
        noted = {name: self.ask(NotedOf(thing=thing, name=name)) for name in names}
        return {name: value for name, value in noted.items() if value is not None}

    def is_held(self, thing: HasRootBody) -> bool:
        return any(each.root.id == thing.root.id for each in self._in_hand())

    def kind_of_thing(self, thing: HasRootBody) -> str | None:
        return kind_of(thing, self.correspondence)

    def _features(self, thing: HasRootBody) -> dict[str, Value]:
        features: dict[str, Value] = {}
        if (extent := self.extent_of(thing.root)) is not None:
            features["width"] = rounded(min(extent.size[:2]) * MM)
            features["height"] = rounded(extent.size[2] * MM)
        features |= self._noted(thing, "has_handle", "material")
        if self._parts(thing, Handle):
            features["has_handle"] = True
        return features

    def _moment(self, thing: HasRootBody) -> dict[str, Value]:
        moment: dict[str, Value] = {}
        has_contents = any(isinstance(each, HasFillLevel) for each in self._annotations_of(thing.root))
        if caps := self._parts(thing, BottleCap):
            moment["open"] = self._is_open(caps[0])
        elif has_contents or isinstance(thing, DrinkingContainer):  # there is an opening, and nothing on it
            moment["open"] = True
        moment |= self._noted(thing, "broken", "used")
        if (capacity := self.ask(RoomInside(thing=thing, from_outside=True))) is not None:
            moment["capacity"] = rounded(capacity * ML)
        if (level := self.ask(FillLevelOf(thing=thing))) is not None:
            moment["empty"] = level <= 0
        return moment

    def _seen_parts(self, thing: HasRootBody) -> dict[str, Sighting]:
        caps = self._parts(thing, BottleCap)
        if not caps:
            return {}
        kind, state = self.correspondence.frame_name(type(caps[0])), {"open": self._is_open(caps[0])}
        return {"cap": Sighting(name=self.name_of(caps[0]), category=kind, state=state)}

    def _parts(self, thing: HasRootBody, kind: type | tuple[type, ...]) -> list[HasRootBody]:
        """Parts that the annotation lists, and those that are only mounted on the same body."""
        return [each for each in self.ask(PartsOf(whole=thing)) if isinstance(each, kind)]

    def _annotations_of(self, body: Body) -> list[HasRootBody]:
        """Those that are about this body, and not about something that it is a part of."""
        return [each for each in self.ask(AnnotationsOf(thing=body)) if isinstance(each, HasRootBody)]

    # Geometry -----------------------------------------------------------------------------

    def _spot_of(self, thing: HasRootBody) -> NamedSpot | None:
        return next((spot for spot in self.annotations(NamedSpot) if self._is_at(spot, thing)), None)

    def extent_of(self, body: Body) -> Box | None:
        """The box around it in its own frame.  None if it has no geometry."""
        return self.ask(BoxAround(thing=body))

    def _is_at(self, area: typing.Any, thing: HasRootBody) -> bool:
        """Whether something is over an area, seen from above."""
        return self.distance_to(self.ask(PositionOf(thing=thing)), area.root) == 0.0

    def distance_to(self, where: np.ndarray, body: typing.Any) -> float:
        """How far a point is from the box around a body, seen from above, in metres."""
        return self.ask(DistanceBeside(point=where, thing=body))


def kind_of(annotation: SemanticAnnotation, correspondence: Correspondence) -> str | None:
    """The name of the frame for something in the digital twin, or None if it does not say what it is."""
    if isinstance(annotation, DescribedSurface):
        return camel_case(annotation.description)
    if isinstance(annotation, UnknownObject):
        return None
    if isinstance(annotation, NaturalLanguageDescription):
        words = annotation.type_description if isinstance(annotation, NaturalLanguageWithTypeDescription) else None
        return camel_case(words) if words else None
    return correspondence.frame_name(type(annotation))


def word_for(color: Color) -> str:
    """What people call a colour."""
    hue, saturation, value = color.hue * 360, color.saturation, color.value
    for holds, word in (
        (color.opacity < 0.5, "clear"),
        (value < 0.2, "black"),
        (saturation < 0.15, "white" if value > 0.85 else "grey"),
        (15 <= hue < 50 and value < 0.7, "brown"),
        (20 <= hue < 60 and saturation < 0.4, "beige"),
    ):
        if holds:
            return word
    return next(word for end, word in HUES if hue <= end)


def camel_case(words: str) -> str:
    return "".join(word[:1].upper() + word[1:] for word in re.split(r"[^A-Za-z0-9]+", words) if word)


def rounded(value: float) -> float:
    return round(float(value), 3)
