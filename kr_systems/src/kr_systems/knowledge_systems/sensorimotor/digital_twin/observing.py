"""
Reads from segmind which contacts were really made and broken.

======================================  ==================================
segmind                                 here
======================================  ==================================
GraspEvent                              the hand touches the thing
LossOfGraspEvent                        the hand leaves the thing
ContactEvent, SupportEvent              the thing touches another
LossOfContactEvent, LossOfSupportEvent  the thing leaves another
======================================  ==================================

segmind reports a support only once the thing is out of the hand, and the contact with the same surface as soon as it is there.  So whichever of the
two comes first counts.  It works on geometry, so it says that something happened and not how it would be sensed.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from segmind.datastructures.events import (
    ContactEvent,
    DetectionEvent,
    GraspEvent,
    LossOfContactEvent,
    LossOfGraspEvent,
    LossOfSupportEvent,
    SupportEvent,
)
from segmind.detectors.agent_event_detector_nodes import GraspDetector
from segmind.detectors.spatial_relation_detector_nodes import SupportDetector
from segmind.event_segmentation import Segmind
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

from kr_systems.knowledge_systems.sensorimotor import Observation

MADE = (GraspEvent, ContactEvent, SupportEvent)
BROKEN = (LossOfGraspEvent, LossOfContactEvent, LossOfSupportEvent)


@dataclass(kw_only=True)
class SegmindObserver:
    """Has segmind look at some bodies whenever it is told to, and keeps what it saw."""

    world: World
    bodies: Iterable[Body]
    seen: list[Observation] = field(default_factory=list)
    segmind: Segmind = field(init=False)
    _read: int = field(default=0, init=False)
    _touching: set[tuple[Body, Body]] = field(default_factory=set, init=False)

    def __post_init__(self) -> None:
        self.segmind = Segmind.create_for_bodies(
            world=self.world, bodies=list(self.bodies), detector_types=[GraspDetector, SupportDetector]
        )

    def look(self, at: float) -> list[Observation]:
        """What has changed since the last time.  The first look also finds what touched from the start."""
        self.segmind.tick()
        events = self.segmind.event_logger.get_events()
        new = [each for each in (self._observation(event, at) for event in events[self._read :]) if each is not None]
        self._read = len(events)
        self.seen.extend(new)
        return new

    def _observation(self, event: DetectionEvent, at: float) -> Observation | None:
        if not isinstance(event, MADE + BROKEN):
            return None
        pair, is_made = (event.tracked_object, event.with_object), isinstance(event, MADE)
        if is_made is (pair in self._touching):  # contact and support tell of the same
            return None
        (self._touching.add if is_made else self._touching.discard)(pair)
        return Observation(makes_contact=is_made, tracked_object=pair[0], with_object=pair[1], at=at)

    def touched_by(self, body: Body) -> list[Body]:
        """What a body touches now, hands included."""
        return [other for one, other in self._touching if one is body]

    def touch(self, one: Body, other: Body) -> bool | None:
        """Whether two bodies touch now, or None if neither is one that segmind looks at."""
        if one not in self.bodies and other not in self.bodies:
            return None
        return (one, other) in self._touching or (other, one) in self._touching
