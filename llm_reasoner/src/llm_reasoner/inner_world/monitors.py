"""
Monitors of a world: what segmind's detectors find of it while it changes, as situations
in the ontology's terms with the time they held and events with the second they were
detected at.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from segmind.datastructures.events import (
    EventWithTrackedObjects,
    InsertionEvent,
    PickUpEvent,
    PlacingEvent,
    RotationEvent,
    StopRotationEvent,
    StopTranslationEvent,
    TranslationEvent,
)
from segmind.detectors.agent_event_detector_nodes import GraspDetector
from segmind.detectors.atomic_event_detectors_nodes import (
    ContactDetector,
    MotionDetector,
    RotationDetector,
)
from segmind.detectors.base import SegmindContext
from segmind.detectors.coarse_event_detector_nodes import (
    PickUpDetector,
    PlacingDetector,
)
from segmind.detectors.spatial_relation_detector_nodes import (
    ContainmentDetector,
    InsertionDetector,
    SupportDetector,
)
from segmind.event_segmentation import Segmind
from semantic_digital_twin.robots.robot_parts import EndEffector
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import (
    Body,
    WorldEntityWithID,
)

from llm_reasoner.belief_state.facts import BodyFacts
from llm_reasoner.inner_world.contact_policy import ContactPolicy
from llm_reasoner.inner_world.situations import (
    DetectedEvent,
    HeldSituation,
    SimulatedRun,
    Situation,
    TimeSpan,
)
from llm_reasoner.inner_world.tilt_watches import TiltWatch
from llm_reasoner.ontology.vocabulary.generated.core.action_execution import (
    DetectedEventKind,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    RelationDefinition,
)


# %% the monitor
@dataclass(kw_only=True)
class SituationMonitor:
    """
    Watches bodies of a world whenever it is told to observe, and keeps when each
    situation they were in held and what happened to them.

    .. note:: A pick-up, a placing and an insertion are told of things found to happen
        within 15 seconds of the clock of each other, however much time of the run passed.
    """

    world: World
    """
    The world watched.
    """

    bodies: list[Body]
    """
    The bodies of :attr:`world` watched.
    """

    contact_policy: ContactPolicy | None = None
    """
    Says what is expected, ``None`` when nothing the bodies do is unexpected.
    """

    tilt_watches: list[TiltWatch] = field(default_factory=list)
    """
    The bodies of :attr:`world` watched for how far they lean from upright.
    """

    event_kinds: dict[type[EventWithTrackedObjects], DetectedEventKind] = field(
        default_factory=lambda: {
            TranslationEvent: DetectedEventKind.TRANSLATION_STARTED,
            StopTranslationEvent: DetectedEventKind.TRANSLATION_ENDED,
            RotationEvent: DetectedEventKind.ROTATION_STARTED,
            StopRotationEvent: DetectedEventKind.ROTATION_ENDED,
            PickUpEvent: DetectedEventKind.PICKED_UP,
            PlacingEvent: DetectedEventKind.PLACED,
            InsertionEvent: DetectedEventKind.INSERTED,
        }
    )
    """
    The kinds of event told, by the class the detectors state each with.
    """

    _detected_events: list[DetectedEvent] = field(default_factory=list, init=False)
    """
    What happened to the bodies, in the order it was detected.
    """

    _segmentation: Segmind = field(init=False)
    """
    The detectors.
    """

    _body_facts: BodyFacts = field(init=False)
    """
    The poses of the bodies of :attr:`world`.
    """

    _open_situations: dict[Situation, TimeSpan] = field(
        default_factory=dict, init=False
    )
    """
    The situations that held when last observed, each with the first and the last second
    it was observed at.
    """

    _ended_situations: list[HeldSituation] = field(default_factory=list, init=False)
    """
    The situations that ended.
    """

    _expected_holds: set[Situation] = field(default_factory=set, init=False)
    """
    The holds observed so far that are expected to go on.
    """

    _events_before: int = field(init=False)
    """
    How many events the detectors had stated when last observed.
    """

    def __post_init__(self) -> None:
        """
        Set up the detectors to see what the bodies touch of the robot as well.
        """
        self._segmentation = Segmind.create_for_bodies(
            self.world,
            self.bodies,
            (
                ContactDetector,
                GraspDetector,
                SupportDetector,
                ContainmentDetector,
                RotationDetector,
                PickUpDetector,
                PlacingDetector,
                InsertionDetector,
            ),
        )
        self._events_before = len(self._segmentation.event_logger.get_events())
        self._body_facts = BodyFacts(world=self.world)
        for detector in self._segmentation.detectors:
            if isinstance(detector, ContactDetector):
                detector.exclude_robot = False

    # %% observing
    def set_observation_period(self, *, period: float) -> None:
        """
        Have motion told over as long a time as the detectors tell it over when they are
        run at their own rate, instead of over as many observations.

        :param period: The seconds of the run from one observation to the next.
        """
        observed_time = (MotionDetector.window_size - 1) * (
            self._segmentation.tick_period
        )
        for detector in self._segmentation.detectors:
            if isinstance(detector, MotionDetector):
                detector.window_size = round(observed_time / period) + 1

    def observe_start_at_rest(self, *, time: float) -> None:
        """
        Observe the world at the start of a run, as having rested where it is for as
        long as motion is told over, so that a motion from the start on is told.

        :param time: The second of the run it is, before any other observed.
        """
        longest_window = max(
            (
                detector.window_size
                for detector in self._segmentation.detectors
                if isinstance(detector, MotionDetector)
            ),
            default=1,
        )
        for _ in range(longest_window - 1):
            self._segmentation.tick()
        self.observe(time=time)

    def observe(self, *, time: float) -> None:
        """
        Observe the world as it is.

        :param time: The second of the run it is, later than the last one observed.
        """
        self._segmentation.tick()
        holding = self._situations_now()
        self._keep_new_events(time=time)
        self._keep_tilt_events(time=time)
        for situation in self._open_situations.keys() - holding:
            span = self._open_situations.pop(situation)
            self._ended_situations.append(HeldSituation(situation=situation, span=span))
        for situation in holding:
            began = self._open_situations.get(situation)
            self._open_situations[situation] = TimeSpan(
                start=time if began is None else began.start, end=time
            )

    def observed_run(self, *, until: float) -> SimulatedRun:
        """
        :param until: The second the run ends at, which the situations that did not end
            are said to hold until.
        :return: The run as it was observed so far.
        """
        lasting = [
            HeldSituation(
                situation=situation, span=TimeSpan(start=span.start, end=until)
            )
            for situation, span in self._open_situations.items()
        ]
        return SimulatedRun(
            held_situations=sorted(
                [*self._ended_situations, *lasting],
                key=lambda held: (
                    held.span.start,
                    held.situation.relation,
                    tuple(str(individual) for individual in held.situation.individuals),
                ),
            ),
            detected_events=list(self._detected_events),
            duration=until,
        )

    # %% what happened
    def _keep_new_events(self, *, time: float) -> None:
        """
        Keep the events the detectors stated since the world was last observed.

        :param time: The second of the run it is.
        """
        events = self._segmentation.event_logger.get_events()
        self._detected_events.extend(
            DetectedEvent(
                kind=self.event_kinds[type(event)],
                individuals=tuple(body.id for body in self._bodies(event=event)),
                second=time,
            )
            for event in events[self._events_before :]
            if type(event) in self.event_kinds
        )
        self._events_before = len(events)

    def _keep_tilt_events(self, *, time: float) -> None:
        """
        Keep what the tilt watches tell of their bodies since the world was last
        observed.

        :param time: The second of the run it is.
        """
        for watch in self.tilt_watches:
            pose = self._body_facts.pose(individual=watch.body)
            event = watch.detect_event(tilt=pose.rotation.measure_tilt(), time=time)
            if event is not None:
                self._detected_events.append(event)

    @staticmethod
    def _bodies(*, event: EventWithTrackedObjects) -> list[Body]:
        """
        :return: What the event happened to, followed by what that was placed on or
            inserted into.
        """
        if isinstance(event, InsertionEvent):
            return [event.tracked_object, *event.inserted_into_objects]
        return event.tracked_objects

    # %% what holds now
    def _situations_now(self) -> set[Situation]:
        """
        :return: The situations the detectors found the bodies in when last observed.
        """
        found = self._segmentation.executor.context.require_extension(
            extension_type=SegmindContext
        )
        return {
            *self._contacts(found=found),
            *self._supports(found=found),
            *self._containments(found=found),
            *self._holds(found=found),
        }

    def _contacts(self, *, found: SegmindContext) -> set[Situation]:
        """
        :return: What the bodies touch, and what they touch unexpectedly. The two
            things that touch are named in the order of their ids.
        """
        situations = set()
        for body, others in found.latest_contact_bodies.items():
            for other in others:
                first, second = sorted((body, other), key=lambda thing: str(thing.id))
                situations.add(
                    self._situation(
                        relation=RelationDefinition.IN_CONTACT_WITH,
                        individuals=(first, second),
                    )
                )
                situations.update(
                    self._unexpected_contacts(touching=frozenset({body, other}))
                )
        return situations

    def _unexpected_contacts(self, *, touching: frozenset[Body]) -> set[Situation]:
        """
        :param touching: Two bodies that touch.
        :return: The unexpected contact they make, none where it is expected.
        """
        if self.contact_policy is None:
            return set()
        touched = self.contact_policy.find_unexpected_body(touching=touching)
        if touched is None:
            return set()
        return {
            self._situation(
                relation=RelationDefinition.UNEXPECTED_CONTACT,
                individuals=(self.contact_policy.manipulator, touched),
            )
        }

    def _supports(self, *, found: SegmindContext) -> set[Situation]:
        """
        :return: What the bodies rest on.
        """
        return {
            self._situation(
                relation=RelationDefinition.SUPPORTS, individuals=(support, body)
            )
            for body, supports in found.latest_support.items()
            for support in supports
        }

    def _containments(self, *, found: SegmindContext) -> set[Situation]:
        """
        :return: What the bodies are in.
        """
        return {
            self._situation(
                relation=RelationDefinition.CONTAINED_IN, individuals=(body, container)
            )
            for body, containers in found.latest_containments.items()
            for container in containers
        }

    def _holds(self, *, found: SegmindContext) -> set[Situation]:
        """
        :return: What holds the bodies, and the expected holds there were and are no
            longer.
        """
        holds = {
            (end_effector, body): self._situation(
                relation=RelationDefinition.HOLDS, individuals=(end_effector, body)
            )
            for end_effector in self.world.get_semantic_annotations_by_type(EndEffector)
            for body, tool_frames in found.latest_grasps.items()
            if end_effector.tool_frame in tool_frames
        }
        if self.contact_policy is not None:
            self._expected_holds.update(
                hold
                for (end_effector, body), hold in holds.items()
                if self.contact_policy.is_hold_expected(
                    manipulator=end_effector, body=body
                )
            )
        lost = {
            Situation(
                relation=RelationDefinition.HOLD_LOST, individuals=hold.individuals
            )
            for hold in self._expected_holds.difference(holds.values())
        }
        return lost.union(holds.values())

    # %% naming
    @staticmethod
    def _situation(
        *, relation: RelationDefinition, individuals: tuple[WorldEntityWithID, ...]
    ) -> Situation:
        """
        :param individuals: What fills the arguments of the relation, in their order.
        :return: The relation between the individuals, named by their ids.
        """
        return Situation(
            relation=relation,
            individuals=tuple(individual.id for individual in individuals),
        )


# %% what is watched
@dataclass(kw_only=True)
class WatchedBodies:
    """
    Bodies to watch and what is expected of them, in one world, to be watched in it or
    in a copy of it.
    """

    bodies: list[Body]
    """
    The bodies watched.
    """

    contact_policy: ContactPolicy | None = None
    """
    Says what is expected, ``None`` when nothing the bodies do is unexpected.
    """

    tilt_watches: list[TiltWatch] = field(default_factory=list)
    """
    The bodies watched for how far they lean from upright.
    """

    def create_monitor(self, *, world: World) -> SituationMonitor:
        """
        :param world: The world watched, this one or a copy of it.
        :return: A monitor of the bodies of the world with the ids of :attr:`bodies`,
            expecting of them what :attr:`contact_policy` expects of those and watching
            them as :attr:`tilt_watches` watch those.
        """
        return SituationMonitor(
            world=world,
            bodies=world.rebind_world_entities(self.bodies),
            contact_policy=world.rebind_world_entities(self.contact_policy),
            tilt_watches=world.rebind_world_entities(self.tilt_watches),
        )
