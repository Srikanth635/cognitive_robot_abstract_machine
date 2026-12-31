"""
One input, and all that is believed because of it.  The mind holds what its parts share, sets them to work and lets them
learn.  Each part has one job: the comprehension works out what an input means, the believer what is so, and the places
where things go.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.boundary.beliefs import BelievedWorld
from kr_systems.knowledge_systems.frames.boundary.inputs import Input
from kr_systems.knowledge_systems.frames.frame_classes.entities import Surface
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import Scenario
from kr_systems.knowledge_systems.frames.frame_classes.scenes import Scene
from kr_systems.knowledge_systems.frames.knowledge.base import Description, KnowledgeBase, Origin
from kr_systems.knowledge_systems.frames.knowledge.conflicts import Conflict, Person
from kr_systems.knowledge_systems.frames.knowledge.evidence import Source
from kr_systems.knowledge_systems.frames.knowledge.recognition import FrameMatcher, Recogniser
from kr_systems.knowledge_systems.frames.knowledge.rooming import RoomMatch, RoomMatcher
from kr_systems.knowledge_systems.frames.reading.instructions import frame_name
from kr_systems.knowledge_systems.frames.reading.interpreter import Interpreter
from kr_systems.knowledge_systems.frames.reading.readers import InputReader, PatternReader
from kr_systems.knowledge_systems.frames.reading.requests import Request
from kr_systems.knowledge_systems.frames.reading.resolving import Resolver
from kr_systems.knowledge_systems.frames.mind.aftermath import Aftermath
from kr_systems.knowledge_systems.frames.mind.believer import Believer
from kr_systems.knowledge_systems.frames.mind.casting_call import CastingCall
from kr_systems.knowledge_systems.frames.mind.comprehension import Comprehension
from kr_systems.knowledge_systems.frames.mind.goalkeeper import GoalKeeper
from kr_systems.knowledge_systems.frames.mind.grounding import Grounder
from kr_systems.knowledge_systems.frames.mind.learner import Learner
from kr_systems.knowledge_systems.frames.mind.memory import Memory
from kr_systems.knowledge_systems.frames.mind.news import NewsDesk
from kr_systems.knowledge_systems.frames.mind.novelties import Novelties
from kr_systems.knowledge_systems.frames.mind.onlooker import Onlooker
from kr_systems.knowledge_systems.frames.mind.perception import Perception
from kr_systems.knowledge_systems.frames.mind.places import Places
from kr_systems.knowledge_systems.frames.mind.report import Report
from kr_systems.knowledge_systems.frames.mind.storyteller import Storyteller


@dataclass(kw_only=True)
class Mind:
    knowledge: KnowledgeBase
    world: BelievedWorld
    person: Person | None = None
    learning: bool = True
    recogniser: Recogniser | None = None
    """Works out what things are if the camera cannot tell.  By default a :class:`FrameMatcher`."""
    reader: InputReader = field(default_factory=PatternReader)
    before: tuple[str, ...] = ()
    """What was going on in this room when somebody last looked."""
    memory: Memory = field(default_factory=Memory)
    scene: Scene = field(init=False)
    """The robot's picture of the room."""
    given: Input = field(init=False)
    """What this is all about."""
    report: Report = field(init=False)
    goals: list[Request | Scenario] = field(default_factory=list, init=False)
    """What is still to be done, in order."""

    def __post_init__(self) -> None:
        self._known_before = set(self.knowledge.learned_kinds)
        """So that it shows what a model described since."""
        self.get_to_know_surfaces()
        kinds = dict.fromkeys(self.world.kinds[surface] for surface in self.world.surfaces)
        self._rooms = RoomMatcher(knowledge=self.knowledge, context=self.world.context)
        self.room = self._recognise_room(tuple(kinds))
        """What the room was recognised as, unless somebody said it."""
        name = self._room_name or (self.room.kind if self.room else None)
        self.scene = self.knowledge.scene(name)(surfaces=tuple(kinds))
        self.grounder = Grounder(knowledge=self.knowledge, world=self.world, scene=self.scene, memory=self.memory)
        self.news_desk = NewsDesk(mind=self)
        self.aftermath = Aftermath(mind=self)
        self.goal_keeper = GoalKeeper(mind=self)
        self.storyteller = Storyteller(mind=self)
        self.onlooker = Onlooker(mind=self, before=self.before)
        self.interpreter = Interpreter(knowledge=self.knowledge, world=self.world)
        self.resolver = Resolver(knowledge=self.knowledge, world=self.world)
        self.perception = Perception(
            knowledge=self.knowledge,
            world=self.world,
            scene=self.scene,
            memory=self.memory,
            recogniser=self.recogniser or FrameMatcher(knowledge=self.knowledge),
            learning=self.learning,
        )
        self.learner = Learner(
            knowledge=self.knowledge,
            memory=self.memory,
            context=self.world.context,
            visit=self.world.visit,
            enabled=self.learning,
        )
        self.places = Places(
            knowledge=self.knowledge,
            world=self.world,
            scene=self.scene,
            memory=self.memory,
            grounder=self.grounder,
            interpreter=self.interpreter,
        )
        self.believer = Believer(
            knowledge=self.knowledge,
            world=self.world,
            scene=self.scene,
            memory=self.memory,
            grounder=self.grounder,
            news_desk=self.news_desk,
        )
        self.novelties = Novelties(knowledge=self.knowledge)
        self.casting_call = CastingCall(mind=self)
        self.comprehension = Comprehension(mind=self)

    @property
    def _room_name(self) -> str | None:
        """What somebody called the room, as frames are called: a living room is a LivingRoom."""
        name = self.world.room
        return frame_name(name) if name and " " in name else name

    def _recognise_room(self, surfaces: tuple[str, ...]) -> RoomMatch | None:
        """By its surfaces, unless somebody says what it is.  A sort of room that nobody knows is asked about."""
        name = self._room_name
        found = None if name else self._rooms.recognise(surfaces)
        is_known = name in self.knowledge.scenes if name else found is not None
        if is_known or not self.learning or not surfaces:
            return found
        self.knowledge.new_scene(name, surfaces)
        return None if name else self._rooms.recognise(surfaces)

    def get_to_know_surfaces(self) -> None:
        """The second shelf of a room is a kind of its own, so that what is learned about it stays with it."""
        for name in self.world.surfaces:
            kind = self.world.kinds[name]
            if name != kind and not self.knowledge.knows(name):
                parent = self.knowledge.kind_or_new(kind, Surface)
                summary = f"One more {kind}."
                self.knowledge.learn_kind(
                    Description(name=name, parent=parent.__name__, summary=summary, origin=Origin.BORROWED)
                )

    def understand(self, given: Input) -> None:
        """
        Work out what an input means: what is the case now, and what is to be done.  If that fails,
        the report says why, and there is nothing to do.
        """
        given, problem = self.comprehension.sort(given)
        self.given = given
        self.knowledge.because = given.text
        self.report = Report(instruction=given.text, surprises=self.scene.oddities())
        self.learner.lessons = self.perception.lessons = self.report.learned
        self.perception.remarks = self.report.excuses
        self.knowledge.adviser.start_over(self.report.excuses)
        self.perception.shortcuts = []
        self.novelties.start_over()
        self.grounder.start_over()
        self.resolver.wording.start_over()
        self.interpreter.remarks = self.report.excuses
        self.goals = []
        self.news_desk.start_over()
        self.aftermath.start_over()
        self.storyteller.start_over()
        if self.room:
            self.report.assumptions.append(str(self.room))
        elif not self.world.room:
            self.report.excuses.append("I do not recognise this sort of room.")
        if problem:
            self.report.reason = problem
        else:
            self.comprehension.take_in(given)
            self.link_what_is_new()

    def link_what_is_new(self) -> None:
        """
        A thing that a model has just described is only of use if actions know of it.  What was there before waits until there is time
        (``knowledge/completeness.py``).
        """
        new = [name for name in self.knowledge.learned_kinds if name not in self._known_before]
        self._known_before.update(new)
        if self.learning:
            self.report.learned += self.knowledge.procedures.link(new)

    def rename(self) -> None:
        """Frames were merged or split since, so call what is known here by their new names."""
        for name, kind in self.memory.kinds.items():
            now = self.knowledge.case_of(self.knowledge.canonical(kind), self.memory.latest(name))
            self.memory.kinds[name] = now
            if name in self.scene.things:
                self.scene.reconsider(name, now, self.scene.things[name].is_doubtful)

    def learn(self) -> None:
        """Take in what was observed since the last time."""
        for name in self.onlooker.in_passing():
            self.memory.first.pop((name, "location"), None)
        self.learner.learn_outlines(self.perception.new_outlines())
        for conflict in self.learner.absorb():
            self.ask(conflict)
        self.link_what_is_new()
        if self.learning:
            self.learner.reconsider_families()
            self.onlooker.learn()
            self.storyteller.learn()
            if type(self.scene) is not Scene and (self.room is None or self.room.is_clear):
                self._rooms.learn(self.scene.kind, self.scene.surfaces, self.source_of_evidence, self.world.visit)

    def ask(self, conflict: Conflict) -> bool:
        """Have a person settle something at once, if there is one.  Whether that worked."""
        if self.person is None:
            return False
        self.report.questions += 1
        value = self.person.answer(conflict)
        if value is None:
            return False
        self.knowledge.settle(conflict, value)
        return True

    @property
    def source_of_evidence(self) -> Source:
        return self.learner.source
