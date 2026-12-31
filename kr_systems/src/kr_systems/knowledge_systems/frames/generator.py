"""
The frame generator as others use it.  An input and the believed world go in, and frames come out: what is typical of
the things, places, actions and events in question.  Whoever carries something out reads them, and does it in its own
way::

    generator = FrameGenerator(knowledge=KnowledgeBase(describer=Lookalike()))
    understanding = generator.understand(InstructionInput("bring the cup to the table"), beliefs)
    print(understanding.representation())
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.boundary.beliefs import Beliefs, BelievedWorld
from kr_systems.knowledge_systems.frames.boundary.inputs import Input, TextInput, WorldInput
from kr_systems.knowledge_systems.frames.boundary.representation import Representation
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import ContractError
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.completeness import Completeness, Filling
from kr_systems.knowledge_systems.frames.knowledge.conflicts import Conflict, Person
from kr_systems.knowledge_systems.frames.knowledge.queries import find
from kr_systems.knowledge_systems.frames.knowledge.recognition import Recogniser
from kr_systems.knowledge_systems.frames.knowledge.upkeep import Upkeep
from kr_systems.knowledge_systems.frames.mind.mind import Mind
from kr_systems.knowledge_systems.frames.mind.picture import represent
from kr_systems.knowledge_systems.frames.reading.readers import InputReader, PatternReader


class Understanding:
    """What an input was taken to mean."""

    def __init__(self, mind: Mind):
        self._mind = mind

    @property
    def problem(self) -> str | None:
        """Why it was not understood, if it was not.  For a world without an instruction, why nobody can tell what is going on."""
        return self._mind.report.reason or None

    def representation(self) -> Representation:
        """
        The frames for it, as they are believed to be now.  If nobody said what it is about, as in a world without an
        instruction, that is everything, as :meth:`network` has it.
        """
        return represent(self._mind)

    def network(self) -> Representation:
        """
        The same with everything else that is there: every thing and place with its parts, its properties, those that were
        seen and those that are usual, and what such things are used for.
        """
        return represent(self._mind, everything=True)

    def ground(self, thing: str, entity: str) -> None:
        """
        Say which entity of the believed world is meant by a thing, as the representation names it.

        :raises ContractError: if there is no such thing or entity.
        """
        self._mind.comprehension.pin(thing, entity)

    def is_situation(self, kind: str) -> None:
        """
        Say what is going on, if it was not recognised.  That is learned from.

        :raises UnknownSituationError: if there is no frame for it.
        """
        self._mind.onlooker.take_for(kind)
        if isinstance(self._mind.given, WorldInput):
            self._mind.report.reason = ""

    def fill(self, slot: str, value: Value) -> None:
        """
        Say what fills a slot of an end state among the goals, such as where used dishes go.  It is
        learned for this room.

        :param value: a number, or an entity of the believed world.
        :raises ContractError: if no goal has such a slot.
        """
        if not self._mind.goal_keeper.fill(slot, value):
            raise ContractError(f"No goal has a slot {slot}.")


@dataclass(kw_only=True)
class FrameGenerator:
    """
    Turns instructions, scenarios and events into frames, and keeps every kind, action and event it
    makes on the way in its knowledge base, to be used and corrected the next time.
    """

    knowledge: KnowledgeBase
    reader: InputReader = field(default_factory=PatternReader)
    recogniser: Recogniser | None = None
    """Works out what things are if nobody says."""
    person: Person | None = None
    """Is asked at once about conflicts.  Without anybody, they are kept in :attr:`questions`."""
    learning: bool = True
    _mind: Mind | None = field(default=None, init=False, repr=False)
    _going_on: dict[str, tuple[str, ...]] = field(default_factory=dict, init=False, repr=False)
    """For every room, what was going on when somebody last looked."""

    def understand(self, given: Input | str, beliefs: Beliefs | None = None) -> Understanding:
        """
        :param given: what it is about.  If it is a mere text, what sort of input it is is worked out too.
        :param beliefs: the whole world as it is believed to be now.  If left out, it is as the last
            input left it, and before the first one it is an ordinary kitchen.
        """
        if beliefs or self._mind is None:
            self.learn()
            if self._mind and (matches := self._mind.onlooker.matches):
                self._going_on[self._mind.world.context] = tuple(match.kind for match in matches)
            self._mind = self._new_mind(beliefs or self._ordinary_world())
        self._mind.understand(TextInput(given) if isinstance(given, str) else given)
        return Understanding(self._mind)

    def recognise(self, beliefs: Beliefs) -> Understanding:
        """Without an instruction: a frame for everything in the believed world, and what is going on there."""
        return self.understand(WorldInput(), beliefs)

    def learn(self) -> list[str]:
        """
        Take in what the last world showed.  The next world does that by itself, so this is for before the knowledge
        base is saved.  Returns what was learned from this world, in words.
        """
        if self._mind is None:
            return []
        self._mind.perception.look()
        self._mind.learn()
        return list(self._mind.report.learned)

    def look_after(self) -> list[str]:
        """
        Merge frames that say the same and split those that cover two cases.  What is unclear is added
        to the questions.  Returns what was done.
        """
        self.learn()
        done = Upkeep(knowledge=self.knowledge).look_after()
        if self._mind:
            self._mind.rename()
        return done

    def find(self, question: str) -> list[str]:
        """
        The frames that answer a question, such as ``Vessel where width < 80``.  See
        :mod:`~kr_systems.knowledge_systems.frames.knowledge.queries`.
        """
        return find(self.knowledge, question, self._mind.world.context if self._mind else "somewhere")

    def enrich(self, frame: str) -> list[str]:
        """
        Have it said what else people know about something that there is a frame for, whoever wrote that.  It is
        kept as background.  Returns the names of the new slots.

        :raises UnknownFrameError: if there is no such frame.
        """
        return self.knowledge.enrich(frame)

    def fill(self, kind: str | None = None, most: int | None = None) -> list[str]:
        """
        Ask for what is not known yet of a kind of thing, or of whatever is met most, while nobody waits.

        :param most: how many questions there is time for.
        :return: what was answered.
        :raises UnknownFrameError: if there is no such kind of thing.
        """
        return Filling(knowledge=self.knowledge).fill(kind, most)

    def missing(self, frame: str | None = None) -> str:
        """What a frame still lacks, or in a line each what all things lack."""
        return Completeness(knowledge=self.knowledge).report(frame)

    @property
    def questions(self) -> tuple[Conflict, ...]:
        """What only a person can settle."""
        return tuple(self.knowledge.conflicts)

    def answer(self, question: Conflict, value: Value, everywhere: bool = False) -> None:
        """
        :param everywhere: whether it holds in every room, and not just in the one it came up in.
        """
        self.knowledge.settle(question, value, everywhere)
        if self._mind:
            self._mind.rename()

    def _new_mind(self, beliefs: Beliefs) -> Mind:
        return Mind(
            knowledge=self.knowledge,
            world=BelievedWorld.of(beliefs),
            person=self.person,
            learning=self.learning,
            recogniser=self.recogniser,
            reader=self.reader,
            before=self._going_on.get(beliefs.context, ()),
        )

    def _ordinary_world(self) -> Beliefs:
        """Nothing is known about the world, so it has what such a room usually has."""
        room = next(iter(self.knowledge.scenes.values()))
        return Beliefs(
            context="somewhere",
            room=room.__name__,
            surfaces={name: name for name in room.usual_surfaces},
            is_assumed=True,
        )
