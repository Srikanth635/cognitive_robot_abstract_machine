"""
Asking for everything that the frames know, in KRROOD's entity query language (EQL) and like a world of CRAM.  :attr:`Frames.stored` holds
all frames, and variables stand for those of a class::

    frames = Frames()
    vessel, fridge = variable(Vessel, frames.stored), variable(frames.kind("Fridge"), frames.stored)
    action, other = variable(KnownAction, frames.stored), variable(KnownAction, frames.stored)

    entity(vessel).where(vessel.weight != None, vessel.weight < 0.1)        # light vessels
    entity(vessel).where(BelongsIn(thing=vessel, place=fridge))             # those that are kept in a fridge
    entity(action).where(action.after.robot.hand_empty == True)             # after which the hand is empty
    set_of(action, other).where(Enables(first=action, then=other))          # what makes what possible

There are short forms that find the same: ``thing = frames.things()``, ``thing.is_a("Vessel")`` and ``thing.belongs_in("Fridge")``.  The predicates
between two of them are in ``verbs.py``, those for the slots, such as ``LocationOf(thing=vessel) == "Shelf"``, in ``predicates.py``, and the short
forms in :class:`kr_systems.knowledge_systems.frames.asking.known.KnownFrame`.  All of this only reads.
"""

from __future__ import annotations

import contextlib
import enum
import typing
from collections.abc import Iterator
from dataclasses import dataclass

from kr_systems import Claim, KnowledgeSystem, Model, TellsBasicFacts
from krrood.entity_query_language.factories import variable
from krrood.entity_query_language.predicate import RenderedFields, SymbolicFunction
from krrood.entity_query_language.verbalization.fragments.base import VerbalizationFragment

from kr_systems.knowledge_systems.frames.boundary.representation import Representation
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.values import FrameWord, typed
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.defaults import OF_ITS_MATERIAL
from kr_systems.knowledge_systems.frames.knowledge.describer import Describer
from kr_systems.knowledge_systems.frames.knowledge.telling import claims_of
from kr_systems.knowledge_systems.frames.language.contracts import LanguageModel
from kr_systems.knowledge_systems.frames.language.models import steady
from kr_systems.knowledge_systems.frames.writing.describers import StepByStep
from kr_systems.knowledge_systems.frames.writing.library import household
from kr_systems.knowledge_systems.frames.asking.answers import AnswerFrames, World
from kr_systems.knowledge_systems.frames.asking.filling import Asking
from kr_systems.knowledge_systems.frames.asking.in_use import _in_use, use_otherwise
from kr_systems.knowledge_systems.frames.asking.known import (
    NOT_KNOWN,
    Catalogue,
    KnownAction,
    KnownEndState,
    KnownEvent,
    KnownFrame,
    KnownMovement,
    KnownRoom,
    KnownSituation,
    KnownSlot,
    KnownState,
    KnownStep,
    KnownStory,
    KnownThing,
    KnownWord,
)
from kr_systems.knowledge_systems.frames.asking.laying_out import Layout
from kr_systems.knowledge_systems.frames.asking.library import learn_library

Sort = typing.TypeVar("Sort", bound=KnownFrame)


class Frames(KnowledgeSystem, TellsBasicFacts):
    """
    Everything that is stored, as it is at this moment.  Whatever is learned afterwards is seen by the next one of these.
    """

    in_use = _in_use

    def __init__(self, knowledge: KnowledgeBase | None = None, context: str | None = None):
        """
        :param knowledge: what was learned so far, or None for the library of an ordinary household.
        :param context: the home whose own experience counts as well.
        """
        if knowledge is None:
            knowledge = self._household()
        self.knowledge = knowledge
        self._layout = Layout(knowledge, context, household())
        self.catalogue: Catalogue = self._layout.catalogue
        self.catalogue.recognise = self._recognise

    def basic_facts(self) -> list[Claim]:
        """Size, weight and material of every kind that was described."""
        told = self.knowledge.learned_kinds.values()
        return [claim for each in told for claim in claims_of(each, self.knowledge.authors.get(each.name))]

    def _household(self) -> KnowledgeBase:
        """What is known of an ordinary household, all of it taken in."""
        knowledge = KnowledgeBase(describer=household())
        learn_library(knowledge)
        return knowledge

    def _recognise(self, anything: typing.Any) -> str | None:
        """
        The name of the frame for something that is not of this system.  Whoever has a world of its own can say here what is in it.

        :raises TypeError: if it is nothing that a frame could be about.
        """
        raise TypeError(
            f"{anything!r} is no frame and no name of one. If it is a variable of a query, what comes before the dot has to be one "
            f'as well, as in thing.is_a("Plate"), thing.belongs_in(place). Or use a predicate: BelongsIn(thing=..., place=place).'
        )

    @contextlib.contextmanager
    def asking(self, whom: Describer | LanguageModel | Model | None = None, most: int = 10) -> Iterator[Asking]:
        """
        Queries that are evaluated inside of it look for what is missing, and nowhere else is anybody asked anything::

            with frames.asking(model) as asked:
                frames.frame("Samovar").weight      # a Mass with its usual range, for something that had no frame
            print(asked)                            # what was looked for, and who had the answer

        What is known already comes first, then the library, and the model last.  Its answers are checked, count as provisional, and are
        kept in the knowledge base of these frames.  The predicates, such as ``LocationOf(thing="Samovar")``, go by these frames meanwhile.

        :param whom: a language model, of these frames or of the core, or somebody else who can describe things, or None for the library alone.
        :param most: how many slots and names may be looked for, since a query about all things may need a value of each of them.
        """
        describer = StepByStep(model=steady(whom)) if isinstance(whom, LanguageModel | Model) else whom
        before, self.knowledge.describer = self.knowledge.describer, household(*[describer] if describer else [])
        self.catalogue.asking = Asking(self._layout, most)
        self.knowledge.adviser.start_over(self.catalogue.asking.problems)
        try:
            with _in_use.only(self):
                yield self.catalogue.asking
        finally:
            self.catalogue.asking, self.knowledge.describer = None, before

    # One frame ----------------------------------------------------------------------------------

    def frame(self, of: typing.Any) -> KnownFrame:
        """
        What is stored of something: by its name, which can also be written like "milk carton", or for whatever else is recognised, such
        as the annotations of the semantic digital twin in the folder ``digital_twin``.  With a variable it is a part of the query, like every
        symbolic function of EQL: ``frames.frame(mug).material == "ceramic"``.  Of something in a world, what that world says of a slot counts
        before what is usual.  Of something without a frame nothing is known.

        :raises NoSuchName: if there is no frame of that name.
        """
        frame = FrameOf(of=of, frames=self)
        return frame() if isinstance(frame, FrameOf) else frame

    def seen(self, thing: typing.Any, slot: str) -> typing.Any:
        """
        What the world that a thing is in says of one of its slots, or None if it says nothing.  The predicates, such as ``IsOpen(thing=mug)``, put
        that before what is usual.
        """
        value, kind = self._said_by_world(thing, slot), None
        if value is None and slot in OF_ITS_MATERIAL and (material := self._said_by_world(thing, "material")):
            if kind := self.catalogue.meant_by(thing):
                follows = self.knowledge.if_made_of(kind.frame_class, material).get(slot)
                value = follows.typical if follows else None
        if isinstance(value, float):
            kind = kind or self.catalogue.meant_by(thing)
            value = typed(slot, value, next((each.unit for each in kind.slots if each.name == slot), None) if kind else None)
        elif type(value) is str:
            value = typed(slot, value)
        if isinstance(value, FrameWord):
            return self.catalogue.find(value.frame_name) or value
        return KnownWord(value) if isinstance(value, enum.StrEnum) else value

    def _in_its_world(self, thing: typing.Any) -> KnownFrame | None:
        """The frame for something in a world, in which what is seen counts first.  None for whatever is in none."""
        return None

    def _said_by_world(self, thing: typing.Any, slot: str) -> typing.Any:
        """The same as a plain number or word, or as an object for a place.  Whoever has a world of its own can say here what is in it."""
        return None

    def kind(self, name: str) -> type[Frame]:
        """
        The class for things or actions that are only described in a file, to be used like those that can be imported:
        ``variable(frames.kind("Fridge"), frames.stored)``.

        :raises NoSuchName: if there is no frame of that name.
        """
        return self.catalogue.frame(name).frame_class

    # All of a sort, as variables of EQL -------------------------------------------------------------

    @property
    def stored(self) -> list[KnownFrame]:
        """Every frame, as the domain of a variable: ``frames.actions()`` is ``variable(KnownAction, frames.stored)``, and
        ``variable(Vessel, frames.stored)`` stands for the vessels alone."""
        return list(self.catalogue.frames.values())

    @property
    def statements(self) -> list[KnownSlot]:
        """What is usual of every slot of every frame.  Those that rest on the word of a model are among the ``hypotheses``."""
        return [slot for frame in self.stored for slot in frame.slots if slot.typical is not None]

    def all(self) -> KnownFrame:
        """Every frame, of whatever sort."""
        return self._any(KnownFrame)

    def things(self) -> KnownThing:
        """Things, places, substances, parts and materials."""
        return self._any(KnownThing)

    def actions(self) -> KnownAction:
        return self._any(KnownAction)

    def events(self) -> KnownEvent:
        return self._any(KnownEvent)

    def movements(self) -> KnownMovement:
        return self._any(KnownMovement)

    def rooms(self) -> KnownRoom:
        return self._any(KnownRoom)

    def situations(self) -> KnownSituation:
        return self._any(KnownSituation)

    def stories(self) -> KnownStory:
        return self._any(KnownStory)

    def end_states(self) -> KnownEndState:
        return self._any(KnownEndState)

    def states(self) -> KnownState:
        """How something can be, such as ``clean == True``: everything that some frame requires or causes."""
        return variable(KnownState, self.catalogue.states)

    def steps(self) -> KnownStep:
        """The steps of all actions."""
        actions = (frame for frame in self.catalogue.frames.values() if isinstance(frame, KnownAction))
        return variable(KnownStep, [step for action in actions for step in action.steps])

    def _any(self, sort: type[Sort]) -> Sort:
        """Each call gives a variable of its own, so that two things can be compared in one query."""
        return variable(sort, [frame for frame in self.stored if isinstance(frame, sort)])

    # One answer ------------------------------------------------------------------------------------

    def in_answer(self, answer: Representation, reader: World | None = None) -> AnswerFrames:
        """
        What was said about one instruction, event or room.

        :param reader: the world that the answer is about, to get from its frames to what is there.
        """
        return AnswerFrames(answer=answer, catalogue=self.catalogue, reader=reader)


@dataclass(kw_only=True, eq=False)
class FrameOf(SymbolicFunction):
    """The frame that is meant by something.  In words it is that thing, so that ``frames.frame(mug).material`` is the material of the mug."""

    of: typing.Any
    frames: Frames

    def __call__(self) -> KnownFrame:
        return self.frames._in_its_world(self.of) or self.frames.catalogue.meant_by(self.of) or NOT_KNOWN

    @classmethod
    def _verbalization_fragment_(cls, *, fields: RenderedFields) -> VerbalizationFragment:
        return fields.fragments["of"]


use_otherwise(Frames)
