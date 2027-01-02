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
import dataclasses
import enum
import typing
from collections.abc import Iterator
from dataclasses import dataclass

from kr_systems import Claim, Finding, FindsOut, KnowledgeSystem, Model, Step, TellsActions, TellsBasicFacts, TellsFamilies
from kr_systems.finding_out import describing_words, more_general_names, spelled_as_class, words_in
from krrood.entity_query_language.factories import variable
from krrood.entity_query_language.predicate import RenderedFields, SymbolicFunction
from krrood.entity_query_language.verbalization.fragments.base import VerbalizationFragment

from kr_systems.knowledge_systems.frames.boundary.representation import Representation
from kr_systems.knowledge_systems.frames.frame_classes.actions import Placing
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.naming import class_name
from kr_systems.knowledge_systems.frames.frame_classes.values import DOES_NOT_APPLY, FrameWord, NotKnown, typed
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.defaults import OF_ITS_MATERIAL
from kr_systems.knowledge_systems.frames.knowledge.describer import Describer
from kr_systems.knowledge_systems.frames.frame_classes.entities import ENTITIES
from kr_systems.knowledge_systems.frames.knowledge.telling import claims_of, description_of
from kr_systems.knowledge_systems.frames.language.contracts import LanguageModel
from kr_systems.knowledge_systems.frames.language.models import steady
from kr_systems.knowledge_systems.frames.reading.instructions import read_instruction
from kr_systems.knowledge_systems.frames.reading.requests import Request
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
    KnownMaterial,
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


class JoinedAction(enum.StrEnum):
    """What the other systems call an action that the frames plan as several."""

    TRANSPORTING = "Transporting"
    """Something is taken from one place and put on another."""


class Frames(KnowledgeSystem, TellsBasicFacts, TellsFamilies, TellsActions, FindsOut):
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
        """Size, weight, material and handle of every kind, whether a class was written for it or it is described in a file."""
        learned = self.knowledge.learned_kinds
        written = [description_of(kind=each) for each in ENTITIES if each.__name__ not in learned]
        return [
            claim for each in (*written, *learned.values()) for claim in claims_of(each, self.knowledge.authors.get(each.name))
        ]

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

    # %% Finding out, step by step

    def families_of(self, *, kind: str) -> tuple[str, ...]:
        known = self._exactly_named(name=kind)
        if known is not None:
            return known.lineage if known.name != kind else known.lineage[1:]
        found = filter(None, map(self.catalogue.find, more_general_names(kind)))
        return tuple(dict.fromkeys(name for each in found for name in each.lineage))

    def action_meant_by(self, *, words: str) -> str | None:
        match read_instruction(words):
            case [Request(action=meant, origin=None)]:
                return meant.__name__
            case [Request(action=meant)] if meant is Placing:
                return JoinedAction.TRANSPORTING
        return None

    @property
    def _may_ask(self) -> bool:
        return self.catalogue.asking is not None

    @contextlib.contextmanager
    def _without_asking(self) -> Iterator[None]:
        before, self.catalogue.asking = self.catalogue.asking, None
        try:
            yield
        finally:
            self.catalogue.asking = before

    def _name_of(self, *, thing: typing.Any) -> str:
        name = self._kind_name_of(thing=thing)
        if name is None:
            return str(thing)
        known = self._exactly_named(name=name)
        return spelled_as_class(words_in(name)) if known is None else known.name

    def _kind_name_of(self, *, thing: typing.Any) -> str | None:
        """
        :return: What the kind of a thing is called, whether there is a frame for it or not.  None if nothing says what it is.
        """
        return thing.name if isinstance(thing, KnownFrame) else str(thing)

    def _exactly_named(self, *, name: str) -> KnownFrame | None:
        """
        :return: The frame of that name, however it is written, or None.  Nobody is asked.
        """
        return self.catalogue.find(name) or self.catalogue.find(class_name(name))

    def _typed(self, *, property_name: str, value: typing.Any) -> typing.Any:
        self.catalogue.check_slot(property_name)
        units = (each.unit for frame in self.stored for each in frame.slots if each.name == property_name and each.unit)
        return typed(property_name, value, next(units, None))

    def _look(self, *, thing: typing.Any, property_name: str) -> Finding | None:
        seen = self.seen(thing, property_name)
        if seen is None or isinstance(seen, NotKnown):
            return None
        return Finding(
            thing_name=self._name_of(thing=thing), property_name=property_name, value=seen, step=Step.LOOKED,
            because="the world says so",
        )  # fmt: skip

    def _recall(self, *, thing: typing.Any, property_name: str) -> Finding | None:
        name = self._kind_name_of(thing=thing)
        if name is None:
            return None
        known = self._exactly_named(name=name)
        if known is None and self._may_ask:
            known = self.catalogue.asking.if_unknown(class_name(name))
        if known is None:
            return None
        found = self._finding(thing=thing, known=known, property_name=property_name)
        if found is None or found.source is None or not self.catalogue.is_borrowed(found.source):
            return found
        because = f"it is put with {known.lineage[1]}, which is a guess"
        return dataclasses.replace(found, step=Step.WORKED_OUT, is_carried_over=True, because=because)

    def _work_out(self, *, thing: typing.Any, property_name: str) -> Finding | None:
        name = self._kind_name_of(thing=thing)
        for known in self._more_general(thing=thing):
            made_of = self._material_in(name=name or "")
            found = self._finding(thing=thing, known=known, property_name=property_name)
            if made_of is not None:
                found = self._adapt_to_material(found=found, known=known, material=made_of, property_name=property_name)
            if found is not None:
                because = f"it is taken for {known.name}"
                return dataclasses.replace(found, step=Step.WORKED_OUT, because=because, is_carried_over=True)
        return None

    def _more_general(self, *, thing: typing.Any) -> Iterator[KnownFrame]:
        """
        :return: The frames that something without one of its own can be taken for, the closest first.
        """
        name = self._kind_name_of(thing=thing)
        if name is not None and self._exactly_named(name=name) is None:
            yield from filter(None, map(self.catalogue.find, more_general_names(name)))

    def _material_in(self, *, name: str) -> KnownMaterial | None:
        """
        :return: What something is made of by its name, such as ceramic for a ceramic mug.
        """
        words = describing_words(name)
        return next((each for each in self.catalogue.frames.values() if type(each) is KnownMaterial and each.word in words), None)

    def _adapt_to_material(
        self, *, found: Finding | None, known: KnownFrame, material: KnownMaterial, property_name: str
    ) -> Finding | None:
        """
        :return: What is different for a thing of this material.  Nothing is said of its weight if most such things are made of another.
        """
        if property_name == "material":
            value = typed(property_name, material.word)
            value = self.catalogue.find(value.frame_name) if isinstance(value, FrameWord) else value
            return Finding(thing_name=known.name, property_name=property_name, value=value)
        follows = self.knowledge.if_made_of(known.frame_class, material.word).get(property_name)
        if follows is not None and found is not None:
            return dataclasses.replace(found, value=follows.typical, source=None)
        is_usual = known.usual("material").value == material.word
        return found if is_usual or property_name != "weight" else None

    def _finding(self, *, thing: typing.Any, known: KnownFrame, property_name: str) -> Finding | None:
        """
        :return: What a frame has in a slot as an answer, or None if that is nothing.
        """
        slot = known.usual(property_name)
        is_slot = isinstance(slot, KnownSlot)
        if slot is not DOES_NOT_APPLY and not (is_slot and slot.typical is not None):
            return None
        return Finding(
            thing_name=self._name_of(thing=thing), property_name=property_name, value=slot.value if is_slot else slot,
            step=Step.RECALLED, because=f"usual for {known.name}" if is_slot else f"it makes no sense for {known.name}",
            source=slot if is_slot else None, evidence=slot.evidence if is_slot else (),
        )  # fmt: skip

    def _actions_affected_by(self, *, property_name: str) -> tuple[str, ...]:
        actions = (each for each in self.catalogue.frames.values() if isinstance(each, KnownAction))
        return tuple(each.name for each in actions if any(condition.mentions(property_name) for condition in each.conditions()))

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
