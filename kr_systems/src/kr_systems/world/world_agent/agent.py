"""
The agent that answers questions about CRAM's digital twin.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from weakref import ReferenceType, ref

import numpy as np
from kr_systems import (
    CanChangeUnnoticed,
    ChangesWith,
    StaysWhileThingsMove,
    FactSource,
    Moment,
    TellsItsSource,
    WorldFacts,
    YesOrNo,
)
from krrood.entity_query_language.core.base_expressions import SymbolicExpression
from krrood.entity_query_language.core.mapped_variable import MappedVariable
from krrood.entity_query_language.core.variable import InstantiatedVariable, Variable
from krrood.entity_query_language.predicate import SymbolicCallable
from kr_systems.cram_interface.robots import HasTwoFingers
from kr_systems.cram_interface.things import HasRootBody, HasSupportingSurface
from kr_systems.cram_interface.world import Body, World, WorldEntity
from typing_extensions import Any, ClassVar

from kr_systems.world.world_agent.earlier_steps import KeptStep
from kr_systems.world.world_agent.exceptions import (
    AskedAboutAnotherWorld,
    AskingChangedTheWorld,
    SurfaceNotPrepared,
)
from kr_systems.world.world_agent.grasps import open_hand_of
from kr_systems.world.world_agent.predicates import AsksForRoom
from kr_systems.world.world_agent.recognition import (
    NamesTheUnnamed,
    WhenToRecognise,
    is_furniture_named,
)
from kr_systems.world.world_agent.snapshot import Snapshot


@dataclass(eq=False, kw_only=True)
class WorldAgent(WorldFacts):
    """
    Answers questions about one world as it is now.

    It says what is so, never what should be done, and asks no other system. A copy of
    the world, such as one in which Coraplex tries something, needs an agent of its own,
    so nothing that is only so in a copy is kept here.
    """

    world: World
    """
    The world that is asked about.
    """

    seed: int = 0
    """
    What CRAM's sampling begins with at each question, so that the same question has the
    same answer.
    """

    recognises: WhenToRecognise = WhenToRecognise.IF_NOBODY_HAS_SAID
    """
    In which worlds CRAM is asked what the furniture is.
    """

    most_steps: int = 100
    """
    How many steps are kept at most, the latest ones.
    """

    steps: list[KeptStep] = field(default_factory=list, init=False)
    """
    The steps that were taken so far, the first one first, which can be the domain of a
    variable.
    """

    _living: ClassVar[list[ReferenceType[WorldAgent]]] = []
    """
    All agents that somebody still has, the newest last.
    """

    _surfaces_without_place: set[Body] = field(
        default_factory=set, init=False, repr=False
    )
    """
    The surfaces of which CRAM found no part that something could stand on.
    """

    def __post_init__(self) -> None:
        """
        Lets others find it with :func:`agent_for`.
        """
        type(self)._living = [each for each in self._living if each() is not None]
        self._living.append(ref(self))

    @classmethod
    def newest_for(cls, *, world: World) -> WorldAgent | None:
        """
        :return: The newest agent for a world that somebody still has, if there is one.
        """
        for each in reversed(cls._living):
            agent = each()
            if agent is not None and agent.world is world:
                return agent
        return None

    @property
    def moment(self) -> Moment:
        return Snapshot.moment_of(world=self.world)

    # %% when a step begins

    def prepare(self) -> Snapshot:
        """
        Has CRAM work out what it adds to the world: what the furniture is, where things
        can stand on it, and what the hands are like.

        It is called when a step begins and while nothing moves, since any of it changes
        the version of the world.

        :return: What the world is like now, to tell later what has changed.
        """
        self._recognise_furniture()
        if missing := self._unprepared():
            with self.world.modify_world():
                for each in missing:
                    each.calculate_supporting_surface()
            self._surfaces_without_place |= {
                each.root for each in missing if each.supporting_surface is None
            }
        self._measure_hands()
        return Snapshot.from_world(world=self.world)

    def begin_step(self, *, step: Any) -> KeptStep:
        """
        Keeps what is so now, before the robot moves for a step.

        If it is begun once more, such as with another try, the first beginning counts.

        :param step: The step, as whoever takes it has it.
        :return: What is kept of it.
        """
        now = Snapshot.from_world(world=self.world)
        if self.steps:
            latest = self.steps[-1]
            if latest.belongs_to is step:
                return latest
            latest.after = now
        begun = KeptStep.from_world(belongs_to=step, world=self.world, before=now)
        self.steps = [*self.steps, begun][-self.most_steps :]
        return begun

    def _recognise_furniture(self) -> None:
        """
        Has CRAM say what the furniture is, once for all bodies that are there.
        """
        if self.recognises is WhenToRecognise.NEVER:
            return
        if self.recognises is WhenToRecognise.ALWAYS or not is_furniture_named(
            world=self.world
        ):
            NamesTheUnnamed(world=self.world).name_furniture()

    def _measure_hands(self) -> None:
        """
        Has CRAM read what it keeps of each hand: how far it opens, and where its
        fingers meet.
        """
        for each in self.world.semantic_annotations:
            if isinstance(each, HasTwoFingers):
                open_hand_of(each)

    def _unprepared(self) -> list[HasSupportingSurface]:
        """
        :return: The surfaces of which nobody has worked out yet where things stand.
        """
        return [
            each
            for each in self.world.semantic_annotations
            if isinstance(each, HasSupportingSurface)
            and each.supporting_surface is None
            and each.root not in self._surfaces_without_place
        ]

    def carries_nothing(self, *, thing: HasRootBody) -> None:
        """
        Leaves out the top of something that is carried itself, for good: it is no place
        for anything, and the collision checks of CRAM only expect bodies below a hand,
        and not the region that it has worked out there.

        It is called while nothing moves, since it can change the world.
        """
        self._surfaces_without_place.add(thing.root)
        if not isinstance(thing, HasSupportingSurface) or not thing.supporting_surface:
            return
        with self.world.modify_world():
            self.world.remove_kinematic_structure_entity(
                kinematic_structure_entity=thing.supporting_surface
            )
        thing.supporting_surface = None

    # %% looking

    def _look(self, *, question: Any) -> tuple[Any, FactSource]:
        self._refuse_strangers(question=question)
        if self._uses(question=question, kind=AsksForRoom):
            for each in self._unprepared():
                raise SurfaceNotPrepared(surface_name=each.root.name.name)
        before = self.moment
        with self._sampling_from_seed():
            holds, source = self._answer(question=question)
        if self.moment != before:
            raise AskingChangedTheWorld(question=question)
        return holds, source

    def _answer(self, *, question: Any) -> tuple[Any, FactSource]:
        """
        :return: What the answer is now, and where it comes from.
        """
        if isinstance(question, SymbolicExpression):
            is_mixed = self._uses(question=question, kind=TellsItsSource)
            source = FactSource.SEVERAL if is_mixed else FactSource.MEASURED
            return question.tolist(), source
        holds = question.said if isinstance(question, YesOrNo) else question()
        tells = isinstance(question, TellsItsSource)
        return holds, question.source if tells else FactSource.MEASURED

    @contextmanager
    def _sampling_from_seed(self) -> Iterator[None]:
        """
        Everybody else goes on drawing their random numbers as if nothing had been
        asked.
        """
        numpy_state, python_state = np.random.get_state(), random.getstate()
        np.random.seed(self.seed)
        random.seed(self.seed)
        try:
            yield
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)

    # %% what a question depends on

    def what_changes(self, *, question: Any) -> ChangesWith:
        """
        A query depends on everything that one of its predicates depends on.

        The path to an attribute, such as where a body is, can lead to anything that the
        world keeps.
        """
        if not isinstance(question, SymbolicExpression):
            return super().what_changes(question=question)
        if self._uses(question=question, kind=CanChangeUnnoticed):
            return ChangesWith.ANYTHING
        reads_attributes = any(
            isinstance(each, MappedVariable) for each in question._all_expressions_
        )
        if reads_attributes or not all(
            self._is_of_kind(asked=each, kind=StaysWhileThingsMove)
            for each in self._asked_in(question=question)
        ):
            return ChangesWith.WHERE_THINGS_ARE
        return ChangesWith.WHAT_THERE_IS

    # %% what a question is about

    @classmethod
    def _uses(cls, *, question: Any, kind: type) -> bool:
        """
        :return: Whether a question is of some kind, or has such a predicate in it.
        """
        if not isinstance(question, SymbolicExpression):
            return isinstance(question, kind)
        return any(
            cls._is_of_kind(asked=each, kind=kind)
            for each in cls._asked_in(question=question)
        )

    @staticmethod
    def _is_of_kind(*, asked: Any, kind: type) -> bool:
        """
        :param asked: A predicate, or what makes one.
        :param kind: The kind.
        :return: Whether it is of that kind, or makes one.
        """
        return (
            issubclass(asked, kind)
            if isinstance(asked, type)
            else isinstance(asked, kind)
        )

    @classmethod
    def _asked_in(cls, *, question: SymbolicExpression) -> list[Any]:
        """
        :return: The predicates and functions in a query: what makes them for each
            binding, or they themselves if they are among its values.
        """
        built = [
            each._factory_
            for each in question._all_expressions_
            if isinstance(each, InstantiatedVariable)
        ]
        given = [
            each
            for each in cls._objects_in(question=question)
            if isinstance(each, SymbolicCallable)
        ]
        return [*built, *given]

    def _refuse_strangers(self, *, question: Any) -> None:
        """
        CRAM's predicates answer a question about two worlds as if it were one.

        :raises AskedAboutAnotherWorld: If something in the question is not of this
            world.
        """
        for each in self._objects_in(question=question):
            if isinstance(each, WorldEntity) and each._world is not self.world:
                raise AskedAboutAnotherWorld(stranger=each)

    @classmethod
    def _objects_in(cls, *, question: Any) -> Iterator[Any]:
        """
        :return: Everything that a question names itself.
        """
        if not isinstance(question, SymbolicExpression):
            yield from (
                one
                for each in fields(question)
                if each.init
                for one in cls._each_in(value=vars(question)[each.name])
            )
            return
        for expression in question._all_expressions_:
            if not isinstance(expression, Variable):
                continue
            for value in expression._values_domain_.listed_values:
                yield value
                if isinstance(value, SymbolicCallable):
                    yield from cls._objects_in(question=value)

    @staticmethod
    def _each_in(*, value: Any) -> list[Any]:
        """
        :return: What a list or tuple holds, or the value itself.
        """
        return [*value] if isinstance(value, list | tuple) else [value]


_latest: list[WorldAgent] = []
"""
The agent that was made last for somebody who had none, so that it is kept.
"""


def agent_for(world: World) -> WorldFacts:
    """
    For a system that is asked about a thing and was given no agent, such as by a
    predicate in a query. All systems get the same one, so they have the same facts, and
    during a step it is the one of the coordinator.

    :return: The newest agent for that world, or a new one if there is none.
    """
    if (agent := WorldAgent.newest_for(world=world)) is None:
        agent = WorldAgent(world=world)
        _latest[:] = [agent]
    return agent
