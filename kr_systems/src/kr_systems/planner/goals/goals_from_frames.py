"""
Goals that the frames describe, by the word that one would use for them.

A person writes such a frame, or a language model describes it when somebody asks for
what no frame is about yet. The frames check that before they keep it. What a goal means
in the digital twin is worked out where it is used: for a meal in
:mod:`kr_systems.planner.table_setting.settings`, and for the state of a room here, from the rules of the
frame.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cached_property
from itertools import product

from kr_systems import Model, NotKnown
from krrood.entity_query_language.factories import and_, or_
from krrood.planning.state import State
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import UnknownActionError
from kr_systems.knowledge_systems.frames.frame_classes.expressions import (
    AllOf,
    AnyOf,
    Comparison,
    Expression,
    Fixed,
    Not,
    Sign,
    SlotOf,
    parse,
)
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import Scenario
from kr_systems.knowledge_systems.frames.frame_classes.states import RoomState, Rule
from kr_systems.knowledge_systems.frames.language.models import steady
from kr_systems.knowledge_systems.frames.writing.describers import ModelDescriber
from kr_systems.knowledge_systems.frames.digital_twin import AnnotationDescriber, Frames
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.world import World
from typing_extensions import Any
from kr_systems.world.world_agent import NotedOf

from kr_systems.planner.goals.aims import Aim, AimsInWorld, ConditionReader, Option
from kr_systems.planner.goals.needs import IsInState, IsNotSo, Need
from kr_systems.planner.plans.surroundings import Surroundings

NOW = State()
"""
The world as it is, with nothing expected.
"""

# %% finding the frame for a word


@dataclass(kw_only=True)
class GoalsFromFrames:
    """
    Finds the frame for how something should be in the end.
    """

    frames: Frames
    """
    The frames that are asked.
    """

    model: Model | None = None
    """
    The language model that describes a goal that no frame is about.

    If there is none, nobody is asked.
    """

    def scenario(self, *, general: type[Scenario], word: str) -> type[Scenario]:
        """
        :param general: The sort of goal, such as a table that is set.
        :param word: The word for it, such as ``breakfast`` or ``tidy``.
        :return: The frame. One that a model described is kept with the others.
        :raises UnknownActionError: If there is none and nobody can describe one.
        """
        knowledge = self.frames.knowledge
        try:
            return knowledge.scenario(general, word)
        except UnknownActionError:
            if self.model is None:
                raise
        with self._asking_model():
            return knowledge.scenario(general, word)

    def get_to_know(self, *, frame_name: str) -> Frames:
        """
        Have a frame made for things that a newly described goal needs and that none is
        about.

        :return: The frames with it, which are laid out only once and so are read again.
        """
        if self.frames.catalogue.find(frame_name) is None:
            with self._asking_model():
                self.frames.knowledge.kind_or_new(frame_name, Item)
            self.frames = type(self.frames)(knowledge=self.frames.knowledge)
        return self.frames

    @contextmanager
    def _asking_model(self) -> Iterator[None]:
        """
        Let the model, if there is one, describe what is new for as long as this lasts.
        """
        if self.model is None:
            yield
            return
        knowledge = self.frames.knowledge
        usual = knowledge.describer
        knowledge.describer = AnnotationDescriber(
            other=ModelDescriber(model=steady(self.model))
        )
        try:
            yield
        finally:
            knowledge.describer = usual


# %% what nobody can tell


@dataclass(frozen=True, kw_only=True)
class CannotTell:
    """
    Something that a goal asks for, and that nobody can tell of a thing here, so that
    nothing is done about it.
    """

    what: str
    """
    What the goal asks for.
    """

    thing: str
    """
    The name of the thing.
    """

    def __str__(self) -> str:
        """
        :return: The same as a sentence.
        """
        return f"nobody can tell of {self.thing} whether {self.what}"


# %% a rule and what it is about


@dataclass(kw_only=True)
class RuleReader:
    """
    Reads the expressions of a rule for one thing, in the terms of the planner.
    """

    reader: ConditionReader
    """
    Knows which slot of a frame is which fact of the digital twin.
    """

    roles: Mapping[str, tuple[Any, ...]]
    """
    What each name in the expressions can stand for.

    If it is nothing, the digital twin has nothing like it.
    """

    unclear: list[str] = field(default_factory=list, init=False)
    """
    The parts that nobody can tell anything about.
    """

    def ways(self, *, expression: Expression) -> list[tuple[Need, ...]]:
        """
        :return: Each way in which an expression could be so. What nobody can tell is
            left out of it, and kept in :attr:`unclear`.
        """
        match expression:
            case AllOf():
                parts = [self.ways(expression=each) for each in expression.of]
                return [
                    tuple(need for way in ways for need in way)
                    for ways in product(*parts)
                ]
            case AnyOf():
                return [
                    way for each in expression.of for way in self.ways(expression=each)
                ]
        ways = self._single(expression=expression)
        if ways is None or any(
            self._is_unknown(need=need) for way in ways for need in way
        ):
            self.unclear.append(str(expression))
            return [()]
        return ways

    def is_so(self, *, expression: Expression) -> bool | None:
        """
        :return: Whether an expression holds now, or None if nobody can tell.
        """
        match expression:
            case AllOf() | AnyOf():
                settles = expression.settles
                parts = [self.is_so(expression=each) for each in expression.of]
                if settles in parts:
                    return settles
                return None if None in parts else not settles
            case Not():
                inner = self.is_so(expression=expression.of)
                return None if inner is None else not inner
        ways = self._single(expression=expression)
        if ways is None or any(
            self._is_unknown(need=need) for way in ways for need in way
        ):
            return None
        return any(all(need.is_met(state=NOW) for need in way) for way in ways)

    def _single(self, *, expression: Expression) -> list[tuple[Need, ...]] | None:
        """
        :return: Each way in which a single comparison could be so, or None if the
            digital twin has no word for it.
        """
        match expression:
            case Comparison(
                left=SlotOf(role=role, slot=slot),
                sign=(Sign.IS | Sign.IS_NOT) as sign,
                right=right,
            ) if slot:
                owners, values = self.roles.get(role, ()), self._values(of=right)
            case _:
                return None
        if len(owners) != 1 or not values:
            return None
        needs = [
            self.reader.need_for(owner=owners[0], slot=slot, value=value)
            for value in values
        ]
        if None in needs:
            return None
        if sign is Sign.IS:
            return [(need,) for need in needs]
        return [tuple(IsNotSo(opposite=need) for need in needs)]

    def _values(self, *, of: Expression) -> tuple[Any, ...]:
        """
        :return: What the right side of a comparison can stand for.
        """
        match of:
            case Fixed(value=bool() as value):
                return (value,)
            case SlotOf(role=role, slot=""):
                return self.roles.get(role, ())
            case SlotOf(role=role, slot="location"):
                return tuple(
                    carrier
                    for each in self.roles.get(role, ())
                    for carrier in self.reader.room.carriers_of(thing=each)
                )
        return ()

    @staticmethod
    def _is_unknown(*, need: Need) -> bool:
        """
        :return: Whether it is about a note that nobody made.
        """
        inner = need.opposite if isinstance(need, IsNotSo) else need
        return isinstance(inner, IsInState) and isinstance(
            NotedOf(thing=inner.thing, name=inner.slot)(), NotKnown
        )


# %% where things belong


@dataclass(kw_only=True)
class Homes:
    """
    Finds the furniture where things are usually kept.
    """

    room: Surroundings
    """
    The digital twin as the planner sees it.
    """

    def of(self, *, thing: HasRootBody) -> tuple[HasRootBody, ...]:
        """
        :return: Where the frames say that such a thing is usually kept, or if there is
            no such furniture here, where it is kept otherwise. The most usual place is
            the first.
        """
        known = self.room.frames.catalogue.meant_by(thing)
        if known is None:
            return ()
        usual = known.usual("location")
        others = known.second_best_places
        for kinds in (() if isinstance(usual, NotKnown) else usual.links, others):
            found = [
                surface
                for kind in kinds
                for surface in self.room.furniture
                if self._is_called(surface=surface, kind=kind.name)
            ]
            if found:
                return self._inmost(surfaces=tuple(dict.fromkeys(found)))
        return ()

    def _inmost(self, *, surfaces: tuple[HasRootBody, ...]) -> tuple[HasRootBody, ...]:
        """
        :return: The surfaces without those that others of them are a part of, since
            what is kept in a fridge stands on one of its shelves.
        """
        wholes = [self.room.whole_of(surface=each) for each in surfaces]
        return tuple(
            each for each in surfaces if not any(each is whole for whole in wholes)
        )

    def _is_called(self, *, surface: HasRootBody, kind: str) -> bool:
        """
        :return: Whether a surface is such a place. What is inside of something that can
            be shut is a part of that: a shelf in a fridge is a place in the fridge, and
            not where all goes that is kept on shelves.
        """
        whole = self.room.whole_of(surface=surface)
        if whole is None:
            return self._is_just(annotation=surface, kind=kind)
        if self._is_just(annotation=whole, kind=kind):
            return True
        return not self.room.can_be(filler=whole, state="open") and self._is_just(
            annotation=surface, kind=kind
        )

    def _is_just(self, *, annotation: HasRootBody, kind: str) -> bool:
        """
        :return: Whether something is of a kind, and not of a more special one with a
            name of its own.
        """
        known = self.room.frames.catalogue.meant_by(annotation)
        return known is not None and known.name == kind


# %% the state of a room as a goal


@dataclass(kw_only=True)
class RoomStateInWorld(AimsInWorld):
    """
    How a room should be, such as tidy, held against a digital twin::

        RoomStateInWorld.from_word(word="cleared", world=world, known=frames)

    The frame has rules about every thing of some kind. Each rule becomes one aim for
    each thing that it applies to, in EQL over the digital twin. Which things these are
    is settled when the goal is taken on, since a thing that is put away from the table
    must not drop out of the goal.
    """

    state: type[RoomState]
    """
    The frame.
    """

    fillers: Mapping[str, HasRootBody] = field(default_factory=dict)
    """
    What somebody said about the surfaces that the frame leaves open, by the name of
    the slot, such as ``place`` for the only surface that it is about.
    """

    unclear: list[CannotTell] = field(default_factory=list, init=False)
    """
    What nobody can tell of the things here.
    """

    @classmethod
    def from_word(
        cls,
        *,
        word: str,
        world: World,
        known: Frames,
        model: Model | None = None,
        fillers: Mapping[str, HasRootBody] | None = None,
    ) -> RoomStateInWorld:
        """
        :param word: The word for the state.
        :param model: The language model that describes it if no frame is about it.
        :raises UnknownActionError: If nobody can say what the word means.
        """
        asked = GoalsFromFrames(frames=known, model=model)
        state = asked.scenario(general=RoomState, word=word)
        return cls(state=state, world=world, known=known, fillers=dict(fillers or {}))

    # %% what the goal asks for

    @cached_property
    def aims(self) -> tuple[Aim, ...]:
        self.unclear.clear()
        return tuple(
            aim for rule in self.state.described_by.rules for aim in self._of(rule=rule)
        )

    @property
    def not_known_here(self) -> tuple[CannotTell, ...]:
        return tuple(dict.fromkeys(self.unclear)) if self.aims is not None else ()

    @cached_property
    def reader(self) -> ConditionReader:
        """
        Knows which slot of a frame is which fact of the digital twin.
        """
        return ConditionReader(world=self.world, frames=self.known)

    @cached_property
    def open_surfaces(self) -> dict[str, tuple[HasRootBody, ...]]:
        """
        By the name of the slot, the surfaces that the frame leaves open: what somebody
        said, or else what is usual, if there is something like that here.
        """
        return {
            slot.name: (
                (self.fillers[slot.name],)
                if slot.name in self.fillers
                else tuple(
                    each
                    for each in self.reader.room.furniture
                    if slot.typical in self.reader.room.kinds_of(filler=each)
                )
            )
            for slot in self.state.described_by.slots
        } | {name: (each,) for name, each in self.fillers.items()}

    def _of(self, *, rule: Rule) -> Iterator[Aim]:
        """
        :return: What a rule asks for, thing by thing. Where nobody can tell, that is
            noted down instead.
        """
        homes = Homes(room=self.reader.room)
        for target in self._fillers_of(kind=rule.kind):
            if not self._is_in_scope(thing=target):
                continue
            partners = (
                [None]
                if rule.partner is None
                else [
                    each
                    for each in self._fillers_of(kind=rule.partner)
                    if each is not target
                ]
            )
            for partner in partners:
                roles = self.open_surfaces | {
                    "target": (target,),
                    "partner": () if partner is None else (partner,),
                    "home": homes.of(thing=target),
                }
                case = RuleReader(reader=self.reader, roles=roles)
                if not self._applies(rule=rule, case=case):
                    continue
                aim = self._aim(rule=rule, case=case, target=target)
                if aim is not None:
                    yield aim

    @staticmethod
    def _applies(*, rule: Rule, case: RuleReader) -> bool:
        """
        :return: Whether a rule is about a thing at all.
        """
        if rule.given is None:
            return True
        is_so = case.is_so(expression=parse(rule.given).canonical())
        return rule.if_unknown if is_so is None else is_so

    def _aim(self, *, rule: Rule, case: RuleReader, target: HasRootBody) -> Aim | None:
        """
        :return: What a rule asks for one thing, or None if nobody can tell any of it.
        """
        ways = case.ways(expression=parse(rule.expectation.condition).canonical())
        self.unclear += [
            CannotTell(what=each, thing=target.root.name.name) for each in case.unclear
        ]
        options = [Option(needs=way) for way in ways if way]
        if not options or len(options) < len(ways):
            return None
        expressions = [
            self._joined(with_=and_, parts=[need.condition() for need in each.needs])
            for each in options
        ]
        return Aim(
            expression=self._joined(with_=or_, parts=expressions),
            options=tuple(options),
        )

    @staticmethod
    def _joined(*, with_: Any, parts: list[Any]) -> Any:
        """
        :return: Conditions as one.
        """
        return parts[0] if len(parts) == 1 else with_(*parts)

    # %% what it is about

    def _fillers_of(self, *, kind: str) -> list[HasRootBody]:
        """
        :return: Everything here of a kind.
        """
        room = self.reader.room
        return [
            each
            for each in (*room.things, *room.furniture)
            if kind in room.kinds_of(filler=each)
        ]

    def _is_in_scope(self, *, thing: HasRootBody) -> bool:
        """
        :return: Whether the goal is about a thing: one on the surface that it is
            limited to, or that surface. Without such a surface it is about the room.
        """
        places = self.open_surfaces.get("place", ())
        if not places:
            return True
        carriers = self.reader.room.carriers_of(thing=thing)
        return any(each is place for place in places for each in (thing, *carriers))
