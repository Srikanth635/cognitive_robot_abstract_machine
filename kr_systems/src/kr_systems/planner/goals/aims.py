"""
What a goal asks for, one aim after the other, whatever the goal is.

A goal is a condition in EQL. This says what of it is not so yet, and what would have to
become so for that. How it becomes so is up to the planner.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from coraplex.querying.predicates import GripperHolds
from krrood.entity_query_language.core.base_expressions import SymbolicExpression
from krrood.entity_query_language.core.mapped_variable import Attribute
from krrood.entity_query_language.core.variable import InstantiatedVariable, Literal
from krrood.entity_query_language.factories import ConditionType, and_, set_of
from krrood.entity_query_language.operators.comparator import Comparator
from krrood.entity_query_language.operators.core_logical_operators import AND, OR, Not
from krrood.entity_query_language.operators.logical_quantifiers import Exists, ForAll
from krrood.planning.state import State
from krrood.symbol_graph.symbol_graph import Symbol
from kr_systems.knowledge_systems.frames.digital_twin import Frames, NamedSpot, SeenThing
from semantic_digital_twin.reasoning.predicates import InsideRegion, SupportedBy
from semantic_digital_twin.robots.robot_parts import EndEffector
from semantic_digital_twin.semantic_annotations.mixins import (
    HasMovableJoint,
    HasRootBody,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)
from typing_extensions import Any
from kr_systems.world.world_agent import DoorsOf, IsOpen, RestsOn, StandsOn

from kr_systems.planner.goals.needs import (
    HandIsFree,
    IsHeld,
    IsHeldByAny,
    IsInSpot,
    IsInState,
    IsNoted,
    IsNotSo,
    IsOn,
    Need,
    OtherCondition,
    PartIsOpen,
    PartIsShut,
    SpotOn,
)
from kr_systems.planner.plans.shut_away import PartsBefore
from kr_systems.planner.plans.surroundings import Surroundings

# %% what a goal looks like for the planner


@dataclass(kw_only=True, eq=False)
class Option:
    """
    One way in which an aim could be so.
    """

    needs: tuple[Need, ...]
    """
    What has to be so for it at the same time.
    """

    @property
    def moved(self) -> tuple[HasRootBody, ...]:
        """
        The things that have to be somewhere for it.
        """
        return tuple(each.thing for each in self.needs if isinstance(each, IsOn))


class GoalInWorld(ABC):
    """
    A goal, held against a digital twin.
    """

    world: World
    """
    The digital twin.
    """

    @property
    @abstractmethod
    def frames(self) -> Frames:
        """
        The frames that say what can be done.
        """

    @property
    @abstractmethod
    def aims(self) -> tuple[Any, ...]:
        """
        What the goal asks for, part by part.
        """

    @abstractmethod
    def missing(self, *, state: State | None = None) -> list[Any]:
        """
        :param state: What a plan expects.

            None for the world as it is now.
        :return: The aims that are not reached.
        """

    @abstractmethod
    def options(self, *, aim: Any, state: State, room: Surroundings) -> list[Option]:
        """
        :return: What could be brought about for an aim, the best first.
        """

    @abstractmethod
    def asides(self, *, room: Surroundings) -> tuple[SpotOn | HasRootBody, ...]:
        """
        :return: Where something can go that is only in the way.
        """

    @property
    def places(self) -> tuple[SpotOn, ...]:
        """
        The spots that the goal speaks of.
        """
        return ()

    @property
    def not_known_here(self) -> tuple[Any, ...]:
        """
        What belongs to the goal and cannot be checked.
        """
        return ()


# %% a goal that is any condition


@dataclass(kw_only=True, eq=False)
class Aim(Symbol):
    """
    One part of a condition, which can be reached for itself.
    """

    expression: ConditionType
    """
    The part.
    """

    options: tuple[Option, ...]
    """
    What would make it so, each on its own.
    """

    def __str__(self) -> str:
        """
        :return: What has to be so, in words, with the first option for all.
        """
        if not self.options:
            return str(self.expression)
        return " and ".join(str(each) for each in self.options[0].needs)


@dataclass(kw_only=True)
class AimsInWorld(GoalInWorld, ABC):
    """
    A goal that is a number of aims, whoever says what they are.
    """

    world: World
    """
    The digital twin.
    """

    known: Frames
    """
    The frames that say what can be done.
    """

    @property
    def frames(self) -> Frames:
        return self.known

    def missing(self, *, state: State | None = None) -> list[Aim]:
        expected = State() if state is None else state
        return [
            aim
            for aim in self.aims
            if not any(
                all(need.is_met(state=expected) for need in option.needs)
                for option in aim.options
            )
        ]

    def options(self, *, aim: Aim, state: State, room: Surroundings) -> list[Option]:
        """
        Something that serves another part of the goal already is left there if anything
        else will do, and what is behind a shut door comes last.
        """
        taken = [
            thing
            for other in self.aims
            if other is not aim
            for option in other.options
            if all(need.is_met(state=state) for need in option.needs)
            for thing in option.moved
        ]
        return sorted(
            aim.options,
            key=lambda option: (
                any(each is thing for each in option.moved for thing in taken),
                sum(not need.is_met(state=state) for need in option.needs),
                sum(
                    not PartIsOpen(part=part).is_met(state=state)
                    for each in option.moved
                    for part in room.before.of(thing=each)
                ),
            ),
        )

    def asides(self, *, room: Surroundings) -> tuple[SpotOn | HasRootBody, ...]:
        """
        :return: The surfaces that are in the open, those first that are near a hand.
        """
        hands = [each.tool_frame.global_transform.to_np() for each in room.hands]

        def distance(surface: HasRootBody) -> float:
            place = surface.root.global_transform.to_np()[:3, 3]
            ways = [np.linalg.norm(hand[:3, 3] - place) for hand in hands]
            return float(min(ways, default=0.0))

        open_ones = [
            each
            for each in room.surfaces
            if not isinstance(each, HasMovableJoint)
            and not DoorsOf(furniture=each)()
            and self._carries_things(surface=each)
        ]
        return tuple(sorted(open_ones, key=distance))

    @staticmethod
    def _carries_things(*, surface: HasRootBody) -> bool:
        """
        :return: Whether a surface is higher than the floor, which is no place to put
            things.
        """
        root = surface.root
        if not root.has_collision():
            return False
        box = root.collision.bounding_box_collection_in_frame(
            reference_frame=root._world.root
        ).bounding_box()
        return float(box.max_z) > 0.1

    @property
    def places(self) -> tuple[SpotOn, ...]:
        found = (
            need.about.value
            for aim in self.aims
            for option in aim.options
            for need in option.needs
            if isinstance(need, IsInSpot)
        )
        return tuple(dict.fromkeys(found))


@dataclass(kw_only=True)
class ConditionInWorld(AimsInWorld):
    """
    Any condition in EQL as a goal, such as::

        cup = variable(Cup, domain=world.semantic_annotations)
        and_(
            for_all(cup, SupportedBy(supported=cup.root, supporting=table.root)),
            not_(IsOpen(part=door)),
            IsNoted(thing=table, name="clean"),
        )

    It can use the predicates of the digital twin, and for whatever these have no word
    for the slots of the frames, by :class:`~kr_systems.planner.goals.needs.IsNoted` or as an
    attribute of what the frames make of a thing, such as ``seen.washed == True``.
    """

    condition: ConditionType
    """
    The condition.
    """

    @cached_property
    def aims(self) -> tuple[Aim, ...]:
        """
        The parts of the condition that can be reached one by one.
        """
        reader = ConditionReader(world=self.world, frames=self.known)
        return tuple(reader.aims(condition=self.condition))


# %% reading a condition


@dataclass(kw_only=True)
class ConditionReader:
    """
    Reads a condition in EQL as what has to be so, in the terms of the planner.

    Variables stand for what they can be bound to: a part that holds for some value can be
    reached with each of them, and one that has to hold for all is an aim for each.
    """

    world: World
    """
    The digital twin.
    """

    frames: Frames
    """
    Knows what things are.
    """

    room: Surroundings = field(init=False)
    """
    The same world as the planner sees it.
    """

    def __post_init__(self) -> None:
        self.room = Surroundings(
            world=self.world,
            frames=self.frames,
            before=PartsBefore(world=self.world),
        )

    # %% parts

    def aims(self, *, condition: ConditionType) -> Iterator[Aim]:
        """
        :return: The parts of a condition, each with every way in which it could be so.
        """
        if isinstance(condition, bool):
            return
        if isinstance(condition, AND) and not self._variables(condition=condition):
            yield from self.aims(condition=condition.left)
            yield from self.aims(condition=condition.right)
            return
        if isinstance(condition, ForAll):
            for binding in self._bindings(
                variables=(condition.left,), condition=None, others=()
            ):
                needs = self._needs(condition=condition.right, binding=binding)
                yield Aim(expression=condition, options=(Option(needs=needs),))
            return
        yield Aim(
            expression=condition,
            options=tuple(
                Option(needs=self._together(needs=needs))
                for needs in self._options(condition=condition, binding={})
            ),
        )

    def _options(
        self, *, condition: ConditionType, binding: dict[Any, Any]
    ) -> Iterator[tuple[Need, ...]]:
        """
        :param binding: What the variables outside stand for.
        :return: Each way in which a condition could be so.
        """
        if isinstance(condition, OR):
            yield from self._options(condition=condition.left, binding=binding)
            yield from self._options(condition=condition.right, binding=binding)
            return
        if isinstance(condition, Exists):
            fixed, changing = self._split(condition=condition.right)
            where = and_(*fixed) if len(fixed) > 1 else next(iter(fixed), None)
            for each in self._bindings(
                variables=(condition.left,), condition=where, others=()
            ):
                inner = binding | each
                yield tuple(
                    need
                    for part in changing
                    for need in self._needs(condition=part, binding=inner)
                )
            return
        free = [
            each
            for each in self._variables(condition=condition)
            if each._id_ not in binding
        ]
        if free:
            fixed, changing = self._split(condition=condition)
            where = and_(*fixed) if len(fixed) > 1 else next(iter(fixed), None)
            for each in self._bindings(
                variables=tuple(free), condition=where, others=()
            ):
                yield tuple(
                    need
                    for part in changing
                    for need in self._needs(condition=part, binding=binding | each)
                )
            return
        yield self._needs(condition=condition, binding=binding)

    def _split(
        self, *, condition: ConditionType
    ) -> tuple[list[ConditionType], list[ConditionType]]:
        """
        :return: The parts that only say which things are meant, such as their kind, and
            those that can be brought about.
        """
        parts = self._conjuncts(condition=condition)
        fixed = [each for each in parts if not self._can_change(condition=each)]
        return fixed, [each for each in parts if self._can_change(condition=each)]

    @classmethod
    def _conjuncts(cls, *, condition: ConditionType) -> list[ConditionType]:
        """
        :return: The parts that all have to be so.
        """
        if isinstance(condition, AND):
            return [
                *cls._conjuncts(condition=condition.left),
                *cls._conjuncts(condition=condition.right),
            ]
        return [condition]

    def _can_change(self, *, condition: ConditionType) -> bool:
        """
        :return: Whether a part says something that an action can change, as far as the
            planner can read it.
        """
        inner = condition
        while isinstance(inner, Not):
            inner = inner._child_
        if isinstance(inner, (Exists, ForAll, AND, OR)):
            return any(
                self._can_change(condition=each)
                for each in self._conjuncts(condition=inner.right)
            )
        if isinstance(inner, Comparator):
            return self._slot_of(comparison=inner) is not None
        return isinstance(inner, InstantiatedVariable) and inner._type_ in READ_FROM

    # %% variables

    @staticmethod
    def _variables(*, condition: ConditionType) -> list[Any]:
        """
        :return: The variables of a condition that no quantifier in it binds.
        """
        bound, found = set(), {}
        for each in (condition, *condition._descendants_):
            if isinstance(each, (Exists, ForAll)):
                bound.add(each.left._id_)
        for each in (condition, *condition._descendants_):
            is_variable = hasattr(each, "_domain_source_") and not isinstance(
                each, (Literal, InstantiatedVariable)
            )
            if is_variable and each._id_ not in bound:
                found[each._id_] = each
        return list(found.values())

    @staticmethod
    def _bindings(
        *,
        variables: tuple[Any, ...],
        condition: ConditionType | None,
        others: tuple[Any, ...],
    ) -> list[dict[Any, Any]]:
        """
        :return: What the variables can stand for where a condition holds.
        """
        query = set_of(*variables, *others)
        if condition is not None:
            query = query.where(condition)
        return [
            {each._id_: found[each] for each in variables} for found in query.tolist()
        ]

    def _value(self, *, expression: Any, binding: dict[Any, Any]) -> Any:
        """
        :return: What an expression stands for, given what its variables do.
        """
        if not isinstance(expression, SymbolicExpression):
            return expression
        if isinstance(expression, Literal):
            return expression._value_
        if expression._id_ in binding:
            return binding[expression._id_]
        if isinstance(expression, Attribute):
            inner = self._value(expression=expression._child_, binding=binding)
            return getattr(inner, expression._attribute_name_)
        found = set_of(expression).tolist()
        return found[0][expression] if found else None

    # %% single conditions

    def _needs(
        self, *, condition: ConditionType, binding: dict[Any, Any]
    ) -> tuple[Need, ...]:
        """
        :return: What has to be so for a condition, once its variables are bound.
        """
        if isinstance(condition, AND):
            both = (condition.left, condition.right)
            return self._together(
                needs=tuple(
                    need
                    for each in both
                    for need in self._needs(condition=each, binding=binding)
                )
            )
        if isinstance(condition, Not):
            return self._opposite(condition=condition, binding=binding)
        if isinstance(condition, Exists):
            options = self._options(condition=condition, binding=binding)
            return next(options, (OtherCondition(expression=condition),))
        if isinstance(condition, Comparator):
            need = self._read_slot(comparison=condition, binding=binding)
            return (need or OtherCondition(expression=condition),)
        if isinstance(condition, InstantiatedVariable):
            read = READ_FROM.get(condition._type_)
            if read is not None:
                values = {
                    name: self._value(expression=each, binding=binding)
                    for name, each in condition._child_variables_.items()
                }
                need = read(self, values)
                if need is not None:
                    return (need,)
        return (OtherCondition(expression=condition),)

    def _opposite(self, *, condition: Not, binding: dict[Any, Any]) -> tuple[Need, ...]:
        """
        :return: What has to be so for something not to be so.
        """
        inner = condition._child_
        if isinstance(inner, Exists):
            return self._none_of(quantified=inner, binding=binding)
        needs = self._needs(condition=inner, binding=binding)
        if len(needs) != 1 or isinstance(needs[0], OtherCondition):
            return (OtherCondition(expression=condition),)
        (need,) = needs
        match need:
            case PartIsOpen():
                return (PartIsShut(part=need.part),)
            case IsInState():
                return (
                    IsInState(thing=need.thing, slot=need.slot, value=not need.value),
                )
            case IsNotSo():
                return (need.opposite,)
        return (IsNotSo(opposite=need),)

    def _none_of(
        self, *, quantified: Exists, binding: dict[Any, Any]
    ) -> tuple[Need, ...]:
        """
        :return: What has to be so for nothing to be as a condition says: the opposite for
            each thing that it could be about. That a hand holds nothing is one need.
        """
        options = list(self._options(condition=quantified, binding=binding))
        needs = [need for option in options for need in option]
        if any(len(option) != 1 for option in options):
            return (OtherCondition(expression=Not(quantified)),)
        hands = {id(each.hand): each.hand for each in needs if isinstance(each, IsHeld)}
        if len(hands) == 1 and all(isinstance(each, IsHeld) for each in needs):
            (hand,) = hands.values()
            return (HandIsFree(hand=hand, things=self.room.things),)
        return tuple(
            (
                PartIsShut(part=each.part)
                if isinstance(each, PartIsOpen)
                else IsNotSo(opposite=each)
            )
            for each in needs
        )

    @staticmethod
    def _together(*, needs: tuple[Need, ...]) -> tuple[Need, ...]:
        """
        :return: The same needs, where being on something and being in a spot of it are
            one.
        """
        spots = {id(each.thing): each for each in needs if isinstance(each, IsInSpot)}
        return tuple(
            each
            for each in needs
            if type(each) is not IsOn or id(each.thing) not in spots
        )

    # %% slots of the frames

    @staticmethod
    def _slot_of(*, comparison: Comparator) -> tuple[Any, str] | None:
        """
        :return: What a comparison is about and the name of its slot, if it says that a
            slot of something seen holds something.
        """
        left = comparison.left
        is_equal = getattr(comparison.operation, "__name__", "") == "eq"
        if not is_equal or not isinstance(left, Attribute):
            return None
        return left._child_, left._attribute_name_

    def _read_slot(
        self, *, comparison: Comparator, binding: dict[Any, Any]
    ) -> Need | None:
        """
        :return: That a slot holds something, or None if no slot of a frame is meant.
        """
        found = self._slot_of(comparison=comparison)
        if found is None:
            return None
        owner = self._value(expression=found[0], binding=binding)
        value = self._value(expression=comparison.right, binding=binding)
        owner = owner.annotation if type(owner) is SeenThing else owner
        value = value.annotation if type(value) is SeenThing else value
        if not isinstance(owner, HasRootBody):
            return None
        return self.need_for(owner=owner, slot=found[1], value=value)

    def need_for(self, *, owner: HasRootBody, slot: str, value: Any) -> Need | None:
        """
        :return: That a slot of a thing holds a value, in the terms of the digital twin
            where it has one for that.
        """
        if slot == "location":
            return IsOn(thing=owner, carrier=value)
        if not isinstance(value, bool):
            return None
        if slot == "held":
            held = IsHeldByAny(thing=owner, hands=self.room.hands)
            return held if value else IsNotSo(opposite=held)
        if slot == "open" and isinstance(owner, HasMovableJoint):
            return PartIsOpen(part=owner) if value else PartIsShut(part=owner)
        return IsInState(thing=owner, slot=slot, value=value)

    # %% bodies

    def thing_at(self, *, body: Any) -> HasRootBody | None:
        """
        :return: What a body is, or the annotation itself if it is one.
        """
        if isinstance(body, KinematicStructureEntity):
            return self.room.annotation_of(body=body)
        return body


def _held(reader: ConditionReader, values: dict[str, Any]) -> Need | None:
    thing, hand = reader.thing_at(body=values["body"]), values["end_effector"]
    if thing is None or not isinstance(hand, EndEffector):
        return None
    return IsHeld(thing=thing, hand=hand)


def _supported(reader: ConditionReader, values: dict[str, Any]) -> Need | None:
    thing = reader.thing_at(body=values["supported"])
    carrier = reader.thing_at(body=values["supporting"])
    return None if None in (thing, carrier) else IsOn(thing=thing, carrier=carrier)


def _standing(reader: ConditionReader, values: dict[str, Any]) -> Need | None:
    thing = reader.thing_at(body=values["thing"])
    carrier = reader.thing_at(body=values.get("carrier", values.get("furniture")))
    return None if None in (thing, carrier) else IsOn(thing=thing, carrier=carrier)


def _inside(reader: ConditionReader, values: dict[str, Any]) -> Need | None:
    thing = reader.thing_at(body=values["body"])
    spot = reader.thing_at(body=values["region"])
    if thing is None or not isinstance(spot, NamedSpot):
        return None
    carrier = reader.thing_at(body=spot.root.parent_kinematic_structure_entity)
    return IsInSpot(thing=thing, spot=spot, carrier=carrier)


def _opened(reader: ConditionReader, values: dict[str, Any]) -> Need | None:
    return PartIsOpen(part=values["part"])


def _noted(reader: ConditionReader, values: dict[str, Any]) -> Need | None:
    return reader.need_for(owner=values["thing"], slot=values["name"], value=True)


READ_FROM = {
    GripperHolds: _held,
    SupportedBy: _supported,
    RestsOn: _standing,
    StandsOn: _standing,
    InsideRegion: _inside,
    IsOpen: _opened,
    IsNoted: _noted,
}
"""
How a predicate of the digital twin is read as something that can be brought about.

Any other condition only says which things are meant, or cannot be brought about.
"""
