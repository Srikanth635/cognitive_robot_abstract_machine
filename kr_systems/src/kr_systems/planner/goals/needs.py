"""
What has to be so, before an action or in the end, each as a condition in EQL.

A condition only names basic facts, such as ``IsOpen`` and ``GripperHolds``. What is
worked out from them in Python reads the digital twin itself, and would not notice what
a :class:`~krrood.planning.state.State` expects.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from coraplex.querying.predicates import GripperHolds
from kr_systems import Evidence, NotKnown, Statement, YesOrNo
from krrood.entity_query_language.core.base_expressions import SymbolicExpression
from krrood.entity_query_language.core.variable import InstantiatedVariable
from krrood.entity_query_language.evaluation import ConditionEvaluation
from krrood.entity_query_language.factories import (
    ConditionType,
    and_,
    exists,
    literal,
    not_,
    variable_from,
)
from krrood.entity_query_language.operators.core_logical_operators import Not
from krrood.planning.state import State
from krrood.symbol_graph.symbol_graph import Symbol
from kr_systems.knowledge_systems.frames.digital_twin import NamedSpot
from semantic_digital_twin.reasoning.predicates import InsideRegion, SupportedBy
from semantic_digital_twin.robots.robot_parts import EndEffector
from semantic_digital_twin.semantic_annotations.mixins import (
    HasMovableJoint,
    HasRootBody,
)
from typing_extensions import Any
from kr_systems.world.world_agent import IsOpen, NotedOf


def symbolic(value: Any) -> SymbolicExpression:
    """
    :return: An object as EQL reads it, or what is an expression already.
    """
    return value if isinstance(value, SymbolicExpression) else literal(value)


# %% what the twin has no word for, and how a slot is named


@dataclass(eq=False, kw_only=True)
class IsNoted(YesOrNo):
    """
    Whether somebody noted that a thing is in some state, by the name of the slot that
    the frames have for it, such as ``washed``.

    It stands for everything that the digital twin has no predicate for. A plan can count
    on it, and nobody can see afterwards whether it is so.
    """

    thing: HasRootBody
    """
    The thing.
    """

    name: str
    """
    The name of the slot.
    """

    @property
    def said(self) -> bool | NotKnown:
        """
        Yes or no, or that nobody noted it.
        """
        return NotedOf(thing=self.thing, name=self.name)()


def is_only_noted(*, condition: ConditionType) -> bool:
    """
    :return: Whether a condition is a note that nobody can check in the digital twin.
    """
    inner = condition._child_ if isinstance(condition, Not) else condition
    return isinstance(inner, InstantiatedVariable) and inner._type_ is IsNoted


@dataclass(frozen=True, kw_only=True)
class SpotOn:
    """
    A spot on what carries it, such as the right side of a seat at a table.
    """

    carrier: HasRootBody
    """
    What carries things there.
    """

    spot: NamedSpot
    """
    The spot.
    """

    has_room_for_several: bool = False
    """
    Whether more than one thing can stand there.
    """


@dataclass(frozen=True, kw_only=True)
class SlotValue:
    """
    What a slot of a frame holds, for something in the digital twin.
    """

    slot: str
    """
    The name of the slot, such as ``held``.
    """

    owner: Any
    """
    What it is about: a thing, a door, a hand or a spot.
    """

    value: Any
    """
    What it holds: yes or no, or for ``location`` what carries the thing.
    """


# %% what all needs have in common


@dataclass(kw_only=True, eq=False)
class Need(Symbol, Statement, ABC):
    """
    Something that has to be so before an action.
    """

    said_by: str | None = None
    """
    The language model that said so.

    None if it rests on no model.
    """

    found_in: str = "planner"
    """
    Where it is written that the action needs this: in the planner, or in the frame with
    this name.
    """

    brought_about_by: str | None = None
    """
    The frame of the action that usually sees to it, if the frames say so.
    """

    evidence: list[Evidence] = field(default_factory=list)
    """
    What was observed about it.
    """

    @abstractmethod
    def condition(self) -> ConditionType:
        """
        :return: What has to be so, in EQL.
        """

    @property
    def about(self) -> SlotValue | None:
        """
        The slot that has to hold something for it.

        None if no slot says it.
        """
        return None

    def facts(self) -> list[ConditionType]:
        """
        :return: What is so once it is met, one basic fact each.
        """
        return [self.condition()]

    @property
    def can_be_checked(self) -> bool:
        """
        Whether the digital twin shows if it is so.
        """
        return True

    def is_same_as(self, other: Need) -> bool:
        """
        :return: Whether both ask for the same, whoever says so.
        """
        return type(self) is type(other) and str(self) == str(other)

    def is_met(self, *, state: State) -> bool:
        """
        :return: Whether it is so in a state.
        """
        return ConditionEvaluation.from_condition(
            condition=self.condition(), state=state
        ).is_satisfied


# %% hands


@dataclass(kw_only=True, eq=False)
class HandIsFree(Need):
    """
    A hand holds nothing.
    """

    hand: EndEffector
    """
    The hand.
    """

    things: tuple[HasRootBody, ...]
    """
    Everything that it could hold.
    """

    @property
    def about(self) -> SlotValue:
        """
        Whether the hand is empty.
        """
        return SlotValue(slot="hand_empty", owner=self.hand, value=True)

    def facts(self) -> list[ConditionType]:
        """
        A hand is freed by what becomes of the thing in it, so nothing is so only by
        itself.
        """
        return []

    def condition(self) -> ConditionType:
        held = variable_from(self.things)
        return not_(
            exists(held, GripperHolds(end_effector=symbolic(self.hand), body=held.root))
        )

    def __str__(self) -> str:
        """
        :return: The need in words.
        """
        return f"{self.hand.name.name} is free"


@dataclass(kw_only=True, eq=False)
class IsHeld(Need):
    """
    A hand holds a certain thing.
    """

    thing: HasRootBody
    """
    The thing.
    """

    hand: EndEffector
    """
    The hand.
    """

    @property
    def about(self) -> SlotValue:
        """
        Whether the thing is held.
        """
        return SlotValue(slot="held", owner=self.thing, value=True)

    def condition(self) -> ConditionType:
        return GripperHolds(
            end_effector=symbolic(self.hand), body=symbolic(self.thing).root
        )

    def __str__(self) -> str:
        """
        :return: The need in words.
        """
        return f"{self.thing.root.name.name} is in {self.hand.name.name}"


@dataclass(kw_only=True, eq=False)
class IsHeldByAny(Need):
    """
    One of several hands holds a certain thing.
    """

    thing: HasRootBody
    """
    The thing.
    """

    hands: tuple[EndEffector, ...]
    """
    The hands.
    """

    @property
    def about(self) -> SlotValue:
        """
        Whether the thing is held.
        """
        return SlotValue(slot="held", owner=self.thing, value=True)

    def condition(self) -> ConditionType:
        hand = variable_from(self.hands)
        return exists(
            hand, GripperHolds(end_effector=hand, body=symbolic(self.thing).root)
        )

    def __str__(self) -> str:
        """
        :return: The need in words.
        """
        return f"{self.thing.root.name.name} is in a hand"


# %% doors and drawers


@dataclass(kw_only=True, eq=False)
class PartIsOpen(Need):
    """
    A door or a drawer stands open.
    """

    part: HasMovableJoint
    """
    The door or drawer.
    """

    @property
    def about(self) -> SlotValue:
        """
        Whether the part is open.
        """
        return SlotValue(slot="open", owner=self.part, value=True)

    def condition(self) -> ConditionType:
        return IsOpen(part=symbolic(self.part))

    def __str__(self) -> str:
        """
        :return: The need in words.
        """
        return f"{self.part.root.name.name} is open"


@dataclass(kw_only=True, eq=False)
class PartIsShut(Need):
    """
    A door or a drawer does not stand open.
    """

    part: HasMovableJoint
    """
    The door or drawer.
    """

    @property
    def about(self) -> SlotValue:
        """
        Whether the part is open.
        """
        return SlotValue(slot="open", owner=self.part, value=False)

    def condition(self) -> ConditionType:
        return not_(IsOpen(part=symbolic(self.part)))

    def __str__(self) -> str:
        """
        :return: The need in words.
        """
        return f"{self.part.root.name.name} is shut"


# %% where things are


@dataclass(kw_only=True, eq=False)
class IsOn(Need):
    """
    Something carries a thing.
    """

    thing: HasRootBody
    """
    The thing.
    """

    carrier: HasRootBody
    """
    What carries it, such as a table or a shelf.
    """

    @property
    def about(self) -> SlotValue:
        """
        Where the thing is.
        """
        return SlotValue(slot="location", owner=self.thing, value=self.carrier)

    def condition(self) -> ConditionType:
        return SupportedBy(
            supported=symbolic(self.thing).root,
            supporting=symbolic(self.carrier).root,
        )

    def __str__(self) -> str:
        """
        :return: The need in words.
        """
        return f"{self.thing.root.name.name} is on {self.carrier.root.name.name}"


@dataclass(kw_only=True, eq=False)
class IsInSpot(IsOn):
    """
    A thing stands in a spot of what carries it.
    """

    spot: NamedSpot
    """
    The spot.
    """

    has_room_for_several: bool = False
    """
    Whether more than one thing can stand there.
    """

    @property
    def about(self) -> SlotValue:
        """
        Where the thing is.
        """
        place = SpotOn(
            carrier=self.carrier,
            spot=self.spot,
            has_room_for_several=self.has_room_for_several,
        )
        return SlotValue(slot="location", owner=self.thing, value=place)

    def facts(self) -> list[ConditionType]:
        thing, spot = symbolic(self.thing), symbolic(self.spot)
        return [
            SupportedBy(supported=thing.root, supporting=symbolic(self.carrier).root),
            InsideRegion(body=thing.root, region=spot.root),
            SpotIsFree.takes_up(thing=thing, spot=spot),
        ]

    def condition(self) -> ConditionType:
        inside = InsideRegion(
            body=symbolic(self.thing).root, region=symbolic(self.spot).root
        )
        return and_(super().condition(), inside)

    def __str__(self) -> str:
        """
        :return: The need in words.
        """
        return f"{self.thing.root.name.name} is at {self.spot.label}"


@dataclass(kw_only=True, eq=False)
class SpotIsFree(Need):
    """
    Nothing on a surface takes up a spot.
    """

    spot: NamedSpot
    """
    The spot.
    """

    carrier: HasRootBody
    """
    The surface.
    """

    others: tuple[HasRootBody, ...]
    """
    Everything that could stand there.
    """

    @staticmethod
    def takes_up(*, thing: Any, spot: Any) -> SymbolicExpression:
        """
        :return: The condition that so much of a thing is in a spot that nothing else can
            be put there, even if most of it is outside.
        """
        return InsideRegion(
            body=thing.root, region=spot.root, minimum_contained_fraction=0.25
        )

    @classmethod
    def is_in_the_way(cls, *, thing: Any, spot: Any, carrier: Any) -> ConditionType:
        """
        :return: The condition that a thing stands on a surface and takes up a spot.
        """
        return and_(
            SupportedBy(supported=thing.root, supporting=carrier.root),
            cls.takes_up(thing=thing, spot=spot),
        )

    @property
    def about(self) -> SlotValue:
        """
        Whether the spot is clear.
        """
        place = SpotOn(carrier=self.carrier, spot=self.spot)
        return SlotValue(slot="clear", owner=place, value=True)

    def facts(self) -> list[ConditionType]:
        """
        A spot is freed by what becomes of the things in it, so nothing is so only by
        itself.
        """
        return []

    def condition(self) -> ConditionType:
        other = variable_from(self.others)
        in_the_way = self.is_in_the_way(
            thing=other, spot=symbolic(self.spot), carrier=symbolic(self.carrier)
        )
        return not_(exists(other, in_the_way))

    def __str__(self) -> str:
        """
        :return: The need in words.
        """
        return f"{self.spot.label} is free"


# %% everything else


@dataclass(kw_only=True, eq=False)
class IsInState(Need):
    """
    A thing is in a state that the frames have a slot for, such as ``washed``, and the
    digital twin no predicate.
    """

    thing: HasRootBody
    """
    The thing.
    """

    slot: str
    """
    The name of the slot.
    """

    value: bool = True
    """
    Whether it has to be so, or has to be not so.
    """

    @property
    def about(self) -> SlotValue:
        """
        The slot itself.
        """
        return SlotValue(slot=self.slot, owner=self.thing, value=self.value)

    @property
    def can_be_checked(self) -> bool:
        return False

    def condition(self) -> ConditionType:
        noted = IsNoted(thing=symbolic(self.thing), name=symbolic(self.slot))
        return noted if self.value else not_(noted)

    def __str__(self) -> str:
        """
        :return: The need in words.
        """
        words = self.slot.replace("_", " ")
        return f"{self.thing.root.name.name} is {'' if self.value else 'not '}{words}"


@dataclass(kw_only=True, eq=False)
class IsNotSo(Need):
    """
    The opposite of something, such as that a thing is not on a table.
    """

    opposite: Need
    """
    What must not be so.
    """

    @property
    def about(self) -> SlotValue | None:
        """
        The same slot, which must not hold that.
        """
        about = self.opposite.about
        if about is None or not isinstance(about.value, bool):
            return None
        return SlotValue(slot=about.slot, owner=about.owner, value=not about.value)

    @property
    def can_be_checked(self) -> bool:
        return self.opposite.can_be_checked

    def condition(self) -> ConditionType:
        return not_(self.opposite.condition())

    def facts(self) -> list[ConditionType]:
        return [not_(each) for each in self.opposite.facts()]

    def __str__(self) -> str:
        """
        :return: The need in words.
        """
        return f"it is not so that {self.opposite}"


@dataclass(kw_only=True, eq=False)
class OtherCondition(Need):
    """
    A condition that no slot of a frame says, so that nobody knows what brings it about.
    """

    expression: ConditionType
    """
    The condition.
    """

    def condition(self) -> ConditionType:
        return self.expression

    def __str__(self) -> str:
        """
        :return: The need in words.
        """
        return str(self.expression)
