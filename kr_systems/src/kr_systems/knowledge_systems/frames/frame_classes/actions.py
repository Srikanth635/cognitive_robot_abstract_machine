"""
What a robot can do in any room.  Each action knows what it expects, which action usually brings that about, and what
it changes.  How it is carried out is the business of whoever does it.
"""

from __future__ import annotations

import typing
from collections.abc import Iterable
from dataclasses import dataclass

from krrood.entity_query_language.factories import ConditionType, and_, literal
from krrood.planning.assertive_knowledge_action import AssertiveKnowledgeAction
from krrood.planning.effect import Assignment, Effect

from kr_systems.knowledge_systems.frames.frame_classes.entities import Item, Robot, Surface
from kr_systems.knowledge_systems.frames.frame_classes.expectations import Expectation, expects
from kr_systems.knowledge_systems.frames.frame_classes.expressions import Comparison, Sign, parse
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.symbolic import symbolic
from kr_systems.knowledge_systems.frames.frame_classes.transitions import Aspect, Transition


@dataclass(kw_only=True, eq=False)
class Action(Frame, AssertiveKnowledgeAction):
    """
    Something the robot can do.

    It is an action of KRROOD as well, with a condition and effects in its entity query language (EQL).  So a
    :class:`~krrood.planning.state.State` can say how things would be after it, and leaves the things themselves as they are.  Which
    action to take is not decided here.
    """

    __eq__ = object.__eq__
    __hash__ = object.__hash__

    part_roles: typing.ClassVar[dict[str, str]] = {}
    """The roles that are played by a part of what plays another role, such as the cap of the target."""
    is_general: typing.ClassVar[bool] = False
    """Whether it is only the general idea of several actions, and cannot be done as such."""
    before: typing.ClassVar[tuple[Aspect, ...]] = ()
    """How its things are when it starts."""
    after: typing.ClassVar[tuple[Aspect, ...]] = ()
    """How they are when it is done.  What this leaves out is as before."""

    robot: Robot

    @classmethod
    def written_expectations(cls) -> list[Expectation]:
        """In the order they are written, which is the order in which they are repaired."""
        by_name: dict[str, Expectation] = {}
        for kind in reversed(cls.lineage()):
            by_name |= {n: e for n, e in vars(kind).items() if isinstance(e, Expectation)}
        return list(by_name.values())

    @classmethod
    def transition(cls, requires: Iterable[str] = ()) -> Transition:
        """
        The frame it starts from and the one it leads to.

        :param requires: conditions that were found to be needed as well.
        """
        return Transition.of([cls.__name__], cls.before, cls.after, requires=requires)

    def precondition(self) -> ConditionType:
        """What it expects, in EQL.  Something that is not known yet does not count as fulfilled."""
        conditions = [symbolic(expected.formula, self) for expected in self.written_expectations()]
        return and_(*conditions) if len(conditions) > 1 else next(iter(conditions), literal(True))

    def effects(self) -> list[Effect]:
        """What is certainly different afterwards, in EQL."""
        changes = ((parse(change.slot), parse(change.becomes)) for change in self.transition().changes)
        return [Assignment(fact=symbolic(Comparison(slot, Sign.IS, holds), self)) for slot, holds in changes]

    def is_same_as(self, other: Action) -> bool:
        """Whether both would do the same thing to the same things."""
        return type(self) is type(other) and self.roles() == other.roles()

    def roles(self) -> dict[str, Frame]:
        """The things that take part, without what is a part of one of them."""
        return {n: v for n, v in vars(self).items() if isinstance(v, Frame) and n not in self.part_roles}


@dataclass(kw_only=True, eq=False)
class Navigating(Action):
    """Driving up to a surface."""

    target: Surface

    before = Aspect.all({"robot.location": None})
    after = Aspect.all({"robot.location": "target"})


@dataclass(kw_only=True, eq=False)
class PickingUp(Action):
    """Grasping an item and lifting it."""

    target: Item

    before = Aspect.all(
        {
            "robot.hand_empty": "True",
            "robot.location": "target.location",
            "target.present": "True",
            "target.held": "False",
        }
    )
    after = Aspect.all({"robot.hand_empty": "False", "target.held": "True", "target.location": None})

    @expects
    def hand_is_empty(self) -> bool:
        """the hand is empty"""
        return self.robot.hand_empty

    @hand_is_empty.otherwise
    def empty_hand(self) -> Action:
        return EmptyingHand(robot=self.robot)

    @expects
    def target_is_found(self) -> bool:
        """the target is where it is believed to be"""
        return self.target.present

    @target_is_found.otherwise
    def search(self) -> Action:
        return Searching(robot=self.robot, target=self.target)

    @expects
    def target_is_near(self) -> bool:
        """the robot is where the target is"""
        return self.robot.location == self.target.location

    @target_is_near.otherwise
    def approach(self) -> Action:
        return Navigating(robot=self.robot, target=self.target.location)

    @expects
    def target_is_light_enough(self) -> bool:
        """the robot can lift the target"""
        return self.target.weight <= self.robot.payload


@dataclass(kw_only=True, eq=False)
class Placing(Action):
    """Putting an item down on a surface."""

    target: Item
    destination: Surface
    spot: str | None = None
    """Where exactly, if it matters: the name of a spot on the destination."""

    before = Aspect.all(
        {
            "destination.clear": "True",
            "robot.location": "destination",
            "robot.hand_empty": "False",
            "target.held": "True",
            "target.location": None,
        }
    )
    after = Aspect.all(
        {
            "destination.clear": None,
            "robot.hand_empty": "True",
            "target.held": "False",
            "target.location": "destination",
        }
    )

    @expects
    def there_is_room(self) -> bool:
        """there is room on the destination"""
        return self.destination.clear

    @there_is_room.otherwise
    def clear_destination(self) -> Action:
        return Clearing(robot=self.robot, target=self.destination)

    @expects
    def target_is_held(self) -> bool:
        """the target is in the hand"""
        return self.target.held

    @target_is_held.otherwise
    def pick_up(self) -> Action:
        return PickingUp(robot=self.robot, target=self.target)

    @expects
    def destination_is_near(self) -> bool:
        """the robot is at the destination"""
        return self.robot.location == self.destination

    @destination_is_near.otherwise
    def approach(self) -> Action:
        return Navigating(robot=self.robot, target=self.destination)


@dataclass(kw_only=True, eq=False)
class Searching(Action):
    """Visiting surfaces, likeliest first, until an item is found."""

    target: Item

    before = Aspect.all({"target.present": "False"})
    after = Aspect.all({"target.present": "True"})


@dataclass(kw_only=True, eq=False)
class Clearing(Action):
    """Moving something off a full surface."""

    target: Surface

    before = Aspect.all({"target.clear": "False"})
    after = Aspect.all({"target.clear": "True"})


@dataclass(kw_only=True, eq=False)
class EmptyingHand(Action):
    """Putting down whatever the hand holds."""

    before = Aspect.all({"robot.hand_empty": "False"})
    after = Aspect.all({"robot.hand_empty": "True"})


ACTIONS: tuple[type[Action], ...] = (Navigating, PickingUp, Placing, Searching, Clearing, EmptyingHand)
