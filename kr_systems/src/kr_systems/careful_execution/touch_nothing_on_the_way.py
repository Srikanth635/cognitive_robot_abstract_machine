"""
Keeps the hand and what it holds off everything until the thing is above its target.

Coraplex allows the hand to touch everything for as long as it places something. Only
setting down and letting go need that, and not the way there.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kr_systems.cram_interface.actions import PlaceAction
from kr_systems.cram_interface.collisions import (
    AllowCollisionForEndEffector,
    AvoidCollisionRule,
    CollisionCheck,
    CollisionRule,
)
from kr_systems.cram_interface.motions import CartesianPose
from kr_systems.cram_interface.plans import InsertionPosition, SequentialInsertion
from kr_systems.cram_interface.robots import AbstractRobot, EndEffector
from kr_systems.cram_interface.statecharts import (
    EndedByOwner,
    NodeArtifacts,
    StatechartNode,
)
from kr_systems.cram_interface.world import World
from krrood.symbolic_math.symbolic_math import Scalar

# %% what may be touched, and from when on


@dataclass(kw_only=True)
class AvoidCollisionOfHand(AvoidCollisionRule):
    """
    Keeps a hand, and whatever it holds at the time, away from all that is not the
    robot.
    """

    end_effector: EndEffector
    """
    The hand.
    """

    robot: AbstractRobot = field(repr=False)
    """
    Whose hand it is.
    """

    buffer_zone_distance: float = 0.02
    """
    How close it may get before it is held back, in m.
    """

    def _update(self, *, world: World) -> None:
        moved = set(self.end_effector.bodies_with_collision)
        own = moved | set(self.robot.bodies_with_collision)
        self.added_collision_checks = {
            CollisionCheck.create_and_validate(
                body_a=each, body_b=other, distance=self.buffer_zone_distance
            )
            for each in moved
            for other in world.bodies_with_collision
            if other not in own
        }


@dataclass(eq=False, repr=False, kw_only=True)
class AllowTouching(EndedByOwner, StatechartNode):
    """
    Lets the hand of a place action touch everything from now on.
    """

    place: PlaceAction = field(repr=False)
    """
    The action, in the middle of which this happens.
    """

    on_the_way: AvoidCollisionOfHand = field(repr=False)
    """
    The rule that holds until then.
    """

    at_the_target: AllowCollisionForEndEffector = field(repr=False)
    """
    The rule that holds afterwards.
    """

    def build_artifacts(self) -> NodeArtifacts:
        """
        :return: That it is done at once.
        """
        return NodeArtifacts(observation=Scalar.const_true())

    def on_start(self) -> None:
        """
        Puts the rules for the rest of the action in force.
        """
        super().on_start()
        self.exchange(old=self.on_the_way, new=self.at_the_target)
        self.context.world.collision_manager.put_temporary_rules_in_force(
            rules=self.place.temporary_collision_rules
        )

    def on_reset(self) -> None:
        """
        Has the action begin with the stricter rule again.
        """
        self.exchange(old=self.at_the_target, new=self.on_the_way)
        super().on_reset()

    def exchange(self, *, old: CollisionRule, new: CollisionRule) -> None:
        """
        Gives the place action one rule for another, and takes all of its rules out of
        force.
        """
        rules = self.place.temporary_collision_rules
        self.place.world.collision_manager.take_temporary_rules_out_of_force(
            rules=rules
        )
        self.place.temporary_collision_rules = [
            new if each is old else each for each in rules
        ]


# %% the change to the plan


@dataclass(kw_only=True)
class TouchNothingOnTheWay(SequentialInsertion[PlaceAction]):
    """
    Allows contact in a place action only once the thing was carried to above its
    target.
    """

    @property
    def position(self) -> InsertionPosition:
        return InsertionPosition.AFTER

    def is_applicable(self, *, plan_node: PlaceAction) -> bool:
        return self._allowance(place=plan_node) is not None

    @staticmethod
    def _allowance(*, place: PlaceAction) -> AllowCollisionForEndEffector | None:
        """
        :return: What allows the hand to touch everything, if anything does.
        """
        rules = place.temporary_collision_rules
        return next(
            (each for each in rules if isinstance(each, AllowCollisionForEndEffector)),
            None,
        )

    def anchor(self, *, plan_node: PlaceAction) -> StatechartNode:
        """
        :return: The motion that carries the thing to above its target.
        """
        return next(
            each for each in plan_node.descendants if isinstance(each, CartesianPose)
        )

    def nodes_to_insert(self, *, plan_node: PlaceAction) -> list[StatechartNode]:
        hand = plan_node.arm.end_effector
        return [
            AllowTouching(
                place=plan_node,
                on_the_way=AvoidCollisionOfHand(
                    end_effector=hand, robot=plan_node.robot
                ),
                at_the_target=self._allowance(place=plan_node),
            )
        ]

    def apply(self, *, plan_node: PlaceAction) -> None:
        """
        Differs from the insertion alone in also giving the action the stricter rule.
        """
        super().apply(plan_node=plan_node)
        (allowing,) = (
            each for each in plan_node.descendants if isinstance(each, AllowTouching)
        )
        allowing.exchange(old=allowing.at_the_target, new=allowing.on_the_way)
