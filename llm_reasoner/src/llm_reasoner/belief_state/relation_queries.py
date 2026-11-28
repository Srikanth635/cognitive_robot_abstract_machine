"""
The questions deciding the relations the belief state computes about now: what rests on
what, what lies inside what, and what a robot or a gripper holds, each one predefined
query over the semantic digital twin's own predicates.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.entity_query_language.factories import an, entity, variable
from krrood.entity_query_language.predicate import symbolic_callable_to_function
from semantic_digital_twin.reasoning.predicates import InsideOf, SupportedBy
from semantic_digital_twin.reasoning.robot_predicates import (
    is_body_in_gripper,
    robot_holds_body,
)
from semantic_digital_twin.reasoning.world_rdr.rules import HasCollisionGeometry
from semantic_digital_twin.robots.robot_parts import AbstractRobot, EndEffector
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody, IsGraspable
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Any

from llm_reasoner.world.sources import WorldSource


# %% the queries
@dataclass(kw_only=True)
class RelationQueries:
    """
    One query per question about a relation the belief state computes, over the
    individuals of its world.

    A thing stands for its root body, and only bodies with collision geometry rest, lie
    inside, support, enclose or are held.
    """

    source: WorldSource
    """
    The individuals of the belief state's world, which the queries range over.
    """

    held_ray_share: float = 0.0
    """
    The share of the rays between a gripper's fingers that hit a body, above which the
    gripper holds it.
    """

    @staticmethod
    def has_collision_geometry(*, body: Any) -> Any:
        """
        :param body: A body, or a variable ranging over bodies.
        :return: The condition that the body carries collision geometry of its own.
        """
        return symbolic_callable_to_function(HasCollisionGeometry)(body=body)

    # %% support
    def supporting_bodies(self, *, body: Body) -> list[Body]:
        """
        :param body: A body of the world.
        :return: The bodies the body rests on.
        """
        support = variable(Body, domain=self.source.individuals_of(kind=Body))
        return list(
            an(
                entity(support).where(
                    self.has_collision_geometry(body=support),
                    symbolic_callable_to_function(SupportedBy)(
                        supported=body, supporting=support
                    ),
                )
            ).evaluate()
        )

    def things_resting_on(
        self, *, support: Body, kind: type[HasRootBody] = HasRootBody
    ) -> list[HasRootBody]:
        """
        :param support: A body of the world.
        :param kind: Only things of this kind.
        :return: The things resting on the body.
        """
        resting = variable(kind, domain=self.source.individuals_of(kind=kind))
        return list(
            an(
                entity(resting).where(
                    self.has_collision_geometry(body=resting.root),
                    symbolic_callable_to_function(SupportedBy)(
                        supported=resting.root, supporting=support
                    ),
                )
            ).evaluate()
        )

    # %% containment
    def enclosing_bodies(self, *, body: Body) -> list[Body]:
        """
        :param body: A body of the world.
        :return: The other bodies the body lies inside.
        """
        if not body.has_collision():
            return []
        outer = variable(Body, domain=self.source.individuals_of(kind=Body))
        return list(
            an(
                entity(outer).where(
                    outer != body,
                    self.has_collision_geometry(body=outer),
                    symbolic_callable_to_function(InsideOf)(body=body, other=outer),
                )
            ).evaluate()
        )

    def contained_things(
        self, *, container: Body, kind: type[HasRootBody] = HasRootBody
    ) -> list[HasRootBody]:
        """
        :param container: A body of the world.
        :param kind: Only things of this kind.
        :return: The things lying inside the body, none of them rooted at it.
        """
        if not container.has_collision():
            return []
        inner = variable(kind, domain=self.source.individuals_of(kind=kind))
        return list(
            an(
                entity(inner).where(
                    inner.root != container,
                    self.has_collision_geometry(body=inner.root),
                    symbolic_callable_to_function(InsideOf)(
                        body=inner.root, other=container
                    ),
                )
            ).evaluate()
        )

    # %% holding
    def things_held_by_robot(
        self, *, robot: AbstractRobot, kind: type[IsGraspable] = IsGraspable
    ) -> list[IsGraspable]:
        """
        :param robot: A robot of the world.
        :param kind: Only things of this kind.
        :return: The graspable things the robot holds in one of its grippers.
        """
        held = variable(kind, domain=self.source.individuals_of(kind=kind))
        return list(
            an(
                entity(held).where(
                    self.has_collision_geometry(body=held.root),
                    robot_holds_body(robot=robot, body=held.root),
                )
            ).evaluate()
        )

    def things_held_by_gripper(
        self, *, gripper: EndEffector, kind: type[IsGraspable] = IsGraspable
    ) -> list[IsGraspable]:
        """
        :param gripper: A gripper of a robot of the world.
        :param kind: Only things of this kind.
        :return: The graspable things the gripper holds.
        """
        held = variable(kind, domain=self.source.individuals_of(kind=kind))
        return list(
            an(
                entity(held).where(
                    self.has_collision_geometry(body=held.root),
                    is_body_in_gripper(body=held.root, gripper=gripper)
                    > self.held_ray_share,
                )
            ).evaluate()
        )
