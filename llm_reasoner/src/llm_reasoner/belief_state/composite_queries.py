"""
The recurring questions about the belief state's world that join several relations, each
one predefined query over the conditions the relation queries decide.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.entity_query_language.factories import (
    an,
    and_,
    entity,
    exists,
    not_,
    variable,
)
from krrood.entity_query_language.predicate import symbolic_callable_to_function
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.reasoning.robot_predicates import robot_holds_body
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import Container
from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.belief_state.relation_queries import RelationQueries


# %% the queries
@dataclass(kw_only=True)
class CompositeQueries:
    """
    One query per recurring question joining relations of the belief state's world, each
    relation meaning what it means to :class:`RelationQueries`.
    """

    relations: RelationQueries
    """
    The relation queries whose conditions the composites join, over the same world.
    """

    def pour_destinations(self, *, source: HasRootBody) -> list[Container]:
        """
        :param source: The thing poured from.
        :return: The world's containers other than the source that rest on a body and
            that no robot of the world holds, in the order the world lists them.
        """
        individuals = self.relations.source
        destination = variable(
            Container, domain=individuals.individuals_of(kind=Container)
        )
        support = variable(Body, domain=individuals.individuals_of(kind=Body))
        return list(
            an(
                entity(destination).where(
                    destination != source,
                    self.relations.has_collision_geometry(body=destination.root),
                    exists(
                        support,
                        and_(
                            self.relations.has_collision_geometry(body=support),
                            symbolic_callable_to_function(SupportedBy)(
                                supported=destination.root, supporting=support
                            ),
                        ),
                    ),
                    *[
                        not_(robot_holds_body(robot=robot, body=destination.root))
                        for robot in individuals.individuals_of(kind=AbstractRobot)
                    ],
                )
            ).evaluate()
        )
