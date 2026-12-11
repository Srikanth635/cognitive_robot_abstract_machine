"""
The belief state asked as the home an activity is checked in: the things it holds of a
kind, and whether a relation holds of given things, now or with one thing supposed to
rest elsewhere.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
)
from typing_extensions import Any

from llm_reasoner.belief_state.facts import BodyFacts
from llm_reasoner.belief_state.position_queries import PositionQueries
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    RelationDefinition,
)
from llm_reasoner.planner.home_to_check import ConditionOutcome, HomeToCheck
from llm_reasoner.planner.home_kinds import HomeKinds


# %% the home
@dataclass(frozen=True, kw_only=True)
class SupposedPlace:
    """
    Where a thing of the believed world is supposed to rest instead of where it is.
    """

    body: Body
    """
    The body of the thing.
    """

    world_T_body: HomogeneousTransformationMatrix
    """
    Where the body is supposed to lie, in the frame of the world.
    """

    support: Body
    """
    The body it is supposed to rest on there.
    """


@dataclass(kw_only=True)
class BelievedHome(HomeToCheck):
    """
    The world the robot believes in, asked as a home.

    A thing is named by its handle, and a relation is judged only where the belief state
    computes it: left of, right of, beyond, in front of, and supports.
    """

    belief_state: BeliefState
    """
    The belief state asked.
    """

    supposed_place: SupposedPlace | None = None
    """
    One thing supposed to rest elsewhere than it does, if any; the world is left as it
    is.
    """

    def kinds(self) -> HomeKinds:
        return HomeKinds(count_by_kind=self.belief_state.kinds_of_things())

    def things_of_kind(self, *, kind: str) -> list[str]:
        return [
            self.belief_state.handles.handle_of(individual=thing)
            for thing in self.belief_state.things()
            if type(thing).__name__ == kind
        ]

    def relation_outcome(
        self, *, relation: RelationDefinition, things: list[str]
    ) -> ConditionOutcome:
        computations = self._computations()
        entities = [
            BodyFacts.root_entity(
                individual=self.belief_state.handles.individual_of(handle=thing)
            )
            for thing in things
        ]
        if relation not in computations or not self._are_bodies_but_a_viewpoint(
            relation=relation, entities=entities
        ):
            return ConditionOutcome.CANNOT_BE_JUDGED
        if computations[relation](*entities):
            return ConditionOutcome.HOLDS
        return ConditionOutcome.DOES_NOT_HOLD

    def _computations(self) -> dict[RelationDefinition, Callable[..., bool]]:
        """
        :return: For each relation the belief state computes, the question answering
            it, taking the entities of the relation's arguments in their order.
        """
        positions = self._positions_asked()
        return {
            RelationDefinition.LEFT_OF: lambda located, reference, viewpoint: (
                positions.is_left_of(
                    located=located, reference=reference, viewpoint=viewpoint
                )
            ),
            RelationDefinition.RIGHT_OF: lambda located, reference, viewpoint: (
                positions.is_right_of(
                    located=located, reference=reference, viewpoint=viewpoint
                )
            ),
            RelationDefinition.BEYOND: lambda located, reference, viewpoint: (
                positions.is_beyond(
                    located=located, reference=reference, viewpoint=viewpoint
                )
            ),
            RelationDefinition.IN_FRONT_OF: lambda located, viewpoint: (
                positions.is_in_front_of(located=located, viewpoint=viewpoint)
            ),
            RelationDefinition.SUPPORTS: lambda support, supported: self._rests_on(
                supported=supported, support=support
            ),
        }

    def _positions_asked(self) -> PositionQueries:
        """
        :return: The questions of position, answered with the thing of
            :attr:`supposed_place` lying where it is supposed to.
        """
        if self.supposed_place is None:
            return self.belief_state.positions
        return self.belief_state.positions.supposing(
            body=self.supposed_place.body,
            world_T_body=self.supposed_place.world_T_body,
        )

    def _rests_on(self, *, supported: Body, support: Body) -> bool:
        """
        :return: Whether the one body rests on the other; the thing of
            :attr:`supposed_place` rests on what it is supposed to rest on and on
            nothing else.
        """
        if self.supposed_place is not None and supported is self.supposed_place.body:
            return support is self.supposed_place.support
        return support in self.belief_state.relations.supporting_bodies(body=supported)

    @staticmethod
    def _are_bodies_but_a_viewpoint(
        *, relation: RelationDefinition, entities: list[KinematicStructureEntity | None]
    ) -> bool:
        """
        :param relation: A relation the belief state computes.
        :param entities: What stands in the world for the things asked about.
        :return: Whether every thing whose shape decides the relation is a body with a
            collision shape; the last thing of a relation seen from a viewpoint only
            has to be somewhere.
        """
        seen_from_a_viewpoint = relation is not RelationDefinition.SUPPORTS
        shaped = entities[:-1] if seen_from_a_viewpoint else entities
        return entities[-1] is not None and all(
            isinstance(entity, Body) and entity.has_collision() for entity in shaped
        )
