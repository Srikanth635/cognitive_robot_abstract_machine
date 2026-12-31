"""
Where on a surface something is to go, in words such as "right of the vase". The words
come from a person, a plan or a system. The digital twin samples the points, and its own
predicates say which of them the words fit::

    beside = SpotInWords.from_robot(side=Side.RIGHT_OF, other=vase, robot=robot)
    away = PuttingAway(..., spot=beside)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from krrood.entity_query_language.factories import entity, variable
from krrood.entity_query_language.query.query import Entity
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
)
from semantic_digital_twin.reasoning.predicates import (
    Behind,
    InFrontOf,
    LeftOf,
    RightOf,
    ViewDependentSpatialRelation,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from typing_extensions import Self, Sequence

from kr_systems.coordinator.cram.exceptions import NobodyLooksThere, NoPredicateForThat


class Side(StrEnum):
    """
    The words that the digital twin has a predicate for, as a person means them who
    looks at the thing.
    """

    RIGHT_OF = "right of"
    LEFT_OF = "left of"
    IN_FRONT_OF = "in front of"
    """
    Between whoever looks and the thing.
    """

    BEHIND = "behind"
    """
    Beyond the thing.
    """

    NEAR = "near"
    """
    On whichever side, the closest first.
    """

    @classmethod
    def from_words(cls, *, words: str) -> Self:
        """
        :raises NoPredicateForThat: If the digital twin has nothing that the words could
            be asked with, such as for "near the edge of".
        """
        known = [each.value for each in cls]
        if words not in known:
            raise NoPredicateForThat(words=words, known=known)
        return cls(words)

    @property
    def relation(self) -> type[ViewDependentSpatialRelation] | None:
        """
        The predicate of the digital twin, if it takes one.

        For the twin "in front" is where the looking goes, so beyond the thing. A person
        means the side that they see.
        """
        match self:
            case Side.RIGHT_OF:
                return RightOf
            case Side.LEFT_OF:
                return LeftOf
            case Side.IN_FRONT_OF:
                return Behind
            case Side.BEHIND:
                return InFrontOf
            case Side.NEAR:
                return None


@dataclass(frozen=True, kw_only=True, eq=False)
class SpotInWords:
    """
    A spot on a surface, said by what stands there.
    """

    side: Side
    """
    On which side.
    """

    other: HasRootBody
    """
    Of what.
    """

    seen_from: HomogeneousTransformationMatrix3Dimensional
    """
    From where it is looked at, with the first axis in the direction of the looking.
    """

    @classmethod
    def from_robot(
        cls, *, side: Side, other: HasRootBody, robot: AbstractRobot
    ) -> Self:
        """
        The words keep the meaning that they have now, also if the robot turns away
        later.

        :raises NobodyLooksThere: If the thing is behind the robot, where its left and
            right are the other way round.
        """
        seen_from = robot.root.global_transform
        ahead = InFrontOf(
            point=other.root.global_transform.position,
            other=seen_from.position,
            point_of_view=seen_from,
        )
        if not ahead():
            raise NobodyLooksThere(thing_name=other.root.name.name)
        return cls(side=side, other=other, seen_from=seen_from)

    def __str__(self) -> str:
        """
        :return: The spot in words.
        """
        return f"{self.side} {self.other.root.name.name}"

    def fitting(
        self, *, points: Sequence[Point3Dimensional]
    ) -> Entity[Point3Dimensional]:
        """
        :param points: Points in the world, in the order in which they are preferred.
        :return: The query for those that the words fit, in the same order.
        """
        point = variable(Point3Dimensional, domain=points)
        if self.side.relation is None:
            return entity(point)
        relation = self.side.relation(
            point=point,
            other=self.other.root.global_transform.position,
            point_of_view=self.seen_from,
        )
        return entity(point).where(relation)
