"""
Physical facts about the individuals of a world, asked for by handle: the shape, pose
and mass the world model gives them, and what the scene states they hold.
"""

from __future__ import annotations

import hashlib
import json
import math
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum

from krrood.utils import T
from typing_extensions import Any

from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValue, ValueSetup
from llm_reasoner.world.exceptions import FactNotKnown
from llm_reasoner.world.naming import HandleRegistry
from llm_reasoner.world.statements import ContainedMaterial, SceneStatements


# %% facts
class WorldFact(StrEnum):
    """
    The facts given about an individual of a world.
    """

    SHAPE = "shape"
    """
    The surface of the individual in its own frame.
    """

    POSE = "pose"
    """
    Where the individual is in the world and how it is turned.
    """

    MASS = "mass"
    """
    The mass of the individual, in kilograms.
    """

    CONTENTS = "contents"
    """
    The material a container holds and how full it is.
    """

    HELD_AT = "held_at"
    """
    Where the hand holding the individual is in the world and how it is turned; only an
    individual an agent holds has it.
    """


# %% values of facts
@dataclass(frozen=True, kw_only=True)
class Point:
    """
    A point in space, in metres.
    """

    x: float
    """
    The coordinate along the x axis.
    """

    y: float
    """
    The coordinate along the y axis.
    """

    z: float
    """
    The coordinate along the z axis.
    """


@dataclass(frozen=True, kw_only=True)
class Rotation:
    """
    A rotation as a unit quaternion.
    """

    x: float
    """
    The x component of the quaternion's vector part.
    """

    y: float
    """
    The y component of the quaternion's vector part.
    """

    z: float
    """
    The z component of the quaternion's vector part.
    """

    w: float
    """
    The quaternion's scalar part.
    """

    def measure_tilt(self) -> float:
        """
        :return: The angle, in radians, between the rotated z-axis and the world's.
        """
        upright_component = 1.0 - 2.0 * (self.x**2 + self.y**2)
        return math.acos(max(-1.0, min(1.0, upright_component)))


@dataclass(frozen=True, kw_only=True)
class Pose:
    """
    Where an individual is in the world frame and how it is turned.
    """

    position: Point
    """
    The origin of the individual's frame.
    """

    rotation: Rotation
    """
    The rotation of the individual's frame.
    """


@dataclass(frozen=True, kw_only=True)
class Triangle:
    """
    A face of a shape, given by the positions of its corners among the shape's vertices.
    """

    first: int
    """
    The first corner.
    """

    second: int
    """
    The second corner, counter-clockwise from the first seen from outside.
    """

    third: int
    """
    The third corner.
    """


@dataclass(frozen=True, kw_only=True)
class Extent:
    """
    How far a surface reaches along each axis of its own frame, in metres.
    """

    along_x: float
    """
    The reach along the x axis.
    """

    along_y: float
    """
    The reach along the y axis.
    """

    along_z: float
    """
    The reach along the z axis.
    """


@dataclass(frozen=True, kw_only=True)
class Shape:
    """
    The surface of an individual as triangles, in the individual's own frame.
    """

    vertices: tuple[Point, ...]
    """
    The corners of the triangles.
    """

    triangles: tuple[Triangle, ...]
    """
    The faces of the surface.
    """

    @property
    def extent(self) -> Extent:
        """
        How far the surface reaches along each axis of the individual's own frame.
        """
        return Extent(
            along_x=max(vertex.x for vertex in self.vertices)
            - min(vertex.x for vertex in self.vertices),
            along_y=max(vertex.y for vertex in self.vertices)
            - min(vertex.y for vertex in self.vertices),
            along_z=max(vertex.z for vertex in self.vertices)
            - min(vertex.z for vertex in self.vertices),
        )

    @property
    def digest(self) -> str:
        """
        The SHA-256 digest of the vertices and triangles, the same for the same surface.
        """
        surface = [
            [[vertex.x, vertex.y, vertex.z] for vertex in self.vertices],
            [
                [triangle.first, triangle.second, triangle.third]
                for triangle in self.triangles
            ],
        ]
        return hashlib.sha256(json.dumps(surface).encode()).hexdigest()

    @property
    def digest_iri(self) -> str:
        """
        The IRI naming the surface by its digest.
        """
        return f"urn:sha256:{self.digest}"


@dataclass(frozen=True, kw_only=True)
class IndividualFacts:
    """
    Every physical fact given about one individual, each one not given ``None`` and
    named among the missing.
    """

    handle: str
    """
    The handle of the individual.
    """

    kind_name: str
    """
    The name of the individual's kind.
    """

    pose: GradedValue[Pose] | None
    """
    Where the individual is in the world frame and how it is turned.
    """

    extent: GradedValue[Extent] | None
    """
    How far the individual's surface reaches along each axis of its own frame.
    """

    shape_digest: str | None
    """
    The digest of the individual's surface, the same for individuals of the same shape.
    """

    mass: GradedValue[float] | None
    """
    The mass of the individual, in kilograms.
    """

    material: GradedValue[str] | None
    """
    The material the scene states the individual holds.
    """

    fill_share: GradedValue[float] | None
    """
    How full the scene states the individual is, from 0 to 1 of its capacity.
    """

    held_at: GradedValue[Pose] | None
    """
    Where the hand holding the individual is in the world frame and how it is turned.
    """

    missing: list[WorldFact]
    """
    The facts neither the world model nor the scene gives.
    """


# %% what a world model gives
@dataclass(frozen=True, kw_only=True)
class PhysicalFactMethods:
    """
    How a world model gives each of the physical facts it holds, each in a sentence.
    """

    shape: str
    """
    How it gives the surface of an individual.
    """

    pose: str
    """
    How it gives the pose of an individual.
    """

    mass: str
    """
    How it gives the mass of an individual.
    """

    held_at: str
    """
    How it gives the pose of the hand holding an individual.
    """

    @property
    def extent(self) -> str:
        """
        How the extent of an individual is obtained from its surface.
        """
        return f"the reach along each axis of its own frame of {self.shape}"


class PhysicalFacts(ABC):
    """
    The physical facts a world model holds about its individuals.
    """

    @property
    @abstractmethod
    def methods(self) -> PhysicalFactMethods:
        """
        How the world model gives each of its facts.
        """

    @abstractmethod
    def shape(self, *, individual: Any) -> Shape | None:
        """
        :return: The surface of the individual, ``None`` when the world model has none.
        """

    @abstractmethod
    def pose(self, *, individual: Any) -> Pose | None:
        """
        :return: The pose of the individual, ``None`` when the world model has none.
        """

    @abstractmethod
    def mass(self, *, individual: Any) -> float | None:
        """
        :return: The mass of the individual in kilograms, ``None`` when the world model
            has none.
        """

    @abstractmethod
    def holding_pose(self, *, individual: Any) -> Pose | None:
        """
        :return: The pose of the hand holding the individual, ``None`` when no agent
            holds it or the world model does not say.
        """


# %% facts by handle
@dataclass(kw_only=True)
class WorldFacts:
    """
    The facts about the individual a handle names, from the world model and from what
    the scene states.
    """

    handles: HandleRegistry
    """
    Gives the individuals the handles name.
    """

    physical: PhysicalFacts
    """
    The facts the world model holds.
    """

    statements: SceneStatements = field(default_factory=SceneStatements)
    """
    What the scene states beyond the world model.
    """

    def shape(self, *, handle: str) -> Shape:
        """
        :return: The surface of the individual in its own frame.
        :raises FactNotKnown: When the world model gives none.
        """
        individual = self.handles.individual_of(handle=handle)
        return self._known(
            handle=handle,
            fact=WorldFact.SHAPE,
            value=self.physical.shape(individual=individual),
        )

    def pose(self, *, handle: str) -> Pose:
        """
        :return: The pose of the individual in the world frame.
        :raises FactNotKnown: When the world model gives none.
        """
        individual = self.handles.individual_of(handle=handle)
        return self._known(
            handle=handle,
            fact=WorldFact.POSE,
            value=self.physical.pose(individual=individual),
        )

    def mass(self, *, handle: str) -> float:
        """
        :return: The mass of the individual in kilograms.
        :raises FactNotKnown: When the world model gives none.
        """
        individual = self.handles.individual_of(handle=handle)
        return self._known(
            handle=handle,
            fact=WorldFact.MASS,
            value=self.physical.mass(individual=individual),
        )

    def held_at(self, *, handle: str) -> Pose:
        """
        :return: The pose in the world frame of the hand holding the individual.
        :raises FactNotKnown: When no agent holds the individual.
        """
        individual = self.handles.individual_of(handle=handle)
        return self._known(
            handle=handle,
            fact=WorldFact.HELD_AT,
            value=self.physical.holding_pose(individual=individual),
        )

    def contents(self, *, handle: str) -> ContainedMaterial:
        """
        :return: What the scene states the container holds.
        :raises FactNotKnown: When the scene states nothing of it.
        """
        individual = self.handles.individual_of(handle=handle)
        return self._known(
            handle=handle,
            fact=WorldFact.CONTENTS,
            value=self.statements.stated_contents(individual=individual),
        )

    def unknown_facts(
        self, *, handle: str, facts: Iterable[WorldFact]
    ) -> list[WorldFact]:
        """
        :param facts: The facts asked about.
        :return: Those of the facts that neither the world model nor the scene gives of
            the individual, in the order asked.
        """
        individual = self.handles.individual_of(handle=handle)
        given_by = {
            WorldFact.SHAPE: self.physical.shape,
            WorldFact.POSE: self.physical.pose,
            WorldFact.MASS: self.physical.mass,
            WorldFact.CONTENTS: self.statements.stated_contents,
            WorldFact.HELD_AT: self.physical.holding_pose,
        }
        return [fact for fact in facts if given_by[fact](individual=individual) is None]

    def describe(self, *, handle: str) -> IndividualFacts:
        """
        :return: Every fact given about the individual, the missing ones named: what
            the world model holds graded *Observed*, what the scene states *Stated*.
        """
        individual = self.handles.individual_of(handle=handle)
        shape = self.physical.shape(individual=individual)
        contents = self.statements.stated_contents(individual=individual)
        given = {
            WorldFact.SHAPE: shape,
            WorldFact.POSE: self.physical.pose(individual=individual),
            WorldFact.MASS: self.physical.mass(individual=individual),
            WorldFact.CONTENTS: contents,
            WorldFact.HELD_AT: self.physical.holding_pose(individual=individual),
        }
        methods = self.physical.methods
        return IndividualFacts(
            handle=handle,
            kind_name=type(individual).__name__,
            pose=self._observed(value=given[WorldFact.POSE], method=methods.pose),
            extent=(
                None
                if shape is None
                else GradedValue(
                    value=shape.extent,
                    grade=EvidenceGrade.OBSERVED,
                    setup=ValueSetup(
                        method=methods.extent, sources=(shape.digest_iri,)
                    ),
                )
            ),
            shape_digest=None if shape is None else shape.digest,
            mass=self._observed(value=given[WorldFact.MASS], method=methods.mass),
            material=self._stated(
                value=None if contents is None else contents.material
            ),
            fill_share=self._stated(
                value=None if contents is None else contents.fill_share
            ),
            held_at=self._observed(
                value=given[WorldFact.HELD_AT], method=methods.held_at
            ),
            missing=[fact for fact in WorldFact if given[fact] is None],
        )

    @staticmethod
    def _observed(*, value: T | None, method: str) -> GradedValue[T] | None:
        """
        :param value: A value the world model holds, or ``None``.
        :param method: How the world model gives it.
        :return: The value graded *Observed*; ``None`` when the world model holds none.
        """
        if value is None:
            return None
        return GradedValue(
            value=value, grade=EvidenceGrade.OBSERVED, setup=ValueSetup(method=method)
        )

    @staticmethod
    def _stated(*, value: T | None) -> GradedValue[T] | None:
        """
        :param value: A value the scene states, or ``None``.
        :return: The value graded *Stated*; ``None`` when the scene states none.
        """
        if value is None:
            return None
        return GradedValue(
            value=value,
            grade=EvidenceGrade.STATED,
            setup=ValueSetup(method=SceneStatements.contents_method),
        )

    @staticmethod
    def _known(*, handle: str, fact: WorldFact, value: T | None) -> T:
        """
        :return: The value of a fact that is given.
        :raises FactNotKnown: When it is not.
        """
        if value is None:
            raise FactNotKnown(handle=handle, fact=fact)
        return value
