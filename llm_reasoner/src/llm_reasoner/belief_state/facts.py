"""
The physical facts a semantic digital twin world holds about its bodies: their surface,
their pose, their mass and the gripper holding them.
"""

from __future__ import annotations

from dataclasses import dataclass

from semantic_digital_twin.reasoning.robot_predicates import is_body_in_gripper
from semantic_digital_twin.robots.robot_parts import EndEffector
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
)
from typing_extensions import Any

from llm_reasoner.world.facts import (
    PhysicalFactMethods,
    PhysicalFacts,
    Point,
    Pose,
    Rotation,
    Shape,
    Triangle,
)


# %% physical facts
@dataclass(kw_only=True)
class BodyFacts(PhysicalFacts):
    """
    The physical facts of a semantic digital twin world: a body's visual surface, its
    pose, the mass its inertial properties state, and the tool frame of the gripper
    holding it.

    An annotated thing has the facts of its root body.
    """

    world: World
    """
    The world whose bodies the facts are about.
    """

    held_ray_share: float = 0.0
    """
    The share of the rays between a gripper's fingers that hit a body, above which the
    gripper holds it.
    """

    @property
    def methods(self) -> PhysicalFactMethods:
        return PhysicalFactMethods(
            shape="the combined visual mesh of the body standing for it in the belief "
            "state",
            pose="the global pose of the body standing for it in the belief state",
            mass="the mass the inertial properties of the body standing for it state",
            held_at="the tool frame of the gripper the body standing for it is in",
        )

    def shape(self, *, individual: Any) -> Shape | None:
        body = self._body_standing_for(individual=individual)
        if body is None or not body.visual:
            return None
        mesh = body.visual.combined_mesh
        if mesh is None or mesh.is_empty:
            return None
        return Shape(
            vertices=tuple(
                Point(x=float(x), y=float(y), z=float(z)) for x, y, z in mesh.vertices
            ),
            triangles=tuple(
                Triangle(first=int(first), second=int(second), third=int(third))
                for first, second, third in mesh.faces
            ),
        )

    def pose(self, *, individual: Any) -> Pose | None:
        body = self._body_standing_for(individual=individual)
        if body is None:
            return None
        return self._pose_in_world(entity=body)

    def mass(self, *, individual: Any) -> float | None:
        body = self._body_standing_for(individual=individual)
        if body is None or body.inertial is None:
            return None
        return body.inertial.mass

    def holding_pose(self, *, individual: Any) -> Pose | None:
        body = self._body_standing_for(individual=individual)
        if body is None or not body.has_collision():
            return None
        holding = [
            gripper
            for gripper in self.world.get_semantic_annotations_by_type(EndEffector)
            if is_body_in_gripper(body, gripper) > self.held_ray_share
        ]
        if not holding:
            return None
        return self._pose_in_world(entity=holding[0].tool_frame)

    @staticmethod
    def _body_standing_for(*, individual: Any) -> Body | None:
        """
        :param individual: An individual of the world.
        :return: The body the individual is, or the one an annotated thing stands on;
            ``None`` for anything else.
        """
        if isinstance(individual, HasRootBody):
            return individual.root
        if isinstance(individual, Body):
            return individual
        return None

    @staticmethod
    def _pose_in_world(*, entity: KinematicStructureEntity) -> Pose:
        """
        :param entity: A body or a frame of the world.
        :return: Where its frame is in the world frame and how it is turned.
        """
        global_pose = entity.global_pose
        x, y, z = (float(coordinate) for coordinate in global_pose.position.to_np()[:3])
        quaternion = [float(part) for part in global_pose.quaternion.to_np()]
        return Pose(
            position=Point(x=x, y=y, z=z),
            rotation=Rotation(
                x=quaternion[0], y=quaternion[1], z=quaternion[2], w=quaternion[3]
            ),
        )
