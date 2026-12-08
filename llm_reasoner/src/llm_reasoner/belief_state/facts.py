"""
The physical facts a semantic digital twin world holds about its bodies: their surface,
their pose, their mass and the gripper holding them.
"""

from __future__ import annotations

from dataclasses import dataclass

from semantic_digital_twin.robots.robot_parts import EndEffector
from semantic_digital_twin.semantic_annotations.mixins import (
    HasRootBody,
    HasRootKinematicStructureEntity,
)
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
    pose, the mass its inertial properties state, and the tool frame of the gripper it
    is mounted under.

    An annotated thing has the facts of its root body.
    """

    world: World
    """
    The world whose bodies the facts are about.
    """

    @property
    def methods(self) -> PhysicalFactMethods:
        return PhysicalFactMethods(
            shape="the combined visual mesh of the body standing for it in the belief "
            "state",
            pose="the global pose of the body or the marked place standing for it in "
            "the belief state",
            mass="the mass the inertial properties of the body standing for it state",
            held_at="the tool frame of the gripper the body standing for it is "
            "mounted under",
        )

    def shape(self, *, individual: Any) -> Shape | None:
        body = self.root_body(individual=individual)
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
        entity = self.root_entity(individual=individual)
        if entity is None:
            return None
        return self._pose_in_world(entity=entity)

    def mass(self, *, individual: Any) -> float | None:
        body = self.root_body(individual=individual)
        if body is None or body.inertial is None:
            return None
        return body.inertial.mass

    def holding_pose(self, *, individual: Any) -> Pose | None:
        body = self.root_body(individual=individual)
        if body is None or body is self.world.root or not body.has_collision():
            return None
        mounted_under = body.parent_kinematic_structure_entity
        holding = [
            gripper
            for gripper in self.world.get_semantic_annotations_by_type(EndEffector)
            if gripper.tool_frame == mounted_under
        ]
        if not holding:
            return None
        return self._pose_in_world(entity=holding[0].tool_frame)

    @staticmethod
    def root_body(*, individual: Any) -> Body | None:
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
    def root_entity(*, individual: Any) -> KinematicStructureEntity | None:
        """
        :param individual: An individual of the world.
        :return: The body or the marked place the individual is, or the one an
            annotated thing stands on; ``None`` for anything else.
        """
        if isinstance(individual, HasRootKinematicStructureEntity):
            return individual.root
        if isinstance(individual, KinematicStructureEntity):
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
