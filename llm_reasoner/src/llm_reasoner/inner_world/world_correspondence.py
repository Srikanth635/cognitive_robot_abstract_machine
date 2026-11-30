"""
What of a copy of the believed world stands for what of the believed world, so that the
copy can be put into the state the believed world is in.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom
from semantic_digital_twin.world_description.derivatives import Derivatives
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)


# %% an entity and its copy
@dataclass(frozen=True, kw_only=True)
class MirroredEntity:
    """
    An entity of the believed world and the one standing for it in the copy.
    """

    believed: KinematicStructureEntity
    """
    The entity of the believed world.
    """

    copied: KinematicStructureEntity
    """
    The entity of the copy.
    """

    def is_where_believed(self) -> bool:
        """
        :return: Whether the copied entity is where the believed one is.
        """
        return np.allclose(
            self.believed.global_transform.to_np(),
            self.copied.global_transform.to_np(),
        )

    def move_where_believed(self) -> None:
        """
        Move the copied entity, which is free to move, to where the believed one is.
        """
        connection = self.copied.parent_connection
        connection.origin = HomogeneousTransformationMatrix(
            data=self.believed.global_transform.to_np(),
            reference_frame=connection.parent,
        )


# %% a world and its copy
@dataclass(kw_only=True)
class WorldCorrespondence:
    """
    A believed world and a copy of it, made ready for physics, whose entities have the
    ids of the entities they stand for.
    """

    believed_world: World
    """
    The world the copy stands for.
    """

    copied_world: World
    """
    The copy.
    """

    shared_degrees_of_freedom: list[DegreeOfFreedom] = field(init=False)
    """
    The degrees of freedom of the copy whose values are those of the believed world's:

    all but the ones of :attr:`free_entities`, whose connections start elsewhere.
    """

    free_entities: list[MirroredEntity] = field(init=False)
    """
    What moves freely in both worlds.
    """

    fixed_entities: list[MirroredEntity] = field(init=False)
    """
    What moves freely in the believed world and is fixed in the copy.
    """

    def __post_init__(self) -> None:
        """
        Find what of the copy follows what of the believed world.
        """
        free_in_belief = [
            MirroredEntity(
                believed=connection.child,
                copied=self.copied_world.get_kinematic_structure_entity_by_id(
                    connection.child.id
                ),
            )
            for connection in self.believed_world.get_connections_by_type(
                Connection6DoF
            )
        ]
        free_connections = self.copied_world.get_connections_by_type(Connection6DoF)
        own_degrees_of_freedom = {
            degree_of_freedom
            for connection in free_connections
            for degree_of_freedom in connection.dofs
        }
        self.shared_degrees_of_freedom = [
            degree_of_freedom
            for degree_of_freedom in self.copied_world.degrees_of_freedom
            if degree_of_freedom not in own_degrees_of_freedom
        ]
        self.free_entities = [
            entity
            for entity in free_in_belief
            if entity.copied.parent_connection in free_connections
        ]
        self.fixed_entities = [
            entity
            for entity in free_in_belief
            if entity.copied.parent_connection not in free_connections
        ]

    def copy_can_follow_state(self) -> bool:
        """
        :return: Whether the copy can be put into the state the believed world is in:
            nothing the copy holds in place has moved there.
        """
        return all(entity.is_where_believed() for entity in self.fixed_entities)

    def put_copy_in_believed_state(self) -> None:
        """
        Put the copy into the state the believed world is in.
        """
        believed_state = self.believed_world.state
        positions = self.copied_world.state.positions.copy()
        positions[
            self.copied_world.state.column_indices(self.shared_degrees_of_freedom)
        ] = believed_state.positions[
            believed_state.column_indices(self.shared_degrees_of_freedom)
        ]
        with self.copied_world.batch_state_changes():
            if not np.array_equal(positions, self.copied_world.state.positions):
                self.copied_world.state.set_derivative(Derivatives.position, positions)
                self.copied_world.notify_state_change()
            for entity in self.free_entities:
                if not entity.is_where_believed():
                    entity.move_where_believed()
