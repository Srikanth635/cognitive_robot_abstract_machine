"""
Making a world ready to be simulated under physics: what a world built for planning may
leave open, and supplying it.
"""

from __future__ import annotations

from dataclasses import dataclass

from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)

# %% readiness


@dataclass(kw_only=True)
class PhysicsReadiness:
    """
    What a world needs before physics moves it: its structures held in place, its free
    objects at its root, and the base of every robot driven by servos.
    """

    world: World
    """
    The world to make ready, which is changed.
    """

    def make_ready(self) -> None:
        """
        Fix every loose structure where it is, attach every free object to the root and
        drive the base of every robot.
        """
        self.fix_loose_structures()
        self.attach_free_objects_to_root()
        self.drive_robot_bases()

    def loose_structures(self) -> list[Connection6DoF]:
        """
        :return: The connections free to move that attach more than one body: a room or
            a robot's odometry, which physics would let fall, where a single body is an
            object lying free.
        """
        return [
            connection
            for connection in self.world.connections
            if isinstance(connection, Connection6DoF)
            and len(
                self.world.get_kinematic_structure_entities_of_branch(connection.child)
            )
            > 1
        ]

    def fix_loose_structures(self) -> None:
        """
        Replace every connection of :meth:`loose_structures` by a fixed one that holds
        its child where it is.
        """
        loose = self.loose_structures()
        with self.world.modify_world():
            for connection in loose:
                parent_T_child = connection.origin
                self.world.remove_connection(connection)
                self.world.add_connection(
                    FixedConnection(
                        parent=connection.parent,
                        child=connection.child,
                        parent_T_connection_expression=parent_T_child,
                    )
                )

    def attach_free_objects_to_root(self) -> None:
        """
        Attach every object that moves freely below another body to the root, where it
        is: a simulation lets only the bodies at its root move freely.
        """
        free = [
            connection
            for connection in self.world.connections
            if isinstance(connection, Connection6DoF)
            and connection.parent is not self.world.root
        ]
        for connection in free:
            root_T_child = connection.child.global_transform
            with self.world.modify_world():
                self.world.remove_connection(connection)
                at_root = Connection6DoF.create_with_dofs(
                    world=self.world, parent=self.world.root, child=connection.child
                )
                self.world.add_connection(at_root)
            at_root.origin = root_T_child

    def drive_robot_bases(self) -> None:
        """
        Declare the servos of every robot's drive that no servo drives yet.
        """
        with self.world.modify_world():
            for robot in self.world.get_semantic_annotations_by_type(AbstractRobot):
                if robot.drive is not None:
                    robot.mobile_base.declare_drive_servos(robot.drive)
