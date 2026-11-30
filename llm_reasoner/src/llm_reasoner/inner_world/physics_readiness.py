"""
Making a world ready to be simulated under physics: what a world built for planning may
leave open, and supplying it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import IntFlag

from semantic_digital_twin.adapters.multi_sim import ContactCategories, MujocoGeom
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connection_properties import (
    JointDynamics,
)
from semantic_digital_twin.world_description.connections import (
    ActiveConnection1DOF,
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
)


# %% contact categories
class InnerWorldContactCategory(IntFlag):
    """
    The contact categories of MuJoCo the inner world puts geoms into, besides
    :attr:`~semantic_digital_twin.adapters.multi_sim.ContactCategories.DEFAULT`.
    """

    FIXED_STRUCTURE = 2
    """
    A part of what stands fixed in a world, such as a room with its drawers and doors.
    """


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

    structure_joint_dynamics: JointDynamics = field(
        default_factory=lambda: JointDynamics(dry_friction=1.0, damping=0.5)
    )
    """
    The resistance of a joint of a structure, such as a door's hinge, whose world
    declares none, so that nothing it carries moves under its own weight.
    """

    def make_ready(self) -> None:
        """
        Fix every loose structure where it is, attach every free object to the root,
        drive the base of every robot, keep the parts of structures from colliding
        with one another and have the joints of structures resist motion.
        """
        self.fix_loose_structures()
        self.attach_free_objects_to_root()
        self.drive_robot_bases()
        self.keep_structures_from_colliding_with_themselves()
        self.resist_motion_of_structure_joints()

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

    def moving_with_robots_or_free_objects(self) -> set[KinematicStructureEntity]:
        """
        :return: The entities of every robot and of every object free to move, which
            are no part of a structure.
        """
        free = {
            entity
            for connection in self.world.connections
            if isinstance(connection, Connection6DoF)
            for entity in self.world.get_kinematic_structure_entities_of_branch(
                connection.child
            )
        }
        return free | self.world.robot_body_to_robot_mapping.keys()

    def structure_parts(self) -> list[Body]:
        """
        :return: The bodies with collision that stand fixed in the world, moving with no
            robot and with no object free to move, together with their drawers and
            doors.
        """
        excluded = self.moving_with_robots_or_free_objects()
        return [
            body for body in self.world.bodies_with_collision if body not in excluded
        ]

    def structure_joints(self) -> list[ActiveConnection1DOF]:
        """
        :return: The joints that move a part of a structure, such as a drawer, a door or
            a tap handle.
        """
        excluded = self.moving_with_robots_or_free_objects()
        return [
            connection
            for connection in self.world.connections
            if isinstance(connection, ActiveConnection1DOF)
            and connection.child not in excluded
        ]

    def resist_motion_of_structure_joints(self) -> None:
        """
        Give every joint of :meth:`structure_joints` that declares no dynamics of its
        own the :attr:`structure_joint_dynamics`.
        """
        for connection in self.structure_joints():
            if connection.dynamics == JointDynamics():
                connection.dynamics = replace(self.structure_joint_dynamics)

    def keep_structures_from_colliding_with_themselves(self) -> None:
        """
        Have every shape of :meth:`structure_parts` that declares no contact categories
        of its own collide with everything but other parts of structures, whose meshes
        overlap where a drawer or a door sits in what MuJoCo takes as a convex hull.
        """
        for body in self.structure_parts():
            for shape in body.collision:
                if shape.get_simulator_property_of_type(MujocoGeom) is not None:
                    continue
                shape.add_simulator_property(
                    MujocoGeom(
                        contact_type=ContactCategories(
                            InnerWorldContactCategory.FIXED_STRUCTURE
                        ),
                        contact_affinity=ContactCategories.DEFAULT,
                    )
                )
