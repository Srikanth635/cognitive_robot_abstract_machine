"""
Making a world ready to be simulated under physics: what a world built for planning may
leave open, and supplying it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import IntFlag

from semantic_digital_twin.adapters.multi_sim import ContactCategories, MujocoGeom
from semantic_digital_twin.pipeline.mesh_decomposition.base import MeshDecomposer
from semantic_digital_twin.robots.robot_part_mixins import HasTwoFingers
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Container,
    Floor,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connection_properties import (
    JointDynamics,
)
from semantic_digital_twin.world_description.connections import (
    ActiveConnection1DOF,
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.contact import ContactParameters
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
)

from llm_reasoner.inner_world.remembered_convex_parts import (
    RememberingVHACDMeshDecomposer,
)
from llm_reasoner.world_source.evenly_filled_solid import EvenlyFilledSolid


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


# %% the friction of surfaces
@dataclass(frozen=True, kw_only=True)
class BodiesOfOneFriction:
    """
    Bodies whose collision shapes are given one sliding friction where they state none.
    """

    bodies: list[Body]
    """
    The bodies.
    """

    sliding_friction: float
    """
    The friction their shapes stating no contact parameters are given.
    """


@dataclass(frozen=True, kw_only=True)
class SurfaceFriction:
    """
    The sliding friction a collision shape has when physics moves its world.
    """

    sliding: float
    """
    The sliding friction of the shape.
    """

    stated_by_the_world: bool
    """
    Whether the shape states the friction itself; otherwise it is given the friction
    of bodies of its sort.
    """


# %% readiness


@dataclass(kw_only=True)
class PhysicsReadiness:
    """
    What a world needs before physics moves it: its structures held in place, its free
    objects at its root and weighed, the base of every robot driven by servos, the
    joints of robots no servo drives held by friction, its containers and the drawers
    objects lie in hollow, and its fingers, free objects and structures stating friction.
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

    container_decomposer: MeshDecomposer = field(
        default_factory=RememberingVHACDMeshDecomposer
    )
    """
    Splits the mesh of a container into the convex parts the container collides as.
    """

    free_object_density: float = 1000.0
    """
    The density, in kilograms per cubic metre, of an object lying free that states no
    inertial: that of water.
    """

    unservoed_robot_joint_dry_friction: float = 1.0
    """
    The force or torque, in newtons or newton metres, up to which a joint of a robot
    that no servo drives and that declares no dry friction stays where it is.
    """

    finger_sliding_friction: float = 1.0
    """
    The sliding friction of a finger of a two-finger gripper that states no contact
    parameters.
    """

    free_object_sliding_friction: float = field(
        default_factory=lambda: (
            ContactParameters.create_for_grasped_object().friction.sliding
        )
    )
    """
    The sliding friction of an object lying free that states no contact parameters:
    that of an object a gripper holds by friction.
    """

    structure_sliding_friction: float = 0.5
    """
    The sliding friction of a part of a structure, such as a counter, that states no
    contact parameters.
    """

    def make_ready(self) -> None:
        """
        Fix loose structures, split what holds free objects, attach them to the root,
        drive robot bases, hold unservoed robot joints, split containers, weigh free
        objects, state friction, give floors their surfaces, keep structures from
        colliding with themselves and have their joints resist motion.
        """
        self.fix_loose_structures()
        self.split_moved_holders_of_free_objects()
        self.attach_free_objects_to_root()
        self.drive_robot_bases()
        self.hold_unservoed_robot_joints()
        self.split_containers()
        self.weigh_free_objects()
        self.state_surface_friction()
        self.give_floors_their_surfaces()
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

    def moved_holders_of_free_objects(self) -> list[Body]:
        """
        :return: The bodies a joint moves that an object hangs free below, such as a
            drawer cutlery lies in, each once.
        """
        return list(
            dict.fromkeys(
                connection.parent
                for connection in self.world.connections
                if isinstance(connection, Connection6DoF)
                and isinstance(connection.parent, Body)
                and isinstance(
                    connection.parent.parent_connection, ActiveConnection1DOF
                )
            )
        )

    def split_moved_holders_of_free_objects(self) -> None:
        """
        Have every body of :meth:`moved_holders_of_free_objects` collide as convex parts
        of its mesh, so that what lies in it stays in it: a simulator takes the mesh of
        a moving body as its convex hull.
        """
        self._split_into_convex_parts(bodies=self.moved_holders_of_free_objects())

    def _split_into_convex_parts(self, *, bodies: list[Body]) -> None:
        """
        :param bodies: The bodies to collide as convex parts of their meshes from now on.
        """
        if not bodies:
            return
        with self.world.modify_world():
            for body in bodies:
                self.container_decomposer.apply_to_body(body)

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

    def split_containers(self) -> None:
        """
        Have every container collide as convex parts of its mesh, so that its opening
        stays free: a simulator takes the mesh of a moving body as its convex hull.
        """
        self._split_into_convex_parts(
            bodies=[
                container.root
                for container in self.world.get_semantic_annotations_by_type(Container)
            ]
        )

    def free_objects(self) -> list[Body]:
        """
        :return: The objects lying free: each a single body free to move, where a
            connection free to move that attaches more than one body is a structure.
        """
        return [
            connection.child
            for connection in self.world.get_connections_by_type(Connection6DoF)
            if len(
                self.world.get_kinematic_structure_entities_of_branch(connection.child)
            )
            == 1
        ]

    def weigh_free_objects(self) -> None:
        """
        Give every object of :meth:`free_objects` that states no inertial the mass, the
        centre of mass and the inertia of a solid of :attr:`free_object_density` filling
        its collision shapes; an object without collision shapes fills nothing and is
        left as it is.
        """
        for body in self.free_objects():
            if body.inertial is not None or not body.collision.shapes:
                continue
            body.inertial = EvenlyFilledSolid(body=body).compute_inertial_from_density(
                density=self.free_object_density
            )

    def finger_bodies(self) -> list[Body]:
        """
        :return: The bodies of the fingers of every gripper with two fingers.
        """
        return [
            body
            for gripper in self.world.get_semantic_annotations_by_type(HasTwoFingers)
            for finger in gripper.fingers
            for body in finger.bodies
        ]

    def state_surface_friction(self) -> None:
        """
        Have the collision shapes of :meth:`finger_bodies`, :meth:`free_objects` and
        :meth:`structure_parts` state :attr:`finger_sliding_friction`,
        :attr:`free_object_sliding_friction` and :attr:`structure_sliding_friction`; a
        shape stating contact parameters of its own keeps them.
        """
        for given in self.frictions_given_to_bodies():
            self._state_sliding_friction(
                bodies=given.bodies, sliding_friction=given.sliding_friction
            )

    def frictions_given_to_bodies(self) -> list[BodiesOfOneFriction]:
        """
        :return: The fingers, the free objects and the parts of structures of the
            world, each sort with the friction its shapes stating none are given.
        """
        return [
            BodiesOfOneFriction(
                bodies=self.finger_bodies(),
                sliding_friction=self.finger_sliding_friction,
            ),
            BodiesOfOneFriction(
                bodies=self.free_objects(),
                sliding_friction=self.free_object_sliding_friction,
            ),
            BodiesOfOneFriction(
                bodies=self.structure_parts(),
                sliding_friction=self.structure_sliding_friction,
            ),
        ]

    def surface_frictions(self, *, bodies: list[Body]) -> list[SurfaceFriction]:
        """
        :param bodies: Bodies of the world.
        :return: The friction each of their collision shapes has once the world is
            made ready, without changing the world; a shape that states none and
            belongs to no sort of :meth:`frictions_given_to_bodies` is left out.
        """
        given_frictions = self.frictions_given_to_bodies()
        frictions: list[SurfaceFriction] = []
        for body in bodies:
            given = [
                each.sliding_friction for each in given_frictions if body in each.bodies
            ]
            for shape in body.collision.shapes:
                stated = shape.get_simulator_property_of_type(ContactParameters)
                if stated is not None:
                    frictions.append(
                        SurfaceFriction(
                            sliding=stated.friction.sliding, stated_by_the_world=True
                        )
                    )
                elif given:
                    frictions.append(
                        SurfaceFriction(sliding=given[0], stated_by_the_world=False)
                    )
        return frictions

    @staticmethod
    def _state_sliding_friction(*, bodies: list[Body], sliding_friction: float) -> None:
        """
        :param bodies: The bodies whose collision shapes are to state a friction.
        :param sliding_friction: The friction the shapes stating no contact parameters
            are to state.
        """
        shapes = [shape for body in bodies for shape in body.collision.shapes]
        for shape in shapes:
            if shape.get_simulator_property_of_type(ContactParameters) is None:
                shape.add_simulator_property(
                    ContactParameters.create_for_surface(
                        sliding_friction=sliding_friction
                    )
                )

    def give_floors_their_surfaces(self) -> None:
        """
        Give every floor that has no supporting surface the one its mesh offers, so that
        driving on it, which plans through the free space above that surface, leaves the
        world's structure as it is once physics moves the world.
        """
        floors = [
            floor
            for floor in self.world.get_semantic_annotations_by_type(Floor)
            if floor.supporting_surface is None
        ]
        with self.world.modify_world():
            for floor in floors:
                floor.calculate_supporting_surface()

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

    def unservoed_robot_joints(self) -> list[ActiveConnection1DOF]:
        """
        :return: The joints of robots whose degree of freedom no servo drives, such as
            the passive parts of a gripper's mechanism or the wheels below a base that
            is driven as a whole.
        """
        servoed = {
            degree_of_freedom.id
            for servo in self.world.actuators
            for degree_of_freedom in servo.dofs
        }
        robot_bodies = self.world.robot_body_to_robot_mapping.keys()
        return [
            connection
            for connection in self.world.connections
            if isinstance(connection, ActiveConnection1DOF)
            and connection.child in robot_bodies
            and connection.raw_dof.id not in servoed
        ]

    def hold_unservoed_robot_joints(self) -> None:
        """
        Give every joint of :meth:`unservoed_robot_joints` that declares no dry friction
        of its own the :attr:`unservoed_robot_joint_dry_friction`, keeping the rest of
        its dynamics.
        """
        for connection in self.unservoed_robot_joints():
            if connection.dynamics.dry_friction == JointDynamics().dry_friction:
                connection.dynamics = replace(
                    connection.dynamics,
                    dry_friction=self.unservoed_robot_joint_dry_friction,
                )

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
