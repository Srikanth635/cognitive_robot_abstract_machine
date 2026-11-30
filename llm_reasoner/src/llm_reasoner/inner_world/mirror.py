"""
The mirror of the believed world in MuJoCo: a copy of the world, ready for physics, that
is always as the believed world is and changes nothing in it, and the hypothetical
worlds set from its state, in which time passes.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.adapters.multi_sim import MujocoConnectionJoints, MujocoSim
from semantic_digital_twin.callbacks.callback import (
    ModelChangeCallback,
    StateChangeCallback,
)
from semantic_digital_twin.pipeline.mesh_decomposition.vhacd import VHACDMeshDecomposer
from semantic_digital_twin.semantic_annotations.semantic_annotations import Container
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom
from semantic_digital_twin.world_description.derivatives import Derivatives
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)
from typing_extensions import Any, Iterator, Self

from llm_reasoner.inner_world.exceptions import MirrorIsStopped
from llm_reasoner.inner_world.physics_readiness import PhysicsReadiness
from llm_reasoner.inner_world.physics_settings import MujocoPhysicsSettings


# %% copies in MuJoCo
class PhysicsStateStart(IntEnum):
    """
    Where a part of a MuJoCo simulation's integration state starts.
    """

    JOINT_POSITIONS = 1
    """
    The positions of the joints, after the simulated time.
    """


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


@dataclass(kw_only=True)
class SimulatedCopy:
    """
    A copy of a world, ready for physics and at rest, and its MuJoCo model. Each
    entity of the copy has the id of the entity of the original it stands for.
    """

    original: World
    """
    The world copied.
    """

    world: World
    """
    The copy.
    """

    simulation: MujocoSim
    """
    The copy in MuJoCo.
    """

    physics_settings: MujocoPhysicsSettings
    """
    How MuJoCo steps the copy.
    """

    @classmethod
    def from_world(
        cls, *, original: World, physics_settings: MujocoPhysicsSettings
    ) -> Self:
        """
        :param original: The world to copy.
        :param physics_settings: How MuJoCo is to step the copy.
        :return: The world as it is now, copied, made ready and put into MuJoCo.
        """
        world = deepcopy(original)
        cls._make_ready(world=world)
        state = world.state
        for derivative in set(Derivatives) - {Derivatives.position}:
            state.set_derivative(derivative, np.zeros(len(state)))
        return cls(
            original=original,
            world=world,
            simulation=physics_settings.create_simulation(world=world),
            physics_settings=physics_settings,
        )

    @staticmethod
    def _make_ready(*, world: World) -> None:
        """
        Make the world of a copy ready for physics.
        """
        PhysicsReadiness(world=world).make_ready()

    def stop(self) -> None:
        """
        Simulate the copy no longer.
        """
        self.simulation.stop_simulation()


# %% hypothetical worlds
@dataclass(kw_only=True)
class HypotheticalWorld(SimulatedCopy):
    """
    A copy of the mirror whose physics is stepped forward, put into the mirror's state
    each time it is used.
    """

    _model_version: int = field(init=False)
    """
    The version of the model of the copy's world when it was built.
    """

    def __post_init__(self) -> None:
        """
        Start the physics, which advances only when stepped.
        """
        self.simulation.start_stepped_simulation()
        self._model_version = self.world.get_world_model_manager().version

    def has_changed_model(self) -> bool:
        """
        :return: Whether anything was added to the copy's world, taken out of it or
            attached elsewhere, which putting it into a state does not undo.
        """
        return self.world.get_world_model_manager().version != self._model_version


# %% one model of the believed world
@dataclass(kw_only=True)
class MirroredModel(SimulatedCopy):
    """
    A copy of the believed world in which no time passes, valid as long as the model of
    the believed world stays as it was when the copy was built.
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

    _unused_worlds: list[HypotheticalWorld] = field(default_factory=list, init=False)
    """
    The hypothetical worlds built for this model that are not in use.
    """

    def __post_init__(self) -> None:
        """
        Find what of the copy follows what of the believed world.
        """
        free_in_belief = [
            MirroredEntity(
                believed=connection.child,
                copied=self.world.get_kinematic_structure_entity_by_id(
                    connection.child.id
                ),
            )
            for connection in self.original.get_connections_by_type(Connection6DoF)
        ]
        free_connections = self.world.get_connections_by_type(Connection6DoF)
        own_degrees_of_freedom = {
            degree_of_freedom
            for connection in free_connections
            for degree_of_freedom in connection.dofs
        }
        self.shared_degrees_of_freedom = [
            degree_of_freedom
            for degree_of_freedom in self.world.degrees_of_freedom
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

    @staticmethod
    def _make_ready(*, world: World) -> None:
        """
        :meth:`SimulatedCopy._make_ready`, and every container made to collide as
        convex parts of its mesh, so that its opening stays free: MuJoCo takes each mesh
        as its convex hull.
        """
        SimulatedCopy._make_ready(world=world)
        decomposer = VHACDMeshDecomposer()
        with world.modify_world():
            for container in world.get_semantic_annotations_by_type(Container):
                decomposer.apply_to_body(container.root)

    def stop(self) -> None:
        """
        :meth:`SimulatedCopy.stop`, for the hypothetical worlds not in use as well.
        """
        super().stop()
        for hypothetical in self._unused_worlds:
            hypothetical.stop()
        self._unused_worlds.clear()

    def take_hypothetical_world(self) -> HypotheticalWorld:
        """
        :return: A hypothetical world not in use, in the state of this copy and at rest.
        """
        self.put_model_in_state()
        hypothetical = (
            self._unused_worlds.pop()
            if self._unused_worlds
            else HypotheticalWorld.from_world(
                original=self.world, physics_settings=self.physics_settings
            )
        )
        hypothetical.simulation.restore_snapshot(
            snapshot=self.simulation.take_snapshot()
        )
        return hypothetical

    def return_hypothetical_world(self, *, hypothetical: HypotheticalWorld) -> None:
        """
        Keep a hypothetical world for the next use, unless its model was changed.

        :param hypothetical: The hypothetical world, taken from this copy.
        """
        if hypothetical.has_changed_model():
            hypothetical.stop()
            return
        self._unused_worlds.append(hypothetical)

    def is_able_to_follow(self) -> bool:
        """
        :return: Whether the copy can be put into the state the believed world is in:
            nothing the copy holds in place has moved there.
        """
        return all(entity.is_where_believed() for entity in self.fixed_entities)

    def follow_state(self) -> None:
        """
        Put the world of the copy into the state the believed world is in.
        """
        believed_state = self.original.state
        positions = self.world.state.positions.copy()
        positions[self.world.state.column_indices(self.shared_degrees_of_freedom)] = (
            believed_state.positions[
                believed_state.column_indices(self.shared_degrees_of_freedom)
            ]
        )
        with self.world.batch_state_changes():
            if not np.array_equal(positions, self.world.state.positions):
                self.world.state.set_derivative(Derivatives.position, positions)
                self.world.notify_state_change()
            for entity in self.free_entities:
                if not entity.is_where_believed():
                    entity.move_where_believed()

    def put_model_in_state(self) -> None:
        """
        Put the MuJoCo model, and what its servos are commanded to, into the state the
        world of the copy is in.
        """
        joint_positions = self.joint_positions()
        self.simulation.synchronizer.command_actuators_from_world_state()
        snapshot = self.simulation.take_snapshot()
        start = PhysicsStateStart.JOINT_POSITIONS
        snapshot.physics_state[start : start + len(joint_positions)] = joint_positions
        self.simulation.restore_snapshot(snapshot=snapshot)

    def joint_positions(self) -> list[float]:
        """
        :return: The positions of the model's joints in the state the world of the copy
            is in, in the order of the model.
        """
        return [
            position
            for body in self.world.bodies_topologically_sorted
            if body.parent_connection is not None
            for position in MujocoConnectionJoints.of(
                body.parent_connection,
                self.world,
                self.simulation.synchronizer.element_names,
            ).home_joint_positions()
        ]


# %% following the believed world
@dataclass(eq=False, kw_only=True)
class BelievedWorldFollower(ModelChangeCallback, StateChangeCallback):
    """
    Tells a mirror of every change of the believed world.
    """

    mirror: PhysicsMirror
    """
    The mirror told.
    """

    def on_model_change(self, **kwargs: Any) -> None:
        self.mirror.follow_model_change()

    def on_state_change(self, **kwargs: Any) -> None:
        self.mirror.follow_state_change()


@dataclass(kw_only=True)
class PhysicsMirror:
    """
    The believed world mirrored in MuJoCo: each change of its state is made in the
    mirror, and a change of its model builds the mirror anew when it is next looked at.

    Nothing done in the mirror changes the believed world, and no time passes in it.
    """

    believed_world: World
    """
    The world mirrored, given from outside.
    """

    physics_settings: MujocoPhysicsSettings = field(
        default_factory=MujocoPhysicsSettings
    )
    """
    How MuJoCo steps the mirror and its hypothetical worlds.
    """

    _model: MirroredModel | None = field(init=False, default=None, repr=False)
    """
    The copy of the believed world, ``None`` when it has to be built when it is next
    looked at.
    """

    _is_stopped: bool = field(init=False, default=False)
    """
    Whether the mirror was stopped.
    """

    _follower: BelievedWorldFollower = field(init=False, repr=False)
    """
    Tells the mirror what changes.
    """

    def __post_init__(self) -> None:
        """
        Start following the believed world.
        """
        self._follower = BelievedWorldFollower(_world=self.believed_world, mirror=self)

    @property
    def world(self) -> World:
        """
        The copy of the believed world in the mirror, the same until the model of the
        believed world changes.
        """
        return self._current_model().world

    @property
    def simulation(self) -> MujocoSim:
        """
        The mirror in MuJoCo, as the believed world is now.

        :raises MirrorIsStopped: If the mirror was stopped.
        """
        self._require_running()
        model = self._current_model()
        model.put_model_in_state()
        return model.simulation

    def build_copy(self) -> None:
        """
        Build the copy of the believed world now, unless it is built.

        :raises MirrorIsStopped: If the mirror was stopped.
        """
        self._require_running()
        self._current_model()

    @contextmanager
    def hypothetical_world(self) -> Iterator[HypotheticalWorld]:
        """
        :return: A world in the mirror's state and at rest, to simulate forward. What
            happens in it is left behind when the context ends.
        :raises MirrorIsStopped: If the mirror was stopped.
        """
        self._require_running()
        model = self._current_model()
        hypothetical = model.take_hypothetical_world()
        with ExitStack() as release:
            release.callback(
                self._release_hypothetical_world, model=model, hypothetical=hypothetical
            )
            yield hypothetical

    def follow_model_change(self) -> None:
        """
        Have the mirror built anew when it is next looked at.
        """
        if self._model is None:
            return
        self._model.stop()
        self._model = None

    def follow_state_change(self) -> None:
        """
        Make the mirror's world as the believed world is.
        """
        if self._model is None:
            return
        if not self._model.is_able_to_follow():
            self.follow_model_change()
            return
        self._model.follow_state()

    def stop(self) -> None:
        """
        Leave the mirror as the believed world is now, whatever changes there from now
        on.
        """
        model = self._current_model()
        self._follower.stop()
        self._is_stopped = True
        model.stop()

    def _release_hypothetical_world(
        self, *, model: MirroredModel, hypothetical: HypotheticalWorld
    ) -> None:
        """
        Keep a hypothetical world whose use ended for the next use, unless the model it
        was taken from is no longer the mirror's or the mirror was stopped.
        """
        if model is self._model and not self._is_stopped:
            model.return_hypothetical_world(hypothetical=hypothetical)
            return
        hypothetical.stop()

    def _require_running(self) -> None:
        """
        :raises MirrorIsStopped: If the mirror was stopped.
        """
        if self._is_stopped:
            raise MirrorIsStopped()

    def _current_model(self) -> MirroredModel:
        """
        :return: The copy of the believed world, built when there is none.
        """
        if self._model is None:
            self._model = MirroredModel.from_world(
                original=self.believed_world, physics_settings=self.physics_settings
            )
        return self._model
