"""
A liquid in a hypothetical world under Isaac Sim: PhysX fluid particles written into its
scene before the scene is loaded, and read back while the world is simulated.

It can be imported only once Isaac Sim runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from pathlib import Path

import numpy as np
import omni.usd
from omni.physx.scripts import particleUtils, physicsUtils
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, Vt
from semantic_digital_twin.adapters.usd.stage import UsdCustomDataKey, UsdStagePath
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.semantic_annotations import Container
from semantic_digital_twin.world import World

from llm_reasoner.inner_world.liquid import (
    ContainerGeometry,
    LiquidFilling,
    LiquidSample,
)


# %% names on the stage
class LiquidStagePath(StrEnum):
    """
    The paths of the prims a liquid is written as.
    """

    SYSTEM = f"{UsdStagePath.WORLD}/particleSystem"
    """
    The particle system the particles belong to.
    """

    MATERIAL = f"{UsdStagePath.WORLD}/particleMaterial"
    """
    The material giving the particles a liquid's behaviour.
    """

    PARTICLES = f"{UsdStagePath.WORLD}/particles"
    """
    The particles.
    """


# %% the liquid
@dataclass(kw_only=True)
class IsaacLiquid:
    """
    The liquid filling a container of a world, as PhysX fluid particles; particles that
    reach the floor are held still below it, where they cost the simulation nothing.
    """

    world: World
    """
    The world the scene is written from and read back into.
    """

    filling: LiquidFilling
    """
    The container and how full of which liquid.
    """

    passes_through_end_effectors: bool = True
    """
    Whether the particles touch nothing of a robot's end effectors, whose fingers would
    otherwise squeeze them out through the walls of a container they hold.
    """

    floor_height: float = 0.03
    """
    The height, in metres, below which a particle counts as having reached the floor.
    """

    parking_depth: float = 0.3
    """
    How far below the floor, in metres, particles that reached it are held.
    """

    parking_pitch: float = 2.5
    """
    How far apart particles held below the floor are, in particle spacings.
    """

    parking_row_length: int = 100
    """
    How many particles held below the floor stand in one row, and rows in one layer.
    """

    _parked: np.ndarray = field(init=False)
    """
    Which particles reached the floor.
    """

    def __post_init__(self) -> None:
        self._parked = np.zeros(len(self.start_positions), dtype=bool)

    @cached_property
    def start_positions(self) -> np.ndarray:
        """
        Where the particles start, in the frame of the world's root, one row each.
        """
        container = self.world.get_kinematic_structure_entity_by_id(
            self.filling.container_id
        )
        in_container = ContainerGeometry(body=container).fill_positions(
            fill_share=self.filling.fill_share, liquid=self.filling.liquid
        )
        world_T_container = container.global_pose.to_np()
        return in_container @ world_T_container[:3, :3].T + world_T_container[:3, 3]

    @cached_property
    def containers(self) -> list[ContainerGeometry]:
        """
        The containers of the world, which the particles are counted in.
        """
        return [
            ContainerGeometry(body=container.root)
            for container in self.world.get_semantic_annotations_by_type(Container)
        ]

    # %% the scene, before it is loaded
    def write_to_scene(self, *, scene_file: Path) -> None:
        """
        Add the liquid to the file of a scene written from :attr:`world`, whose
        physics is solved with at most the liquid's position iterations.

        :param scene_file: The file, not loaded in Isaac Sim yet.

        .. note:: PhysX simulates particles only on the graphics card.
        """
        stage = Usd.Stage.Open(str(scene_file))
        # A process that had this file open before still holds what it read then.
        stage.Reload()
        [scene] = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
        PhysxSchema.PhysxSceneAPI.Apply(
            scene
        ).CreateMaxPositionIterationCountAttr().Set(
            self.filling.liquid.solver_position_iterations
        )
        self._add_particles(stage=stage, scene=scene)
        if self.passes_through_end_effectors:
            self._keep_away_from_end_effectors(stage=stage)
        stage.GetRootLayer().Save()

    def _add_particles(self, *, stage: Usd.Stage, scene: Usd.Prim) -> None:
        """
        Add the liquid's particle system, its material and its particles where they
        start.
        """
        liquid = self.filling.liquid
        particleUtils.add_physx_particle_system(
            stage,
            LiquidStagePath.SYSTEM.value,
            simulation_owner=scene.GetPath(),
            contact_offset=liquid.wall_clearance,
            rest_offset=liquid.solid_rest_offset,
            particle_contact_offset=liquid.particle_contact_offset,
            solid_rest_offset=liquid.solid_rest_offset,
            fluid_rest_offset=liquid.fluid_rest_offset,
            solver_position_iterations=liquid.solver_position_iterations,
        )
        particleUtils.add_pbd_particle_material(
            stage,
            LiquidStagePath.MATERIAL.value,
            cohesion=liquid.cohesion,
            damping=0.0,
            friction=liquid.friction,
            surface_tension=liquid.surface_tension,
            viscosity=liquid.viscosity,
            vorticity_confinement=0.0,
        )
        physicsUtils.add_physics_material_to_prim(
            stage,
            stage.GetPrimAtPath(LiquidStagePath.SYSTEM.value),
            LiquidStagePath.MATERIAL.value,
        )
        count = len(self.start_positions)
        particleUtils.add_physx_particleset_points(
            stage,
            LiquidStagePath.PARTICLES.value,
            [Gf.Vec3f(*position) for position in self.start_positions.tolist()],
            [Gf.Vec3f(0.0, 0.0, 0.0)] * count,
            [2 * liquid.fluid_rest_offset] * count,
            LiquidStagePath.SYSTEM.value,
            self_collision=True,
            fluid=True,
            particle_group=0,
            particle_mass=0.0,
            density=liquid.density,
        )

    def _keep_away_from_end_effectors(self, *, stage: Usd.Stage) -> None:
        """
        Let the particles pass through the bodies of every robot's end effectors, whose
        fingers would otherwise squeeze them out through a held container's walls.
        """
        end_effector_ids = {
            str(body.id)
            for robot in self.world.get_semantic_annotations_by_type(AbstractRobot)
            for end_effector in robot.all_end_effectors
            for body in self.world.get_kinematic_structure_entities_of_branch(
                end_effector.root
            )
        }
        untouched = UsdPhysics.FilteredPairsAPI.Apply(
            stage.GetPrimAtPath(LiquidStagePath.SYSTEM.value)
        ).CreateFilteredPairsRel()
        for prim in stage.Traverse():
            if prim.GetCustomDataByKey(
                UsdCustomDataKey.ID.value
            ) in end_effector_ids and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                untouched.AddTarget(prim.GetPath())

    # %% while the world is simulated
    def sample(self, *, time: float) -> LiquidSample:
        """
        Park the particles that reached the floor, then count the particles.

        :param time: The second of the run it is.
        :return: How many particles each container holds now, and how many none does.
        """
        self._park_particles_that_reached_the_floor()
        points = self._particle_positions()
        held = np.zeros(len(points), dtype=bool)
        counts = {}
        for container in self.containers:
            in_container = container.holds(points_in_world=points) & ~held
            counts[container.body.id] = int(np.count_nonzero(in_container))
            held |= in_container
        return LiquidSample(
            time=time,
            particles_in_containers=counts,
            spilled_particles=int(np.count_nonzero(~held)),
        )

    def _particles_on_stage(self) -> UsdGeom.Points:
        """
        :return: The prim the stage Isaac Sim has open has the particles as.

        .. note:: The simulation has to write the particles to the stage.
        """
        stage = omni.usd.get_context().get_stage()
        return UsdGeom.Points(stage.GetPrimAtPath(LiquidStagePath.PARTICLES.value))

    def _particle_positions(self) -> np.ndarray:
        """
        :return: Where the stage has the particles in the frame of the world's root, one
            row each.
        """
        return np.array(self._particles_on_stage().GetPointsAttr().Get(), dtype=float)

    def _park_particles_that_reached_the_floor(self) -> None:
        """
        Hold every particle that is, or once was, below :attr:`floor_height` still at a
        spot of its own below the floor.
        """
        points = self._particle_positions()
        self._parked |= points[:, 2] < self.floor_height
        if not self._parked.any():
            return
        particles = self._particles_on_stage()
        points[self._parked] = self._parking_spots()[self._parked]
        velocities = np.array(particles.GetVelocitiesAttr().Get(), dtype=np.float32)
        velocities[self._parked] = 0.0
        particles.GetPointsAttr().Set(
            Vt.Vec3fArray.FromNumpy(points.astype(np.float32))
        )
        particles.GetVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(velocities))

    def _parking_spots(self) -> np.ndarray:
        """
        :return: A spot of its own for every particle below the floor under where the
            liquid started, further apart than particles interact, one row each.
        """
        number = np.arange(len(self.start_positions))
        pitch = self.parking_pitch * self.filling.liquid.particle_spacing
        row = self.parking_row_length
        under = self.start_positions.mean(axis=0)
        return np.column_stack(
            [
                under[0] + (number % row - row // 2) * pitch,
                under[1] + (number // row % row - row // 2) * pitch,
                -self.parking_depth - (number // row**2) * pitch,
            ]
        )
