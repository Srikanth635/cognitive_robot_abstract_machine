"""
A liquid in a container of a hypothetical world: what it is, where its particles start
in the container, and where it was while an action ran.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property
from uuid import UUID

import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from semantic_digital_twin.world_description.world_entity import Body


# %% the liquid
@dataclass(frozen=True, kw_only=True)
class Liquid:
    """
    A liquid simulated as PhysX fluid particles, with the offsets PhysX keeps between
    particles and solids following PhysX's own fluid demonstrations.
    """

    particle_spacing: float = 0.003
    """
    The distance, in metres, between neighbouring particles at rest.
    """

    viscosity: float = 0.0000017
    """
    The viscosity of PhysX's particle material.
    """

    cohesion: float = 0.01
    """
    The cohesion of PhysX's particle material.
    """

    surface_tension: float = 0.0074
    """
    The surface tension of PhysX's particle material.
    """

    friction: float = 0.1
    """
    The friction between the particles and solids.
    """

    density: float = 1000.0
    """
    The density, in kilograms per cubic metre.
    """

    step_size: float = 1 / 600
    """
    How many seconds one physics step simulates while the liquid is in the world.
    """

    solver_position_iterations: int = 16
    """
    The most position iterations PhysX solves the particles and every articulation
    with in one step.
    """

    rest_share: float = 0.99
    """
    The share of the contact offset a particle keeps from a solid at rest.
    """

    fluid_share: float = 0.6
    """
    The share of the solid rest offset fluid particles keep from each other at rest.
    """

    @property
    def particle_contact_offset(self) -> float:
        """
        The distance, in metres, at which particles start to interact.
        """
        return self.particle_spacing / (2 * self.rest_share * self.fluid_share)

    @property
    def solid_rest_offset(self) -> float:
        """
        The distance, in metres, particles keep from a solid's surface.
        """
        return self.rest_share * self.particle_contact_offset

    @property
    def fluid_rest_offset(self) -> float:
        """
        Half the distance, in metres, fluid particles keep from each other.
        """
        return self.fluid_share * self.solid_rest_offset

    @property
    def wall_clearance(self) -> float:
        """
        The distance, in metres, particles start from a container's walls, so that none
        starts inside a wall.
        """
        return self.solid_rest_offset + self.particle_spacing / 2

    @property
    def particle_volume(self) -> float:
        """
        The volume, in cubic metres, one particle stands for.
        """
        return self.particle_spacing**3


@dataclass(frozen=True, kw_only=True)
class LiquidFilling:
    """
    A container of a world filled with a liquid before anything happens in the world.
    """

    container_id: UUID
    """
    The id of the container's body.
    """

    fill_share: float
    """
    The share of the space inside the container, standing as the world has it, that
    the liquid fills from the bottom up.
    """

    liquid: Liquid = field(default_factory=Liquid)
    """
    The liquid.
    """


# %% the space a container takes and holds
@dataclass(frozen=True, kw_only=True, eq=False)
class ConvexRegion:
    """
    The space inside the convex hull of points.
    """

    planes: np.ndarray
    """
    The hull's faces, one row ``a, b, c, d`` each with ``a, b, c`` of unit length, a
    point inside having ``a x + b y + c z + d <= 0`` for every row.
    """

    @classmethod
    def from_points(cls, *, points: np.ndarray) -> ConvexRegion:
        """
        :param points: Points, one row each.
        """
        return cls(planes=ConvexHull(points).equations)

    def depths(self, *, points: np.ndarray) -> np.ndarray:
        """
        :param points: Points in the frame of the hull's points, one row each.
        :return: For each point, how far it lies inside the region by its nearest face;
            negative for a point outside.
        """
        return -np.max(points @ self.planes[:, :3].T + self.planes[:, 3], axis=1)


class EnclosingDirection(Enum):
    """
    The directions, in a container's frame, along which a point has to meet the
    container's parts to lie in the space it holds; upwards it is open.
    """

    FORWARD = (1.0, 0.0, 0.0)
    """
    Along the frame's x axis.
    """

    BACKWARD = (-1.0, 0.0, 0.0)
    """
    Against the frame's x axis.
    """

    LEFT = (0.0, 1.0, 0.0)
    """
    Along the frame's y axis.
    """

    RIGHT = (0.0, -1.0, 0.0)
    """
    Against the frame's y axis.
    """

    DOWN = (0.0, 0.0, -1.0)
    """
    Against the frame's z axis.
    """


@dataclass(kw_only=True, eq=False)
class ContainerGeometry:
    """
    The space a container's convex collision parts enclose, which a liquid fills.
    """

    body: Body
    """
    The body of the container.
    """

    @cached_property
    def parts(self) -> list[trimesh.Trimesh]:
        """
        The meshes of the body's collision shapes, in the body's frame.
        """
        return [shape.mesh_in_frame(self.body) for shape in self.body.collision.shapes]

    @cached_property
    def surface(self) -> trimesh.Trimesh:
        """
        Every part as one mesh, in the body's frame.
        """
        return trimesh.util.concatenate(self.parts)

    @cached_property
    def hull(self) -> ConvexRegion:
        """
        The space inside the convex hull of the body, in its own frame.
        """
        return ConvexRegion.from_points(points=self.surface.vertices)

    def cavity_points(self, *, liquid: Liquid) -> np.ndarray:
        """
        :param liquid: The liquid filling the container.
        :return: The points of a lattice :attr:`Liquid.particle_spacing` apart that lie
            in the space the container holds, at least :attr:`Liquid.wall_clearance`
            from its parts, in its frame, one row each.
        """
        clearance = liquid.wall_clearance
        low, high = self.surface.bounds
        lattice = np.meshgrid(
            *[
                np.arange(low[axis], high[axis], liquid.particle_spacing)
                for axis in range(3)
            ],
            indexing="ij",
        )
        points = np.column_stack([coordinates.ravel() for coordinates in lattice])
        points = points[self.hull.depths(points=points) >= clearance]
        for part in self.parts:
            region = ConvexRegion.from_points(points=part.vertices)
            points = points[region.depths(points=points) < -clearance]
        for direction in EnclosingDirection:
            points = points[
                self.surface.ray.intersects_any(
                    points, np.tile(direction.value, (len(points), 1))
                )
            ]
        return points

    def fill_positions(self, *, fill_share: float, liquid: Liquid) -> np.ndarray:
        """
        :param fill_share: The share of the space the container holds that the liquid
            fills from the bottom of the body's frame up.
        :param liquid: The liquid.
        :return: Where the particles start, in the body's frame, one row each.
        """
        cavity = self.cavity_points(liquid=liquid)
        level = np.quantile(cavity[:, 2], fill_share)
        return cavity[cavity[:, 2] <= level]

    def holds(self, *, points_in_world: np.ndarray) -> np.ndarray:
        """
        :param points_in_world: Points in the frame of the root of the body's world, one
            row each.
        :return: Whether each point lies inside the convex hull of the body where the
            world has the body now.
        """
        world_T_body = self.body.global_pose.to_np()
        in_body = (points_in_world - world_T_body[:3, 3]) @ world_T_body[:3, :3]
        return self.hull.depths(points=in_body) >= 0.0


# %% where the liquid was
@dataclass(frozen=True, kw_only=True)
class LiquidSample:
    """
    Where the particles of a liquid were at a second of a run.
    """

    time: float
    """
    The second of the run, counted from its start.
    """

    particles_in_containers: dict[UUID, int]
    """
    How many particles each container held, by the id of its body.
    """

    spilled_particles: int
    """
    How many particles no container held.
    """


@dataclass(frozen=True, kw_only=True)
class LiquidFlow:
    """
    Where the liquid of a hypothetical world was while an action ran.
    """

    particle_count: int
    """
    How many particles the liquid is made of.
    """

    particle_volume: float
    """
    The volume, in cubic metres, one particle stands for.
    """

    samples: list[LiquidSample]
    """
    Where the particles were, in the order of the run.
    """
