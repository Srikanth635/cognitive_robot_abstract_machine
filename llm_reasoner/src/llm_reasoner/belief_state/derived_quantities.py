"""
The quantities derived from the shape, pose and stated contents of the things of the
belief state's world: how much a container holds, how high it stands, where its mouth
is, how far it is from an agent and from what tilt it lets its contents out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import trimesh

from llm_reasoner.belief_state.basin_geometry import ContainerBasin, ContainerTilt
from llm_reasoner.belief_state.holding_loads import HeldContainer
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValue, ValueSetup
from llm_reasoner.evidence.units import Unit
from llm_reasoner.world.facts import Pose, Shape, WorldFacts


# %% the quantities derived from each thing
@dataclass(kw_only=True)
class DerivedQuantities:
    """
    The quantities derived from the facts of each thing, named by its handle, each
    graded *Derived* with its method and the surface it was measured on.

    :raises FactNotKnown: From each quantity, when the world does not give a fact it is
        derived from.
    """

    facts: WorldFacts
    """
    The facts of the world the handles name individuals of.
    """

    voxel_pitch: float = 0.001
    """
    The side of the voxels a container's basin is derived on, in metres.
    """

    basins_by_handle: dict[str, ContainerBasin] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The basins derived so far, by the handle of the container.
    """

    # %% capacity and contents
    def container_capacity(self, *, handle: str) -> GradedValue[float]:
        """
        :return: The volume a container holds upright below its lowest lip, in cubic
            metres.
        """
        basin = self._basin(handle=handle)
        return self._derived(
            value=basin.capacity(tilt=ContainerTilt()),
            unit=Unit.CUBIC_METRE,
            method="the volume the container's mesh holds upright below its lowest "
            f"lip, measured on voxels of {basin.pitch} m",
            handle=handle,
        )

    def fill_volume(self, *, handle: str) -> GradedValue[float]:
        """
        :return: How much a container holds now, in cubic metres: the share the scene
            states of the capacity measured on its mesh.
        """
        share = self.facts.contents(handle=handle).fill_share
        return self._derived(
            value=share * self.container_capacity(handle=handle).value,
            unit=Unit.CUBIC_METRE,
            method=f"the share {share} the scene states the container is filled to, "
            "of the capacity measured on its mesh",
            handle=handle,
        )

    def held_container(self, *, handle: str, material_density: float) -> HeldContainer:
        """
        :param material_density: The density of what the container holds, in kilograms
            per cubic metre.
        :return: The container as it weighs when held: its mass as the world gives it,
            and what the scene states it holds.
        """
        return HeldContainer(
            empty_mass=self.facts.mass(handle=handle),
            fill_volume=self.fill_volume(handle=handle).value,
            material_density=material_density,
        )

    # %% heights and distances
    def container_height(self, *, handle: str) -> GradedValue[float]:
        """
        :return: How far a container's mesh reaches along its up axis, in metres, its
            top taken as its mouth and its lowest point as what it stands on.
        """
        lowest, highest = self._mesh(handle=handle).bounds
        return self._derived(
            value=float(highest[2] - lowest[2]),
            unit=Unit.METRE,
            method="the extent of the container's mesh along its up axis, from its "
            "lowest point to its top",
            handle=handle,
        )

    def mouth_height_above_hand(self, *, handle: str) -> GradedValue[float]:
        """
        :return: How far a held container's mouth lies from the hand holding it, in
            metres along the up axis of the hand's frame.
        """
        mouth = np.append(self._opening_centre(handle=handle), 1.0)
        hand = self._transform(pose=self.facts.held_at(handle=handle))
        return self._derived(
            value=float((np.linalg.inv(hand) @ mouth)[2]),
            unit=Unit.METRE,
            method="the centre of the top of the container's mesh, read along the up "
            "axis of the frame of the hand holding the container",
            handle=handle,
        )

    def reach_distance(self, *, handle: str, agent_handle: str) -> GradedValue[float]:
        """
        :param agent_handle: The handle of the agent the distance is measured from.
        :return: How far the centre of a container's opening is from the agent on the
            floor, in metres.
        """
        agent = self._transform(pose=self.facts.pose(handle=agent_handle))
        opening = self._opening_centre(handle=handle)
        return GradedValue(
            value=float(np.linalg.norm(opening[:2] - agent[:2, 3])),
            unit=Unit.METRE,
            grade=EvidenceGrade.DERIVED,
            setup=ValueSetup(
                method="the distance on the floor from the agent's origin to the "
                "centre of the container's opening",
                sources=(self.facts.shape(handle=handle).digest_iri,),
            ),
        )

    # %% flow
    def flow_onset_tilt(
        self, *, handle: str, gravity_azimuth: float
    ) -> GradedValue[float] | None:
        """
        :param gravity_azimuth: The direction, in degrees from the container's own x
            axis about its up axis, toward which it is tilted.
        :return: The smallest tilt, in radians, at which the container no longer keeps
            what the scene states it holds, the liquid at rest; ``None`` when it holds
            nothing or keeps its contents at every tilt.
        """
        share = self.facts.contents(handle=handle).fill_share
        basin = self._basin(handle=handle)
        if share == 0:
            return None
        onset = basin.liquid_flow_onset(
            fill_fraction=share, gravity_azimuth=gravity_azimuth
        )
        if onset is None:
            return None
        return self._derived(
            value=math.radians(onset.degrees),
            unit=Unit.RADIAN,
            method="the smallest tilt at which the container's mesh no longer keeps "
            f"the share {share} the scene states it is filled to, the liquid at rest, "
            f"measured on voxels of {onset.pitch} m and bracketed to within "
            f"{basin.tilt_tolerance} degrees",
            handle=handle,
        )

    # %% what the quantities are read from
    def _derived(
        self, *, value: float, unit: Unit, method: str, handle: str
    ) -> GradedValue[float]:
        """
        :return: The value graded *Derived*, measured by the method on the surface of
            the thing the handle names.
        """
        return GradedValue(
            value=value,
            unit=unit,
            grade=EvidenceGrade.DERIVED,
            setup=ValueSetup(
                method=method, sources=(self.facts.shape(handle=handle).digest_iri,)
            ),
        )

    def _basin(self, *, handle: str) -> ContainerBasin:
        """
        :return: The basin of the container, derived from its mesh once.
        """
        if handle not in self.basins_by_handle:
            self.basins_by_handle[handle] = ContainerBasin(
                mesh=self._mesh(handle=handle), pitch=self.voxel_pitch
            )
        return self.basins_by_handle[handle]

    def _opening_centre(self, *, handle: str) -> np.ndarray:
        """
        :return: Where the centre of the top of a container's mesh is in the world.
        """
        lowest, highest = self._mesh(handle=handle).bounds
        top_centre = np.array(
            [
                (lowest[0] + highest[0]) / 2,
                (lowest[1] + highest[1]) / 2,
                highest[2],
                1.0,
            ]
        )
        placed = self._transform(pose=self.facts.pose(handle=handle))
        return (placed @ top_centre)[:3]

    def _mesh(self, *, handle: str) -> trimesh.Trimesh:
        """
        :return: The thing's surface as a mesh in its own frame, its vertices and faces
            kept as the world gives them.
        """
        shape: Shape = self.facts.shape(handle=handle)
        return trimesh.Trimesh(
            vertices=np.array(
                [[vertex.x, vertex.y, vertex.z] for vertex in shape.vertices],
                dtype=float,
            ),
            faces=np.array(
                [
                    [triangle.first, triangle.second, triangle.third]
                    for triangle in shape.triangles
                ],
                dtype=np.int64,
            ),
            process=False,
        )

    @staticmethod
    def _transform(*, pose: Pose) -> np.ndarray:
        """
        :return: The homogeneous transform placing a frame at the pose.
        """
        rotation = pose.rotation
        matrix = trimesh.transformations.quaternion_matrix(
            [rotation.w, rotation.x, rotation.y, rotation.z]
        )
        matrix[:3, 3] = [pose.position.x, pose.position.y, pose.position.z]
        return matrix
