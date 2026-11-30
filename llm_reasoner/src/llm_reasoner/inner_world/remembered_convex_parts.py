"""
The convex parts a mesh was split into, remembered for as long as the process runs, so
that every world built in it splits each mesh only once.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass

import trimesh
from krrood.patterns.called_positionally import called_positionally
from semantic_digital_twin.pipeline.mesh_decomposition.vhacd import VHACDMeshDecomposer
from semantic_digital_twin.world_description.geometry import Mesh
from typing_extensions import Any, ClassVar


# %% what was split
@dataclass(frozen=True, kw_only=True)
class SplitMesh:
    """
    A mesh and the settings it was split with: what its convex parts depend on.
    """

    decomposer_settings: tuple[Any, ...]
    """
    The values of the decomposer's fields, in the order it declares them.
    """

    mesh_hash: int
    """
    The hash of the mesh's vertices and faces.
    """


# %% the decomposer
@dataclass(kw_only=True)
class RememberingVHACDMeshDecomposer(VHACDMeshDecomposer):
    """
    Splits a mesh into convex parts as :class:`VHACDMeshDecomposer` does, once in a
    process: a mesh with the vertices and faces of one split before, with the same
    settings, gets the parts found then.
    """

    _parts_by_split_mesh: ClassVar[dict[SplitMesh, list[trimesh.Trimesh]]] = {}
    """
    The parts of every mesh split in this process, shared by all decomposers so that a
    world built later finds the parts a world built earlier paid for.
    """

    @called_positionally
    def apply_to_mesh(self, mesh: Mesh) -> list[Mesh]:
        """
        :meth:`VHACDMeshDecomposer.apply_to_mesh`, where only a mesh not split before in
        this process is decomposed; the parts stand where the mesh stands.
        """
        split_mesh = SplitMesh(
            decomposer_settings=astuple(self), mesh_hash=hash(mesh.mesh)
        )
        if split_mesh not in self._parts_by_split_mesh:
            self._parts_by_split_mesh[split_mesh] = [
                part.mesh for part in super().apply_to_mesh(mesh)
            ]
        return [
            Mesh.from_trimesh(mesh=part, origin=mesh.origin)
            for part in self._parts_by_split_mesh[split_mesh]
        ]
