"""
The convex parts of a mesh, remembered once a decomposer has split it: the bowl of the
pouring scene, split twice.
"""

from __future__ import annotations

import pytest
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.adapters.mesh import STLParser
from semantic_digital_twin.pipeline.mesh_decomposition.vhacd import VHACDMeshDecomposer
from semantic_digital_twin.world_description.geometry import Mesh

from llm_reasoner.inner_world.remembered_convex_parts import (
    RememberingVHACDMeshDecomposer,
)

from ..development_world.pouring_scene import ObjectMesh


# %% the bowl and how often it is decomposed
def bowl_mesh() -> Mesh:
    """
    :return: The mesh of the bowl, read anew from its file.
    """
    (mesh,) = STLParser(str(ObjectMesh.BOWL)).create_world().root.visual
    return mesh


@pytest.fixture
def decomposed_meshes(monkeypatch: pytest.MonkeyPatch) -> list[Mesh]:
    """
    :return: The meshes V-HACD decomposed during the test, in order.
    """
    decomposed = []
    decompose = VHACDMeshDecomposer.apply_to_mesh

    def decompose_and_note(decomposer: VHACDMeshDecomposer, mesh: Mesh) -> list[Mesh]:
        decomposed.append(mesh)
        return decompose(decomposer, mesh)

    monkeypatch.setattr(VHACDMeshDecomposer, "apply_to_mesh", decompose_and_note)
    return decomposed


def vertices_of(*, parts: list[Mesh]) -> list[list[list[float]]]:
    """
    :return: The vertices of each part.
    """
    return [part.mesh.vertices.tolist() for part in parts]


# %% remembering the parts
def test_a_mesh_split_before_is_not_decomposed_again(decomposed_meshes):
    # each test splits into a number of hulls of its own, so that none finds the parts
    # another left in the process
    first = RememberingVHACDMeshDecomposer(max_convex_hulls=3).apply_to_mesh(
        bowl_mesh()
    )

    again = RememberingVHACDMeshDecomposer(max_convex_hulls=3).apply_to_mesh(
        bowl_mesh()
    )

    assert len(decomposed_meshes) == 1
    assert vertices_of(parts=again) == vertices_of(parts=first)


def test_parts_split_with_other_settings_are_not_taken_over(decomposed_meshes):
    RememberingVHACDMeshDecomposer(max_convex_hulls=4).apply_to_mesh(bowl_mesh())

    RememberingVHACDMeshDecomposer(max_convex_hulls=5).apply_to_mesh(bowl_mesh())

    assert len(decomposed_meshes) == 2


def test_the_remembered_parts_stand_where_the_mesh_split_again_stands():
    RememberingVHACDMeshDecomposer(max_convex_hulls=6).apply_to_mesh(bowl_mesh())
    raised = bowl_mesh()
    raised.origin = HomogeneousTransformationMatrix.from_xyz_rpy(z=0.5)

    again = RememberingVHACDMeshDecomposer(max_convex_hulls=6).apply_to_mesh(raised)

    assert [part.origin.to_np().tolist() for part in again] == [
        raised.origin.to_np().tolist()
    ] * len(again)
