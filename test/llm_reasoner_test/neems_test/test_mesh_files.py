"""
The mesh files a process exports for itself alone, kept so that they outlive it.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import trimesh
from semantic_digital_twin.world_description.geometry import Mesh
from semantic_digital_twin.world_description.mesh_file_storage import MeshFileSources

from llm_reasoner.neems.mesh_files import KeptMeshFiles


# %% the files
@pytest.fixture
def exported_mesh() -> Mesh:
    """
    :return: A mesh exported into this process's own storage.
    """
    return Mesh.from_trimesh(mesh=trimesh.creation.box(extents=(0.1, 0.2, 0.3)))


@pytest.fixture
def kept_mesh_files(tmp_path: Path) -> KeptMeshFiles:
    """
    :return: Kept mesh files in a directory of their own.
    """
    return KeptMeshFiles(directory=tmp_path / "meshes")


# %% what is answered for
def test_a_file_exported_into_the_storage_of_a_process_is_answered_for_once_kept(
    exported_mesh, kept_mesh_files
):
    assert not kept_mesh_files.supports(exported_mesh.filename)

    shutil.copytree(
        Path(exported_mesh.filename).parent,
        kept_mesh_files.directory / Path(exported_mesh.filename).parent.name,
    )

    assert kept_mesh_files.supports(exported_mesh.filename)
    assert Path(kept_mesh_files.resolve(exported_mesh.filename)).read_bytes() == (
        Path(exported_mesh.filename).read_bytes()
    )


def test_a_file_of_a_package_is_never_answered_for(kept_mesh_files):
    assert not kept_mesh_files.supports_original(
        filename="package://iai_apartment/meshes/misc/big_table_1.dae"
    )


def test_registering_twice_registers_once(kept_mesh_files):
    kept_mesh_files.register_as_mesh_file_source()
    kept_mesh_files.register_as_mesh_file_source()

    assert MeshFileSources().sources.count(kept_mesh_files) == 1
    MeshFileSources().sources.remove(kept_mesh_files)
