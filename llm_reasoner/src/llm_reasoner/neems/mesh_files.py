"""
The mesh files a process exports for itself alone, kept where they outlive it so that a
world stored with them can be read back by any process.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from krrood.patterns.called_positionally import called_positionally
from semantic_digital_twin.adapters.package_resolver import PathResolver
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Mesh
from semantic_digital_twin.world_description.mesh_file_storage import (
    MeshFileSources,
    MeshFileStorage,
)


# %% the kept files
@dataclass(frozen=True, kw_only=True)
class KeptMeshFiles(PathResolver):
    """
    Copies of the mesh files exported into a process's own
    :class:`~semantic_digital_twin.world_description.mesh_file_storage.MeshFileStorage`,
    which is removed when that process exits, each answering for its original once
    registered as a source of mesh files.
    """

    directory: Path
    """
    Where the copies are kept, one directory for each exported mesh with the material
    and texture files beside it.
    """

    def keep(self, *, world: World) -> None:
        """
        Copies every mesh file of the world's bodies that lives only as long as the
        process that exported it and still exists.
        """
        for body in world.bodies:
            for shape in [*body.visual, *body.collision]:
                if not isinstance(shape, Mesh) or not self.supports_original(
                    filename=shape.filename
                ):
                    continue
                exported = Path(shape.filename).parent
                if not exported.exists():
                    continue
                shutil.copytree(
                    exported, self.directory / exported.name, dirs_exist_ok=True
                )

    def register_as_mesh_file_source(self) -> None:
        """
        Have the meshes of this process read a kept copy wherever it has one, unless
        this is registered already.
        """
        sources = MeshFileSources()
        if self in sources.sources:
            return
        sources.use(self)

    def supports_original(self, *, filename: str) -> bool:
        """
        :param filename: The file a mesh names.
        :return: Whether the file was exported into the storage of a process.
        """
        return Path(filename).parent.parent.name.startswith(MeshFileStorage.root_prefix)

    def kept_copy(self, *, filename: str) -> Path:
        """
        :param filename: The file a mesh names, exported into the storage of a process.
        :return: Where its copy is kept.
        """
        original = Path(filename)
        return self.directory / original.parent.name / original.name

    @called_positionally
    def supports(self, uri: str) -> bool:
        return (
            self.supports_original(filename=uri)
            and self.kept_copy(filename=uri).exists()
        )

    @called_positionally
    def resolve(self, uri: str) -> str:
        return str(self.kept_copy(filename=uri))
