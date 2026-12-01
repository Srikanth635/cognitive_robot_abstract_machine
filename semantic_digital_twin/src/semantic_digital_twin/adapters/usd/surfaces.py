"""
Writing how the shapes of a world look onto a stage: the one colour of a shape, the
colours a mesh carries at its vertices, and the image a mesh is painted with.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
from trimesh.visual import TextureVisuals
from trimesh.visual.material import SimpleMaterial

from semantic_digital_twin.adapters.usd.stage import (
    UsdShaderIdentifier,
    UsdShaderPort,
    UsdStagePath,
    UsdSurfaceName,
    WorldStage,
)
from semantic_digital_twin.world_description.geometry import Mesh, Shape


# %% names
class MeshColoring(StrEnum):
    """
    How a mesh says what it looks like, by the names trimesh gives its visuals.
    """

    AT_VERTICES = "vertex"
    """
    One colour at each vertex.
    """


# %% a painted surface
@dataclass(frozen=True, kw_only=True)
class PaintedSurface:
    """
    What a mesh painted with an image looks like under light.
    """

    image: Image.Image
    """
    The image the mesh is painted with.
    """

    roughness: float | None
    """
    How rough the surface is, from zero to one; ``None`` when the mesh does not say.
    """

    metalness: float | None
    """
    How much the surface reflects like a metal, from zero to one; ``None`` when the
    mesh does not say.
    """

    @classmethod
    def from_visual(cls, *, visual: TextureVisuals) -> PaintedSurface | None:
        """
        :param visual: What a mesh says it looks like.
        :return: The surface the visual paints, or ``None`` when it names no image or
            does not say where on an image the vertices lie.
        """
        material = visual.material
        if isinstance(material, SimpleMaterial):
            material = material.to_pbr()
        if material.baseColorTexture is None or visual.uv is None:
            return None
        return cls(
            image=material.baseColorTexture,
            roughness=material.roughnessFactor,
            metalness=material.metallicFactor,
        )

    @property
    def fingerprint(self) -> str:
        """
        What tells this surface from every surface that looks different: the same for
        two surfaces with the same image, roughness and metalness.
        """
        stated = f"{self.image.mode}{self.image.size}{self.roughness}{self.metalness}"
        return hashlib.sha256(stated.encode() + self.image.tobytes()).hexdigest()[:16]


# %% the writer
@dataclass(kw_only=True)
class SurfaceWriter:
    """
    Writes what each geometry prim looks like: one colour, the colours of its mesh's
    vertices, or a material painting it with its mesh's image, which meshes that look
    alike share.
    """

    world_stage: WorldStage
    """
    The stage being written.
    """

    image_directory: Path
    """
    The directory the images are written into, beside the stage's file.
    """

    _materials: dict[str, UsdShade.Material] = field(init=False, default_factory=dict)
    """
    The materials written so far, by the fingerprint of the surface they paint.
    """

    def paint(
        self, *, geometry: UsdGeom.Gprim, shape: Shape, shape_color: list[float]
    ) -> None:
        """
        Give a geometry prim the look of the shape it draws.

        :param geometry: The geometry prim.
        :param shape: The shape it draws.
        :param shape_color: The red, green, blue and opacity the shape states, which a
            mesh saying what it looks like itself overrides.
        """
        if not isinstance(shape, Mesh):
            self.paint_in_one_color(geometry=geometry, color=shape_color)
            return
        visual = shape.mesh.visual
        if visual.kind == MeshColoring.AT_VERTICES:
            self._paint_vertices(geometry=geometry, colors=visual.vertex_colors / 255)
            return
        if not isinstance(visual, TextureVisuals):
            self.paint_in_one_color(geometry=geometry, color=shape_color)
            return
        surface = PaintedSurface.from_visual(visual=visual)
        if surface is None:
            self.paint_in_one_color(
                geometry=geometry, color=list(visual.material.main_color / 255)
            )
            return
        self._lay_out_on_image(geometry=geometry, vertex_coordinates=visual.uv)
        UsdShade.MaterialBindingAPI.Apply(geometry.GetPrim()).Bind(
            self._material(surface=surface)
        )

    def paint_in_one_color(
        self, *, geometry: UsdGeom.Gprim, color: list[float]
    ) -> None:
        """
        Give a geometry prim one colour all over.

        :param geometry: The geometry prim.
        :param color: Its red, green, blue and opacity, each from zero to one.
        """
        red, green, blue, opacity = map(float, color)
        geometry.CreateDisplayColorAttr([Gf.Vec3f(red, green, blue)])
        geometry.CreateDisplayOpacityAttr([opacity])

    def _paint_vertices(self, *, geometry: UsdGeom.Gprim, colors: np.ndarray) -> None:
        """
        Give a mesh prim a colour at each of its vertices.

        :param geometry: The mesh prim.
        :param colors: The red, green, blue and opacity of each vertex, in the order
            of the vertices, each from zero to one.
        """
        geometry.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
            Vt.Vec3fArray.FromNumpy(np.asarray(colors[:, :3], dtype=np.float32))
        )
        geometry.CreateDisplayOpacityPrimvar(UsdGeom.Tokens.vertex).Set(
            Vt.FloatArray.FromNumpy(np.asarray(colors[:, 3], dtype=np.float32))
        )

    def _lay_out_on_image(
        self, *, geometry: UsdGeom.Gprim, vertex_coordinates: np.ndarray
    ) -> None:
        """
        State where on its image each vertex of a mesh prim lies.

        :param geometry: The mesh prim.
        :param vertex_coordinates: The place of each vertex on the image, across and
            up, in the order of the vertices.
        """
        UsdGeom.PrimvarsAPI(geometry.GetPrim()).CreatePrimvar(
            UsdSurfaceName.TEXTURE_COORDINATES,
            Sdf.ValueTypeNames.TexCoord2fArray,
            UsdGeom.Tokens.vertex,
        ).Set(Vt.Vec2fArray.FromNumpy(np.asarray(vertex_coordinates, dtype=np.float32)))

    def _material(self, *, surface: PaintedSurface) -> UsdShade.Material:
        """
        :param surface: A surface painted with an image.
        :return: The material painting that surface, written when no mesh looked like
            it before.
        """
        fingerprint = surface.fingerprint
        if fingerprint not in self._materials:
            self._materials[fingerprint] = self._write_material(
                surface=surface, fingerprint=fingerprint
            )
        return self._materials[fingerprint]

    def _write_material(
        self, *, surface: PaintedSurface, fingerprint: str
    ) -> UsdShade.Material:
        """
        Write the image of a surface beside the stage and a material painting with it.

        :param surface: The surface.
        :param fingerprint: What tells the surface from the others, naming its material
            and its image's file.
        :return: The material.
        """
        image_file = self.image_directory / (
            fingerprint + UsdSurfaceName.IMAGE_FILE_SUFFIX
        )
        surface.image.save(image_file)
        stage = self.world_stage.stage
        material_path = Sdf.Path(UsdStagePath.MATERIALS).AppendChild(
            f"{UsdSurfaceName.MATERIAL}_{fingerprint}"
        )
        material = UsdShade.Material.Define(stage, material_path)
        coordinates = UsdShade.Shader.Define(
            stage, material_path.AppendChild(UsdSurfaceName.COORDINATE_SHADER)
        )
        coordinates.CreateIdAttr(UsdShaderIdentifier.TEXTURE_COORDINATES)
        coordinates.CreateInput(
            UsdShaderPort.PRIMVAR_NAME, Sdf.ValueTypeNames.String
        ).Set(UsdSurfaceName.TEXTURE_COORDINATES)
        image = UsdShade.Shader.Define(
            stage, material_path.AppendChild(UsdSurfaceName.IMAGE_SHADER)
        )
        image.CreateIdAttr(UsdShaderIdentifier.IMAGE)
        image.CreateInput(UsdShaderPort.IMAGE_FILE, Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath(str(image_file))
        )
        for wrap in (UsdShaderPort.HORIZONTAL_WRAP, UsdShaderPort.VERTICAL_WRAP):
            image.CreateInput(wrap, Sdf.ValueTypeNames.Token).Set(
                UsdSurfaceName.REPEATING
            )
        image.CreateInput(
            UsdShaderPort.PLACE_ON_IMAGE, Sdf.ValueTypeNames.Float2
        ).ConnectToSource(
            coordinates.CreateOutput(
                UsdShaderPort.READ_VALUE, Sdf.ValueTypeNames.Float2
            )
        )
        shader = UsdShade.Shader.Define(
            stage, material_path.AppendChild(UsdSurfaceName.SURFACE_SHADER)
        )
        shader.CreateIdAttr(UsdShaderIdentifier.SURFACE)
        shader.CreateInput(
            UsdShaderPort.DIFFUSE_COLOR, Sdf.ValueTypeNames.Color3f
        ).ConnectToSource(
            image.CreateOutput(UsdShaderPort.READ_COLOR, Sdf.ValueTypeNames.Float3)
        )
        for port, stated in (
            (UsdShaderPort.ROUGHNESS, surface.roughness),
            (UsdShaderPort.METALNESS, surface.metalness),
        ):
            if stated is not None:
                shader.CreateInput(port, Sdf.ValueTypeNames.Float).Set(float(stated))
        material.CreateSurfaceOutput().ConnectToSource(
            shader.ConnectableAPI(), UsdShaderPort.SURFACE
        )
        return material
