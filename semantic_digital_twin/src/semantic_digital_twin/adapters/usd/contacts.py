"""
What shapes do in a contact, on the stage: the friction their surfaces state, and
keeping apart the shapes the MuJoCo simulation keeps from colliding.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pxr import Sdf, Usd, UsdPhysics, UsdShade

from semantic_digital_twin.adapters.multi_sim import ContactCategories, MujocoGeom
from semantic_digital_twin.adapters.usd.stage import (
    UsdContactName,
    UsdMaterialPurpose,
    UsdPhysxAttribute,
    UsdPhysxFrictionCombineMode,
    UsdPhysxSchema,
    UsdStagePath,
    WorldStage,
)
from semantic_digital_twin.world_description.contact import ContactParameters
from semantic_digital_twin.world_description.geometry import Shape

# %% friction


@dataclass(kw_only=True)
class FrictionWriter:
    """
    Writes the friction a collision shape states: its sliding friction as a physics
    material that shapes stating the same friction share, of which the larger of two in
    contact counts, and its torsional friction as a contact patch.

    .. note::
        Rolling friction, which PhysX lacks, and how stiffly a contact resolves are not
        written.
    """

    world_stage: WorldStage
    """
    The stage being written.
    """

    _materials: dict[float, UsdShade.Material] = field(init=False, default_factory=dict)
    """
    The materials written so far, by the sliding friction they state.
    """

    def bind_friction_material(self, *, shape: Shape, prim: Usd.Prim) -> None:
        """
        Bind a collision shape's prim to the material of the friction the shape states;
        a shape stating none is left to the simulator's default.

        :param shape: A collision shape written onto the stage.
        :param prim: The prim it was written as.
        """
        contact = shape.get_simulator_property_of_type(ContactParameters)
        if contact is None:
            return
        sliding_friction = contact.friction.sliding
        if sliding_friction not in self._materials:
            self._materials[sliding_friction] = self._write_material(
                sliding_friction=sliding_friction
            )
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            self._materials[sliding_friction],
            UsdShade.Tokens.weakerThanDescendants,
            UsdMaterialPurpose.PHYSICS,
        )

    @staticmethod
    def write_torsional_patch(*, shape: Shape, prim: Usd.Prim) -> None:
        """
        Have a collision shape resist turning about a contact's normal with the torque
        its torsional friction states, as a contact patch over which its sliding
        friction acts; a shape stating no torsional or no sliding friction gets none.

        :param shape: A collision shape written onto the stage.
        :param prim: The prim it was written as.
        """
        contact = shape.get_simulator_property_of_type(ContactParameters)
        if contact is None or contact.friction.torsional == 0:
            return
        if contact.friction.sliding == 0:
            return
        prim.AddAppliedSchema(UsdPhysxSchema.COLLISION.value)
        prim.CreateAttribute(
            UsdPhysxAttribute.MINIMUM_TORSIONAL_PATCH_RADIUS.value,
            Sdf.ValueTypeNames.Float,
            custom=False,
        ).Set(contact.friction.torsional / contact.friction.sliding)

    def _write_material(self, *, sliding_friction: float) -> UsdShade.Material:
        """
        :param sliding_friction: The friction along a surface.
        :return: A new material whose surface holds and slides with that friction.
        """
        material = UsdShade.Material.Define(
            self.world_stage.stage,
            Sdf.Path(UsdStagePath.MATERIALS).AppendChild(
                self.world_stage.prim_name(name=UsdContactName.FRICTION_MATERIAL)
            ),
        )
        prim = material.GetPrim()
        friction = UsdPhysics.MaterialAPI.Apply(prim)
        friction.CreateStaticFrictionAttr(sliding_friction)
        friction.CreateDynamicFrictionAttr(sliding_friction)
        prim.AddAppliedSchema(UsdPhysxSchema.MATERIAL.value)
        prim.CreateAttribute(
            UsdPhysxAttribute.FRICTION_COMBINE_MODE.value,
            Sdf.ValueTypeNames.Token,
            custom=False,
        ).Set(UsdPhysxFrictionCombineMode.LARGER_OF_THE_TWO.value)
        return material


# %% contact categories


@dataclass(frozen=True, kw_only=True)
class ShapeContactCategories:
    """
    The contact categories a shape offers and accepts, as the MuJoCo simulation has
    them.
    """

    offered: ContactCategories
    """
    The categories the shape offers when it presses into another.
    """

    accepted: ContactCategories
    """
    The categories the shape accepts pressing into it.
    """

    @classmethod
    def from_shape(cls, *, shape: Shape) -> ShapeContactCategories:
        """
        :param shape: A shape.
        :return: The categories the shape is declared in, or MuJoCo's default ones.
        """
        geom = shape.get_simulator_property_of_type(MujocoGeom) or MujocoGeom()
        return cls(offered=geom.contact_type, accepted=geom.contact_affinity)

    def collides_with(self, *, other: ShapeContactCategories) -> bool:
        """
        :param other: The categories of another shape.
        :return: Whether a shape of these categories collides with one of the other's.
        """
        return bool(self.offered & other.accepted) or bool(
            other.offered & self.accepted
        )


# %% the writer


@dataclass(kw_only=True)
class ContactGroupWriter:
    """
    Writes the collision groups that keep shapes of contact categories that do not
    collide apart.
    """

    world_stage: WorldStage
    """
    The stage being written.
    """

    shapes_by_categories: dict[ShapeContactCategories, list[Sdf.Path]] = field(
        default_factory=dict
    )
    """
    The collision shapes written so far, by the contact categories they are in.
    """

    def add(self, *, shape: Shape, path: Sdf.Path) -> None:
        """
        :param shape: A collision shape written onto the stage.
        :param path: The prim it was written as.
        """
        self.shapes_by_categories.setdefault(
            ShapeContactCategories.from_shape(shape=shape), []
        ).append(path)

    def write(self) -> None:
        """
        Keep shapes of contact categories that do not collide apart, each category's
        shapes a collision group that filters out the groups it does not collide with;
        where every category collides with every other, nothing is written.
        """
        categories = list(self.shapes_by_categories)
        if all(a.collides_with(other=b) for a in categories for b in categories):
            return
        groups = {}
        for category in categories:
            path = Sdf.Path(UsdStagePath.COLLISION_GROUPS.value).AppendChild(
                self.world_stage.prim_name(
                    name=f"{UsdContactName.COLLISION_GROUP}_{int(category.offered)}_{int(category.accepted)}"
                )
            )
            group = UsdPhysics.CollisionGroup.Define(self.world_stage.stage, path)
            group.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(
                self.shapes_by_categories[category]
            )
            groups[category] = group
        for category, group in groups.items():
            group.CreateFilteredGroupsRel().SetTargets(
                [
                    groups[other].GetPath()
                    for other in categories
                    if not category.collides_with(other=other)
                ]
            )
