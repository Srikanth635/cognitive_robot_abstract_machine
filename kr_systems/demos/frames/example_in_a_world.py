"""
The frames, the semantic digital twin and, if it is there, the property system in one query.  All are asked in the same form::

    python example_in_a_world.py
"""

from collections.abc import Mapping

from krrood.entity_query_language.factories import entity, not_, set_of, variable
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import Apple, Mug, Plate, Table
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale

from kr_systems.knowledge_systems.frames.digital_twin import (
    BelongsIn,
    CouldBeUsedIn,
    HouseholdState,
    IsEdibleRaw,
    IsPerishable,
    LocationOf,
    frames_in_use,
)

try:
    from kr_systems.knowledge_systems.properties.digital_twin import IsFragile, MaterialOf
except ImportError:
    IsFragile = MaterialOf = None


def small_world() -> World:
    """A table with a mug, a mug of steel, a plate and an apple on it, and a mug on the floor."""
    world = World.create_with_root_body(root_body_name="root")
    for kind, name, y, z, (length, depth, height) in (
        (Table, "table", 0.0, 0.70, (1.2, 0.8, 0.04)),
        (Mug, "mug", 0.0, 0.77, (0.09, 0.08, 0.1)),
        (Mug, "steel mug", 0.15, 0.77, (0.09, 0.08, 0.1)),
        (Plate, "plate", -0.3, 0.73, (0.2, 0.2, 0.02)),
        (Apple, "apple", 0.3, 0.755, (0.07, 0.07, 0.07)),
        (Mug, "mug on the floor", 3.0, 0.05, (0.09, 0.08, 0.1)),
    ):
        kind.create_with_new_body_in_world(
            name=name,
            world=world,
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(y=y, z=z),
            scale=Scale(x=length, y=depth, z=height),
        )
    steel_mug = next(each for each in world.semantic_annotations if each.name.name == "steel mug")
    with world.modify_world():
        seen = HouseholdState(name=PrefixedName(name="seen"), root=steel_mug.root, material="steel")
        world.add_semantic_annotation(semantic_annotation=seen)
    return world


def queries(world: World) -> list:
    thing = variable(HasRootBody, [each for each in world.semantic_annotations if not isinstance(each, HouseholdState)])
    table = variable(Table, world.semantic_annotations)
    frames = frames_in_use()
    pouring = variable(frames.kind("Pouring"), frames.stored)
    on_a_table = SupportedBy(supported=thing.root, supporting=table.root)
    asked = [
        entity(thing).where(on_a_table, IsPerishable(thing=thing), IsEdibleRaw(thing=thing)),
        entity(thing).where(on_a_table, not_(BelongsIn(thing=thing, place=table))),
        set_of(thing, table).where(LocationOf(thing=thing) == table),
        # without the property system, plain facts are slots of the frame.  Somebody saw the steel, and mugs are usually ceramic
        entity(thing).where(frames.frame(thing).material == "steel"),
        entity(thing).where(CouldBeUsedIn(thing=thing, action=pouring)),
    ]
    if IsFragile:
        in_the_way = (on_a_table, MaterialOf(thing=thing) == "ceramic", IsFragile(thing=thing), not_(BelongsIn(thing=thing, place=table)))
        asked.append(entity(thing).where(*in_the_way))
    return asked


def shown(found: object) -> str:
    if isinstance(found, HasRootBody):
        return found.name.name
    return ", ".join(map(shown, found.values())) if isinstance(found, Mapping) else str(found)


if __name__ == "__main__":
    for query in queries(small_world()):
        print(f"\n{verbalize_expression(query)}")
        for found in query.tolist():
            print(f"  {shown(found)}")
