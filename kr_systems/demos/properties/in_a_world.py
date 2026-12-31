"""
The apple is red, unless the world says that it is green.  Run it with ``python in_a_world.py``; it needs the semantic digital twin.
"""

from krrood.entity_query_language.factories import entity, not_, variable
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.semantic_annotations.semantic_annotations import Apple, Table
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Color, Scale

from kr_systems.knowledge_systems.properties.digital_twin import ColourOf, IsFragile, Properties, WeightOf

world = World.create_with_root_body(root_body_name="root")
for kind, name, y, z, size in (
    (Table, "table", 0.0, 0.70, (1.2, 0.8, 0.04)),
    (Apple, "apple_1", 0.0, 0.755, (0.07, 0.07, 0.07)),
    (Apple, "apple_2", 0.2, 0.755, (0.07, 0.07, 0.07)),
):
    kind.create_with_new_body_in_world(
        name=name, world=world, scale=Scale(x=size[0], y=size[1], z=size[2]),
        world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(y=y, z=z),
    )  # fmt: skip
first, second = (each for each in world.semantic_annotations if isinstance(each, Apple))
for shape in second.root.visual.shapes:
    shape.color = Color.from_red_green_blue(red=0.3, green=0.7, blue=0.2)

apple, table = variable(Apple, world.semantic_annotations), variable(Table, world.semantic_annotations)
green = entity(apple).where(
    SupportedBy(supported=apple.root, supporting=table.root),  # of the semantic digital twin
    ColourOf(thing=apple) == "green",  # of the property system
    not_(IsFragile(thing=apple)),
    WeightOf(thing=apple) < 0.5,
)
print("Green apples on a table:", [str(each.name.name) for each in green.tolist()])
print("In English:", verbalize_expression(green))

properties = Properties()
for each in (first, second):
    print(properties.of(each).details("colour"))
print(properties.of(second).details("weight"))
