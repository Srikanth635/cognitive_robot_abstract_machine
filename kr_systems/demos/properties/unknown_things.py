"""
A world with a salt container and a whisk, of which nothing is laid down.  Claude is asked what is usual of them, and what the world says still comes
first.  It needs the semantic digital twin, ``pip install anthropic`` and a key.  A run costs well below one cent::

    CRAM_CLAUDE_API_KEY=... python unknown_things.py [file for what is learned]
"""

import os
import sys

import anthropic
from krrood.entity_query_language.factories import entity, variable
from semantic_digital_twin.semantic_annotations.semantic_annotations import SaltContainer, Whisk
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Color, Scale

from kr_systems.knowledge_systems.properties import Claude, Thing
from kr_systems.knowledge_systems.properties.digital_twin import Properties

world = World.create_with_root_body(root_body_name="root")
for kind, name, size in ((SaltContainer, "salt", (0.08, 0.08, 0.12)), (Whisk, "whisk", (0.28, 0.06, 0.06))):
    kind.create_with_new_body_in_world(name=name, world=world, scale=Scale(x=size[0], y=size[1], z=size[2]))
salt = next(each for each in world.semantic_annotations if isinstance(each, SaltContainer))
for shape in salt.root.visual.shapes:
    shape.color = Color.from_red_green_blue(red=0.8, green=0.1, blue=0.1)

properties = Properties(learned=sys.argv[1] if len(sys.argv) > 1 else None)
client = anthropic.Anthropic(api_key=os.environ["CRAM_CLAUDE_API_KEY"], base_url="https://api.anthropic.com")
with properties.asking(Claude(client=client)) as asked:
    here = properties.in_world(world)
print(asked)

thing = variable(Thing, here.stored)
print("What breaks:", entity(thing.annotation.name.name).where(thing.fragile == True).tolist())
print("What is dented by a firm grip:", entity(thing.annotation.name.name).where(thing.crushable == True).tolist())
for name in ("colour", "height", "material", "weight", "fragile"):
    print(properties.of(salt).details(name))
