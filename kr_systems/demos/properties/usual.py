"""What is usual of household things, asked like a world of CRAM.  Run it with ``python usual.py``."""

from krrood.entity_query_language.factories import entity, set_of, variable
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression

from kr_systems.knowledge_systems.properties import Action, CanHarm, IsFragile, Matches, Mug, Pouring, Properties, Thing, Vessel

properties = Properties()
vessel, thing = variable(Vessel, properties.stored), variable(Thing, properties.stored)
other, action = variable(Thing, properties.stored), variable(Action, properties.stored)

light = entity(vessel).where(vessel.weight != None, vessel.weight < 0.1)  # noqa: E711
print("Light vessels:", light.tolist())
print("What breaks:", entity(thing).where(IsFragile(thing=thing)).tolist())
query = entity(other).where(Matches(one=properties.of("Milk"), other=other, action=Pouring))
print("What milk can be poured into or from:", query.tolist())
print(
    "When an apple can come to harm:",
    entity(action).where(CanHarm(action=action, thing=properties.of("Apple"))).tolist(),
)
pairs = set_of(action, thing).where(CanHarm(action=action, thing=thing, because="tippable"))
print("What topples, and when:", [(each[action], each[thing]) for each in pairs.tolist()])
print("The same in English:", verbalize_expression(light))

print("\nThe usual mug, and one that the world says is made of steel:")
for mug in (properties.of("Mug"), Mug(name="mug_3", material="steel")):
    for name in ("material", "colour", "weight", "brittle", "fragile", "heatable"):
        print("  ", mug.details(name))

print("\nAdvice for moving a mug to a table and putting it down there:")
for advice in properties.advice("MoveAndPlaceAction", target="Mug", destination="Table"):
    print("  ", advice)
