"""
The example of Hedblom, Pomarlan, Porzel, Malaka and Beetz (2021): milk is taken out of the fridge.  It needs neither a robot nor a key::

    python fetch_milk.py
"""

from krrood.entity_query_language.factories import and_, entity, set_of, variable  # noqa: E402
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression  # noqa: E402

from kr_systems.knowledge_systems.image_schemas import (  # noqa: E402
    BeginsIn,
    Containment,
    Event,
    GoesOutOf,
    ImageSchema,
    ImageSchemas,
    IsImplied,
    Requires,
    ResemblesEvent,
    Scene,
    SourcePathGoal,
    Support,
    counterparts,
)

FETCHING = "take the milk out of the closed fridge and put it on the table"

system = ImageSchemas()
event = system.imagine(FETCHING)
print(f"{event.said_by} says of {event}\n")

scene, schema, needed = variable(Scene, event.scenes), variable(ImageSchema, event.schemas), variable(ImageSchema, event.schemas)
movement, containment = variable(SourcePathGoal, event.schemas), variable(Containment, event.schemas)
support = variable(Support, event.schemas)


def show(question, query):
    print(f"{question}\n  {verbalize_expression(query)}")
    for each in query.tolist():
        print("  ->", ", ".join(map(str, each.values())) if hasattr(each, "values") else each)
    print()


show("In which scene does the table begin to carry the carton?", entity(scene.words).where(BeginsIn(schema=support, scene=scene), support.supporting == "table"))
show("What has to be so for the carton to come out of the fridge?", set_of(movement, needed).where(
    GoesOutOf(movement=movement, container="fridge"), movement.mover == "carton", Requires(schema=movement, needed=needed)))  # fmt: skip
show("What did nobody say, but follows?", entity(containment).where(IsImplied(schema=containment)))

one, other = variable(Event, system.events), variable(Event, system.events)
alike = set_of(one, other).where(and_(ResemblesEvent(event=one, other=other), one.name < other.name))
print("Which events end in the same change?")
for pair in alike.tolist():
    first, second = pair[one], pair[other]
    print(f"  {first.name} / {second.name}: {counterparts(first, second)}")
