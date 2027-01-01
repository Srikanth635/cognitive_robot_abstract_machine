"""
What can be asked of the frames, written like queries over a world of CRAM: variables of classes, and predicates between them.  A few
predicates do for actions, things, events, rooms and stories alike::

    python example_asking.py
"""

from krrood.entity_query_language.factories import (
    count,
    entity,
    not_,
    set_of,
    variable,
    variable_from,
)
from krrood.entity_query_language.query.query import SetOf
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression

from kr_systems.knowledge_systems.frames import (
    BelongsIn,
    CallsFor,
    Causes,
    CouldGoIn,
    Enables,
    Frames,
    HasSlot,
    Involves,
    IsA,
    IsFixed,
    KnownAction,
    KnownEvent,
    KnownFrame,
    KnownThing,
    Precedes,
    Requires,
)
from kr_systems.knowledge_systems.frames.frame_classes.entities import Cutlery, Plate, Surface, Vessel


def queries(frames: Frames) -> dict:
    anything, thing = variable(KnownFrame, frames.stored), variable(KnownThing, frames.stored)
    vessel, plate, cutlery = (variable(kind, frames.stored) for kind in (Vessel, Plate, Cutlery))
    action, other = variable(KnownAction, frames.stored), variable(KnownAction, frames.stored)
    event, place = variable(KnownEvent, frames.stored), variable(Surface, frames.stored)
    # Those that are only described in a file have no class to import
    fridge, drawer, falling, pouring = (
        variable(frames.kind(name), frames.stored) for name in ("Fridge", "Drawer", "Falling", "Pouring")
    )
    step, later = variable_from(action.steps), variable_from(action.steps)
    state = frames.states()
    breaks = falling.chance_of("broken", of=vessel)
    return {
        # Attributes, and the frames before and after
        "Which vessels are never heavier than a kilogram, not even full?": entity(vessel).where(
            vessel.weight.high != None, vessel.weight.high < 1  # noqa: E711
        ),
        "Which vessels need much care when they are washed?": entity(vessel).where(vessel.washing_care == "much"),
        "What comes in something made of glass?": entity(thing).where(thing.kept_in.material == "glass"),
        "What is always of wood, and not only usually?": entity(thing).where(
            thing.material == "wood", IsFixed(frame=thing, slot="material")
        ),
        "What is thrown away after use?": entity(thing).where(thing.single_use == True),
        "Which actions free the hand?": entity(action).where(
            action.before.robot.hand_empty == False, action.after.robot.hand_empty == True
        ),
        # Predicates between two of them
        "Which things of cardboard belong in the fridge?": entity(thing).where(
            thing.material == "cardboard", BelongsIn(thing=thing, place=fridge)
        ),
        "Where are plates kept?": entity(place).where(BelongsIn(thing=plate, place=place)),
        "Where else could a plate go?": entity(place).where(
            CouldGoIn(thing=plate, place=place), not_(BelongsIn(thing=plate, place=place))
        ),
        "What can be open or closed, and is usually closed?": entity(thing).where(
            HasSlot(frame=thing, slot="open"), thing.open == False
        ),
        "What is used to clean something, and where is that kept?": set_of(action, thing, thing.location).where(
            Causes(frame=action, state="clean"), Involves(whole=action, part=thing, role="tool")
        ),
        "Which vessels break in more than half of their falls?": set_of(vessel, breaks).where(breaks > 0.5),
        # The same predicates for whatever there is
        "Where does a milk carton play a part, be it a situation, a story or a table?": entity(anything).where(
            Involves(whole=anything, part="MilkCarton")
        ),
        "What makes something dirty, be it done or just happening?": entity(anything).where(
            Causes(frame=anything, state="clean", value=False)
        ),
        "What has to be so for an action that depends on a weight?": set_of(action, state).where(
            Requires(frame=action, state=state), state.mentions("weight")
        ),
        # What makes what possible, and what comes after what
        "Which actions make pouring possible?": entity(action).where(Enables(first=action, then=pouring)),
        "What is so after one action and needed for another, of the same drawer?": set_of(action, state, other).where(
            Causes(frame=action, state=state, of=drawer), Requires(frame=other, state=state, of=drawer)
        ),
        "What is done after something has happened?": set_of(event, action).where(CallsFor(frame=event, other=action)),
        "What is dipped in and lifted out later?": set_of(step, later).where(
            IsA(frame=step, kind="Dipping"), IsA(frame=later, kind="Lifting"), Precedes(first=step, then=later)
        ),
        # What EQL has of its own
        "In how many actions does each piece of cutlery play a part?": set_of(cutlery, count(action))
        .where(Involves(whole=action, part=cutlery))
        .grouped_by(cutlery),
        verbalize_expression(cleans := entity(action).where(Causes(frame=action, state="clean"))): cleans,
        # The short forms, which find the same
        "Which things of cardboard belong in the fridge, asked in short?": entity(thing := frames.things()).where(
            thing.belongs_in("Fridge"), thing.material == "cardboard"
        ),
    }  # fmt: skip


if __name__ == "__main__":
    for question, query in queries(Frames()).items():
        print(f"\n{question}")
        for found in query.evaluate():
            print(f"  {', '.join(map(str, found.values())) if isinstance(query, SetOf) else found}")
