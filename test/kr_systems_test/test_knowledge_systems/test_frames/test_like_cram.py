"""Queries over the frames are written and evaluated like those over a world of CRAM."""

import pytest
from krrood.entity_query_language.factories import (
    average,
    entity,
    not_,
    set_of,
    variable,
    variable_from,
)
from krrood.entity_query_language.predicate import HasType
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression

from kr_systems.knowledge_systems.frames import (
    NOT_KNOWN,
    BelongsIn,
    FrameGenerator,
    Frames,
    HasSlot,
    Involves,
    IsA,
    KnowledgeBase,
    KnownAction,
    KnownThing,
    NoSuchName,
    household,
)
from kr_systems.knowledge_systems.frames.frame_classes.actions import PickingUp
from kr_systems.knowledge_systems.frames.frame_classes.applicable_states import APPLICABLE_STATES, HasOpenState
from kr_systems.knowledge_systems.frames.frame_classes.entities import Cup, Glass, Vessel
from kr_systems.knowledge_systems.frames.frame_classes.values import DOES_NOT_APPLY, Mass, MaterialWord


@pytest.fixture(scope="module")
def frames():
    return Frames()


def names(query):
    return {each.name for each in query.tolist()}


def test_a_variable_of_a_class_stands_for_the_frames_of_such_things(frames):
    vessel, thing = variable(Vessel, frames.stored), frames.things()
    found = names(entity(vessel))
    assert {"Cup", "WineGlass", "Kettle"} <= found and not {"Plate", "Pouring", "Fridge"} & found
    assert found == names(entity(thing).where(thing.is_a("Vessel")))
    assert found == names(entity(thing).where(HasType(variable=thing, types_=Vessel)))
    assert names(entity(variable(PickingUp, frames.stored))) == {"PickingUp"}


def test_a_variable_of_a_class_can_be_asked_everything(frames):
    vessel, fridge, action = (variable(kind, frames.stored) for kind in (Vessel, frames.kind("Fridge"), KnownAction))
    assert vessel.weight._type_ is Mass and vessel.material._type_ is MaterialWord  # known before it is evaluated
    assert names(entity(vessel).where(vessel.weight != None, vessel.weight < 0.1)) == {"PaperCup"}
    assert verbalize_expression(entity(vessel).where(vessel.weight < 0.1)).startswith("Find a Vessel whose weight")
    pairs = set_of(vessel, fridge).where(BelongsIn(thing=vessel, place=fridge)).tolist()
    assert "MilkCarton" in {pair[vessel].name for pair in pairs}
    assert names(entity(action).where(Involves(whole=action, part=vessel, role="tool")))


def test_it_is_still_what_is_stored(frames):
    cup = frames.frame("Cup")
    assert isinstance(cup, KnownThing) and isinstance(cup, Vessel) and not isinstance(cup, Glass)
    assert type(cup) is KnownThing and cup.usual("weight").confidence < 1


def test_a_class_can_stand_where_a_name_can(frames):
    thing, action = frames.things(), frames.actions()
    assert frames.frame(Cup) is frames.frame("Cup") and frames.kind("Cup") is Cup
    for with_class, with_name in (
        (thing.is_a(Vessel), thing.is_a("Vessel")),
        (IsA(frame=thing, kind=Vessel), IsA(frame=thing, kind="Vessel")),
        (thing.belongs_in(frames.kind("Fridge")), thing.belongs_in("Fridge")),
    ):
        assert names(entity(thing).where(with_class)) == names(entity(thing).where(with_name)) != set()
    assert names(entity(action).where(action.causes("broken", of=Cup))) == names(
        entity(action).where(action.causes("broken", of="Cup"))
    )
    with pytest.raises(NoSuchName):
        frames.kind("Fidge")


def test_what_nobody_has_said_is_none(frames):
    thing = frames.things()
    unknown, known = (
        names(entity(thing).where(thing.single_use == None)),
        names(entity(thing).where(thing.single_use != None)),
    )  # noqa: E711
    assert {"Pot", "Apple"} <= unknown and "PaperCup" in known
    assert not unknown & known and unknown | known == names(entity(thing))
    assert NOT_KNOWN == None and DOES_NOT_APPLY == None  # noqa: E711
    assert NOT_KNOWN == DOES_NOT_APPLY and NOT_KNOWN != "red" and not NOT_KNOWN == False  # noqa: E712
    assert average(entity(thing.weight).where(thing.weight != None)).tolist()[0] > 0  # noqa: E711


def test_a_slot_can_be_a_condition_by_itself(frames):
    thing = frames.things()
    thrown_away = names(entity(thing).where(thing.single_use))
    assert thrown_away == names(entity(thing).where(thing.single_use == True))  # noqa: E712
    assert names(entity(thing).where(not_(thing.single_use))) == names(entity(thing)) - thrown_away


def test_a_variable_over_a_collection(frames):
    thing = frames.things()
    part = variable_from(thing.parts)
    pairs = set_of(thing, part).where(part.has_slot("open")).tolist()
    assert ("Jar", "ScrewCap") in {(pair[thing].name, pair[part].name) for pair in pairs}


def test_whether_a_property_applies_at_all(frames):
    thing = frames.things()
    found = names(entity(thing).where(thing.has_slot("open")))
    assert {"Fridge", "Jar", "Book"} <= found and not {"Mug", "Plate"} & found
    assert found == names(entity(thing).where(HasSlot(frame=thing, slot="open")))
    assert frames.frame("Pouring").has_slot("target") and not frames.frame("Mug").has_slot("target")
    assert frames.frame("Mug").has_slot("weight") and not frames.frame("Water").has_slot("weight")
    said = verbalize_expression(entity(thing).where(HasSlot(frame=thing, slot="open")))
    assert said == "Find a KnownThing such that it has a slot 'open'"
    with pytest.raises(NoSuchName, match="weight"):
        entity(thing).where(thing.has_slot("wieght")).tolist()


def test_a_state_is_no_kind_of_thing(frames):
    thing = frames.things()
    for wrong in ("HasOpenState", HasOpenState):
        with pytest.raises(NoSuchName, match=r'has_slot\("open"\)'):
            entity(thing).where(thing.is_a(wrong)).tolist()
    assert not set(APPLICABLE_STATES) & {each.name for each in frames.stored}


def test_the_same_with_one_answer(frames):
    knowledge = KnowledgeBase(describer=household())
    shown = frames.in_answer(
        FrameGenerator(knowledge=knowledge).understand("put the milk carton into the fridge").representation()
    )
    vessel = variable(Vessel, shown.stored)
    assert names(entity(vessel)) == {"MilkCarton"}
    assert names(entity(vessel).where(vessel.has_slot("open"))) == {"MilkCarton"}
