"""Queries over the properties are written and evaluated like those over a world of CRAM."""

import subprocess
import sys

import pytest
from krrood.entity_query_language.factories import (
    average,
    contains,
    entity,
    not_,
    set_of,
    variable,
    variable_from,
)
from krrood.entity_query_language.predicate import HasType
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression

from kr_systems.knowledge_systems.properties import (
    Action,
    Affordance,
    Affords,
    Breaking,
    CanHarm,
    Containment,
    HasDisposition,
    IsA,
    Mass,
    Matches,
    NoSuchName,
    PickingUp,
    Placing,
    Pouring,
    Properties,
    Thing,
    Vessel,
)


@pytest.fixture(scope="module")
def properties():
    return Properties()


def names(query):
    return {each.name for each in query.tolist()}


def test_a_variable_of_a_class_stands_for_such_things(properties):
    vessel, thing = variable(Vessel, properties.stored), properties.things()
    found = names(entity(vessel))
    assert {"Mug", "Glass", "Bowl", "Bottle", "MilkCarton", "Pot", "Teapot"} <= found and "Plate" not in found
    assert found == names(entity(thing).where(HasType(variable=thing, types_=Vessel)))
    assert (
        found
        == names(entity(thing).where(IsA(thing=thing, kind="Vessel")))
        == names(entity(thing).where(thing.is_a(Vessel)))
    )
    assert names(entity(variable(PickingUp, properties.stored))) == {"PickingUp"}
    assert names(entity(variable(properties.kind("milk carton"), properties.stored))) == {"MilkCarton"}


def test_properties_are_attributes(properties):
    vessel = variable(Vessel, properties.stored)
    assert vessel.weight._type_ is Mass and vessel.fragile._type_ is bool
    query = entity(vessel).where(vessel.weight < 0.1)
    assert names(query) == {"Bottle", "MilkCarton", "WaterBottle", "SoapBottle", "SprayBottle", "PaperCup", "Shaker", "Cereal"}
    assert verbalize_expression(query) == "Find a Vessel whose weight is less than 0.1"
    assert average(entity(vessel.weight)).tolist()[0] > 0


def test_yes_or_no(properties):
    thing = properties.things()
    fragile = names(entity(thing).where(thing.fragile == True))
    assert (
        fragile
        == names(entity(thing).where(thing.fragile))
        == names(entity(thing).where(HasDisposition(thing=thing, disposition=Breaking)))
    )
    assert names(entity(thing).where(not_(thing.fragile))) == names(entity(thing)) - fragile


def test_what_is_not_known_or_does_not_apply_is_none(properties):
    thing = properties.things()
    assert {"Water", "Milk"} <= names(entity(thing).where(thing.weight == None))
    assert not {"Water", "Milk"} & names(entity(thing).where(thing.weight != None))
    assert not {"Water", "Milk"} & names(entity(thing).where(thing.weight != None, thing.weight > 0))


def test_two_things_at_once(properties):
    one, other = properties.things(), properties.things()
    pairs = set_of(one, other).where(Matches(one=one, other=other, action=Placing, role="target")).tolist()
    found = {(pair[one].name, pair[other].name) for pair in pairs}
    assert ("Mug", "Table") in found and ("Apple", "Plate") in found
    assert not {("Table", "Floor"), ("Mug", "Bowl"), ("Milk", "Table")} & found
    pairs = set_of(one, other).where(one.fragile == True, other.fragile == True, one.weight != None, other.weight != None, one.weight < other.weight)
    assert ("Glass", "Plate") in {(pair[one].name, pair[other].name) for pair in pairs.tolist()}


def test_matching_works_both_ways(properties):
    milk, bowl, mug = (properties.of(name) for name in ("Milk", "Bowl", "Mug"))
    for one, other in ((milk, bowl), (bowl, milk), (mug, milk)):
        assert Matches(one=one, other=other, action="Pouring")()
    assert not Matches(one=mug, other=bowl, action="Pouring")(), "something has to be poured"
    assert not Matches(one=milk, other=milk)()


def test_things_and_actions_together(properties):
    action, thing = variable(Action, properties.stored), variable(Thing, properties.stored)
    assert names(entity(action).where(CanHarm(action=action, thing=properties.of("Apple")))) == {
        "PickingUp", "Placing", "Cutting", "MovingAndPickingUp", "MovingAndPlacing",
    }, "where the hand closes on it, or it is let go or pressed"  # fmt: skip
    pairs = set_of(action, thing).where(CanHarm(action=action, thing=thing, because="tippable")).tolist()
    assert {pair[action].name for pair in pairs} == {"Placing", "MovingAndPlacing", "Cutting", "Wiping"}, "where it is let go or pushed"
    assert (
        {pair[thing].name for pair in pairs} == names(entity(thing).where(thing.tippable)) >= {"Bottle", "MilkCarton"}
    )
    pairs = set_of(action, thing).where(Affords(thing=thing, action=action)).tolist()
    found = {(pair[action].name, pair[thing].name) for pair in pairs}
    assert {("Pouring", "Milk"), ("MovingAndPlacing", "Table"), ("Navigating", "Floor")} <= found
    assert ("Pouring", "Plate") not in found
    assert names(entity(action).where(action.brings_out("tippable"))) == {"Placing", "MovingAndPlacing", "Cutting", "Wiping"}


def test_into_the_details(properties):
    thing = properties.things()
    hazard = variable_from(thing.hazards)
    pairs = set_of(thing, hazard).where(contains(hazard.care, "by the handle")).tolist()
    hot_or_sharp = names(entity(thing).where(thing.heatable)) | names(entity(thing).where(thing.wounding))
    assert {pair[thing].name for pair in pairs} == hot_or_sharp >= {"Pot", "Spoon", "Blender"}
    each = properties.all_properties()
    unsure = entity(each).where(each.layer == "visual", each.origin == "assumed", each.confidence < 0.5).tolist()
    assert ("Mug", "colour") in {(one.thing.name, one.name) for one in unsure}
    affordance = properties.affordances()
    found = entity(affordance.bearer).where(affordance.task == "Pouring", affordance.bearer_role == "target")
    assert "Bowl" in names(found) and isinstance(properties.of("Bowl").affordances[0], Affordance)


def test_of_works_with_a_variable(properties):
    name = variable(str, ["Mug", "Pot"])
    assert entity(name).where(properties.of(name).fragile == True).tolist() == ["Mug"]


def test_slips_are_told(properties):
    thing = properties.things()
    for wrong in (
        lambda: thing.wieght < 1, lambda: thing.colour == "gren", lambda: thing.is_a("Mugg"),
        lambda: HasDisposition(thing=thing, disposition="fragil"), lambda: Affords(thing=thing, action="Cooking"),
        lambda: Affords(thing=thing, action=Pouring, role="item"),
    ):  # fmt: skip
        with pytest.raises(NoSuchName):
            entity(thing).where(wrong()).tolist()


def test_it_can_be_said_in_english(properties):
    thing, other = properties.things(), properties.things()
    said = verbalize_expression(entity(thing).where(HasDisposition(thing=thing, disposition=Containment)))
    assert said == "Find a Thing such that it has the disposition Containment"
    for condition in (
        Affords(thing=thing, action=Pouring), Matches(one=thing, other=other), CanHarm(action=Placing, thing=thing),
        IsA(thing=thing, kind=Vessel),
    ):  # fmt: skip
        assert verbalize_expression(entity(thing).where(condition)).startswith("Find a Thing")


def test_it_stands_by_itself():
    """No other knowledge system is loaded, and no world."""
    code = "import sys; from kr_systems.knowledge_systems import properties; print([m for m in sys.modules if m.startswith(('kr_systems.knowledge_systems.', 'semantic_digital_twin')) and not m.startswith('kr_systems.knowledge_systems.properties')])"
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env={"PYTHONPATH": ":".join(sys.path)}
    )
    assert done.stdout.strip() == "[]"
