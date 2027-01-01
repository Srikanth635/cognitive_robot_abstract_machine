"""The properties and the semantic digital twin: what it says counts more than what is usual."""

import math
from dataclasses import dataclass, field

import pytest
from kr_systems import FactSource, WorldFact
from krrood.entity_query_language.factories import entity, set_of, variable
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.semantic_annotations import semantic_annotations as twin
from semantic_digital_twin.semantic_annotations.mixins import HasFillLevel, HasRootBody
from semantic_digital_twin.semantic_annotations.qualities.quality import MaterialElasticity
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Color, Scale
from semantic_digital_twin.world_description.inertial_properties import Inertial
from kr_systems.world.world_agent import WorldAgent

from kr_systems.knowledge_systems.properties import (
    NOT_KNOWN,
    About,
    CanHarm,
    IsA,
    Matches,
    MovingAndPlacing,
    Origin,
    PickingUp,
    Pouring,
    Thing,
    Vessel,
)
from kr_systems.knowledge_systems.properties.digital_twin import MaterialOf, Properties, SeenProperties, kind_of, said_of
from kr_systems.knowledge_systems.properties.digital_twin.reading import word_for


@dataclass(eq=False, kw_only=True)
class StateOfAnother(HasRootBody):
    """Such as the one that the frame generator brings along."""

    material: str | None = field(default=None, hash=False)


THINGS = {
    "table": (twin.Table, 0.0, 0.70, (1.2, 0.8, 0.04)),
    "apple_1": (twin.Apple, 0.0, 0.755, (0.07, 0.07, 0.07)),
    "apple_2": (twin.Apple, 0.2, 0.755, (0.07, 0.07, 0.07)),
    "mug_1": (twin.Mug, -0.2, 0.77, (0.09, 0.08, 0.1)),
    "mug_2": (twin.Mug, -0.35, 0.77, (0.09, 0.08, 0.1)),
    "carton": (twin.MilkCarton, 0.35, 0.82, (0.07, 0.07, 0.2)),
}


def paint(annotation, **red_green_blue):
    for shape in annotation.root.visual.shapes:
        shape.color = Color.from_red_green_blue(**red_green_blue)


def add(world, annotation):
    with world.modify_world():
        world.add_semantic_annotation(semantic_annotation=annotation)
    return annotation


@pytest.fixture
def world():
    world = World.create_with_root_body(root_body_name="root")
    for name, (kind, y, z, (length, depth, height)) in THINGS.items():
        kind.create_with_new_body_in_world(
            name=name,
            world=world,
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(y=y, z=z),
            scale=Scale(x=length, y=depth, z=height),
        )
    return world


@pytest.fixture
def at(world):
    return {str(each.name.name): each for each in world.semantic_annotations}


@pytest.fixture(scope="module")
def properties():
    return Properties()


def names(query):
    return {str(each.name.name) for each in query.tolist()}


def test_the_green_apple(world, at, properties):
    paint(at["apple_2"], red=0.3, green=0.7, blue=0.2)
    apple = variable(twin.Apple, world.semantic_annotations)
    assert names(entity(apple).where(properties.of(apple).colour == "green")) == {"apple_2"}
    assert names(entity(apple).where(properties.of(apple).colour == "red")) == {"apple_1"}
    assert properties.of(at["apple_1"]).details("colour").is_assumed
    assert properties.of("Apple").colour == "red", "what is usual stays as it is"


def test_the_steel_mug(world, at, properties):
    note = add(world, SeenProperties(name=PrefixedName(name="seen"), root=at["mug_2"].root))
    mug = variable(twin.Mug, world.semantic_annotations)
    fragile = entity(mug).where(properties.of(mug).fragile == True)
    assert names(fragile) == {"mug_1", "mug_2"}
    with world.modify_world():
        note.note(material="stainless steel")
    assert names(fragile) == {"mug_1"}, "the same query, after somebody looked"
    assert "steel" in properties.of(at["mug_2"]).why("fragile")


def test_together_with_what_cram_asks(world, at, properties):
    mug, table = variable(twin.Mug, world.semantic_annotations), variable(twin.Table, world.semantic_annotations)
    query = set_of(mug, table).where(
        SupportedBy(supported=mug.root, supporting=table.root),
        CanHarm(action=PickingUp, thing=properties.of(mug)),
    )
    assert {str(each[mug].name.name) for each in query.tolist()} == {"mug_1", "mug_2"}


def test_everything_that_is_there(world, at, properties):
    thing = variable(Thing, properties.in_world(world).stored)
    assert set(entity(thing.name).tolist()) == set(THINGS)
    assert names(entity(thing.annotation).where(thing.crushable == True)) == {"apple_1", "apple_2", "carton"}
    assert entity(thing.annotation).where(thing.name == "table").tolist() == [at["table"]]


def test_what_is_measured(at, properties):
    mug, table, apple = (properties.of(at[name]) for name in ("mug_1", "table", "apple_1"))
    assert (mug.length, mug.width, mug.height) == (90, 80, 100) and mug.details("width").origin == Origin.WORLD
    assert table.height == pytest.approx(720), "its top above the floor"
    assert apple.details("density").origin == Origin.WORLD and apple.weight == pytest.approx(0.168, abs=0.002)


def test_what_a_body_weighs(world, at, properties):
    at["mug_1"].root.inertial = Inertial(mass=0.41)
    assert properties.of(at["mug_1"]).weight == 0.41


def test_the_digital_twin_counts_more_than_a_note(world, at, properties):
    mug = at["mug_1"]
    mug.root.inertial = Inertial(mass=0.41)
    paint(mug, red=0.1, green=0.2, blue=0.9)
    add(world, SeenProperties(name=PrefixedName(name="seen"), root=mug.root, colour="red", weight=0.3, sharp=True))
    found = properties.of(mug)
    assert (found.weight, found.colour) == (0.41, "blue")
    assert found.sharp is True, "the digital twin has no place for that"


def test_the_material_can_be_told_from_how_stiff_it_is(world, at, properties):
    bottle = add(world, twin.WineBottle(name=PrefixedName(name="wine"), root=at["mug_1"].root))
    assert said_of(bottle)["material"] == "glass" and properties.of(bottle).details("material").origin == Origin.WORLD
    bottle = add(
        world,
        twin.WineBottle(
            name=PrefixedName(name="flask"), root=at["mug_2"].root, material_elasticity=MaterialElasticity.steel
        ),
    )
    assert properties.of(bottle).material == "steel" and properties.of(bottle).fragile is False
    assert "material" not in said_of(at["apple_1"]), "nothing here is as stiff as an apple"


def test_a_note_counts_more_than_what_the_digital_twin_says_of_every_such_thing(world, at, properties):
    fork = add(world, twin.Fork(name=PrefixedName(name="fork"), root=at["mug_1"].root))
    assert said_of(fork)["material"] == "steel" and "density" in said_of(fork)
    add(world, SeenProperties(name=PrefixedName(name="seen"), root=fork.root, material="plastic"))
    assert said_of(fork)["material"] == "plastic" and "density" not in said_of(fork)
    other = twin.Fork(
        name=PrefixedName(name="other"), root=fork.root, material_elasticity=MaterialElasticity.glass
    )
    assert said_of(add(world, other))["material"] == "glass", "that was said of this one"


@pytest.mark.parametrize(
    "impossible",
    [{"weight": math.nan}, {"weight": -1.0}, {"weight": 2000.0}, {"fill_level": 90.0}, {"fragile": "yes"}, {"sharp": 1.0}, {"capacity": "big"}],
    ids=str,
)
def test_only_the_note_that_cannot_be_is_left_out(world, at, properties, impossible):
    [(name, _)] = impossible.items()
    add(world, SeenProperties(name=PrefixedName(name="seen"), root=at["mug_1"].root, material="steel", **impossible))
    found = properties.of(at["mug_1"])
    assert found.details(name).origin != Origin.WORLD and found.material == "steel"
    assert name not in said_of(at["mug_1"])


def test_the_weight_that_is_noted_of_a_vessel_is_that_of_the_empty_one(world, at, properties):
    add(world, SeenProperties(name=PrefixedName(name="seen"), root=at["mug_1"].root, weight=0.3, fill_level=0.5))
    found = properties.of(at["mug_1"])
    assert found.empty_weight == 0.3
    assert found.weight == pytest.approx(0.3 + 0.5 * found.capacity / 1000)


def test_white_that_nobody_chose_says_nothing(world, at, properties):
    assert "colour" not in said_of(at["apple_1"])
    add(world, SeenProperties(name=PrefixedName(name="seen"), root=at["mug_1"].root, colour="white"))
    assert properties.of(at["mug_1"]).details("colour").origin == Origin.WORLD


def test_notes_of_others_are_read_as_well(world, at, properties):
    add(world, StateOfAnother(name=PrefixedName(name="state"), root=at["mug_1"].root, material="steel"))
    assert properties.of(at["mug_1"]).fragile is False


def test_a_body_called_after_a_substance_is_its_container(world, at, properties):
    milk = add(world, twin.Milk(name=PrefixedName(name="milk"), root=at["carton"].root))
    paint(at["carton"], red=0.1, green=0.2, blue=0.9)
    found = properties.of(milk)
    assert found.kind == "MilkCarton" and found.contents.kind == "Milk"
    assert found.graspable is True and (found.width, found.height, found.colour) == (70, 200, "blue")
    assert properties.of(twin.Milk).kind == "Milk", "the class still stands for the substance"
    assert properties.of(add(world, twin.Salt(name=PrefixedName(name="salt"), root=at["mug_1"].root))).kind == "Shaker"


def test_what_is_called_after_its_contents_is_both(world, at, properties):
    add(world, twin.Milk(name=PrefixedName(name="milk"), root=at["carton"].root))
    thing = variable(HasRootBody, world.semantic_annotations)
    for kind in ("Milk", "Liquid"):
        assert names(entity(thing).where(IsA(thing=thing, kind=kind))) == {"milk"}
    assert names(entity(thing).where(IsA(thing=thing, kind=Vessel))) == {"mug_1", "mug_2", "carton", "milk"}


def test_milk_is_carried_by_its_carton_and_poured_out_of_it(world, at, properties):
    milk = add(world, twin.Milk(name=PrefixedName(name="milk"), root=at["carton"].root))
    said = properties.advice(PickingUp, target=milk)
    assert About.DOES_NOT_SUIT not in {each.about for each in said}
    assert {each.trait for each in said} == {each.trait for each in properties.advice(PickingUp, target=at["carton"])}
    poured = properties.advice(Pouring, substance=milk, source=milk, target=at["mug_1"])
    assert About.DOES_NOT_SUIT not in {each.about for each in poured}
    assert Matches(one=milk, other=at["mug_1"], action=Pouring)()


def test_the_world_stays_as_it_is(world, at, properties):
    before = hash(world), len(world.semantic_annotations), {name: dict(vars(each)) for name, each in at.items()}
    properties.in_world(world)
    properties.advice(MovingAndPlacing, target=at["mug_1"], destination=at["table"])
    assert before == (
        hash(world),
        len(world.semantic_annotations),
        {name: dict(vars(each)) for name, each in at.items()},
    )


def test_kinds():
    expected = {
        twin.WineBottle: "WineBottle", twin.DiningTable: "Table", twin.CounterTop: "Countertop", twin.Bowl: "Bowl", twin.Plate: "Plate",
        twin.SaltContainer: "Vessel", twin.Vase: "Vase", twin.ShelfLayer: "Surface", twin.Fridge: "Furniture", twin.Drawer: "Furniture",
    }  # fmt: skip
    assert {annotation: kind_of(annotation).__name__ for annotation in expected} == expected
    assert kind_of(twin.Door) is None and Properties().of(twin.Door) is NOT_KNOWN


def test_what_people_sit_on_has_no_room_inside():
    assert {kind_of(each).__name__ for each in (twin.Chair, twin.Armchair, twin.Sofa)} == {"Surface"}


def test_the_classes_of_the_digital_twin_are_kinds_as_well(world, at, properties):
    thing = variable(HasRootBody, world.semantic_annotations)
    assert names(entity(thing).where(IsA(thing=thing, kind=twin.Mug))) == {"mug_1", "mug_2"}
    assert names(entity(thing).where(IsA(thing=thing, kind=twin.Container))) == {"mug_1", "mug_2", "carton"}
    assert properties.of("Mug").is_a(twin.Mug) and not properties.of("Bowl").is_a(twin.Mug)


@pytest.mark.parametrize("word", ["ceramic", "porcelain", " Ceramic"])
def test_every_word_for_a_material_finds_it(world, properties, word):
    mug = variable(twin.Mug, world.semantic_annotations)
    assert names(entity(mug).where(MaterialOf(thing=mug) == word)) == {"mug_1", "mug_2"}


def test_what_can_be_grasped_is_an_item_at_least(world, at, properties):
    soup = add(world, twin.TomatoSoup(name=PrefixedName(name="soup"), root=at["mug_1"].root))
    found = properties.of(soup)
    assert found.kind == "Item" and (found.graspable, found.width, found.height) == (True, 80, 100)
    assert "soup" in {thing.name for thing in properties.in_world(world).stored}


@pytest.mark.parametrize("part", [twin.Handle, twin.Door, twin.Rim])
def test_a_part_that_can_be_grasped_is_no_item(part):
    assert kind_of(part) is None


def test_advice_says_when_nothing_is_known_of_a_thing(world, at, properties):
    toaster = add(world, twin.Toaster(name=PrefixedName(name="toaster"), root=at["mug_1"].root))
    assert properties.of(toaster) is NOT_KNOWN
    [said] = [each for each in properties.advice(PickingUp, target=toaster) if each.trait == "graspable"]
    assert said.about is About.NOT_KNOWN and said.thing.name == "toaster"


@pytest.mark.parametrize(
    ("red", "green", "blue", "word"),
    [(0.8, 0.1, 0.1, "red"), (0.2, 0.7, 0.2, "green"), (0.1, 0.2, 0.9, "blue"), (0.9, 0.8, 0.1, "yellow"),
     (0.95, 0.5, 0.05, "orange"), (0.4, 0.25, 0.1, "brown"), (0.5, 0.5, 0.5, "grey"), (0.05, 0.05, 0.05, "black"),
     (0.95, 0.95, 0.94, "white"), (0.9, 0.85, 0.7, "beige")],
)  # fmt: skip
def test_words_for_colours(red, green, blue, word):
    assert word_for(Color.from_red_green_blue(red=red, green=green, blue=blue)) == word


def test_a_whole_kitchen_of_cram(properties):
    from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment

    here = properties.in_world(KitchenEnvironment().create_world())
    thing = variable(Thing, here.stored)
    assert len(entity(thing).where(thing.supporting).tolist()) > 10
    fridge = next(each for each in entity(thing).tolist() if isinstance(each.annotation, twin.Fridge))
    assert fridge.supporting is NOT_KNOWN and fridge.blocking is True
    assert all(
        each.is_known or each.confidence == 0 for one in entity(thing).tolist() for each in one.properties.values()
    )


@dataclass(eq=False, kw_only=True)
class MugWithLevel(twin.Mug, HasFillLevel):
    """One whose level can be measured."""


def test_the_level_that_is_measured_counts_more_than_a_note(world, properties):
    with world.modify_world():
        mug = MugWithLevel.create_with_new_body_in_world(
            name="full", world=world, world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=0.77), scale=Scale(x=0.08, y=0.08, z=0.1)
        )
    add(world, SeenProperties(name=PrefixedName(name="seen"), root=mug.root, fill_level=0.9, material="steel"))
    assert said_of(mug)["fill_level"] == 0.9
    mug.initialize_fill_level(initial_fill=0.5)
    assert properties.of(mug).fill_level == pytest.approx(0.5) and properties.of(mug).material == "steel"


def test_the_world_agent_keeps_what_the_properties_asked(world, at, properties):
    agent = WorldAgent(world=world)
    add(world, SeenProperties(name=PrefixedName(name="seen"), root=at["mug_1"].root, material="steel"))
    assert properties.of(at["mug_1"]).fragile is False
    fact = variable(WorldFact, agent.facts)
    [noted] = entity(fact).where(fact.asked_by == "properties", fact.source == FactSource.NOTED).tolist()
    assert noted.question.name == "material" and noted.holds == "steel"
