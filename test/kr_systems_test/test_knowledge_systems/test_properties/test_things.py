"""What is usual, what follows from it, and what happens to both when the world says something else."""

import dataclasses

import pytest

from kr_systems import Happening
from kr_systems.knowledge_systems.properties import (
    ACTIONS,
    DISPOSITIONS,
    DOES_NOT_APPLY,
    NOT_KNOWN,
    Apple,
    Bottle,
    Bowl,
    Breaking,
    Layer,
    Milk,
    MilkCarton,
    Mug,
    NoSuchName,
    NotComparable,
    Origin,
    Plate,
    Properties,
    PropertyError,
    Table,
    Thing,
)
from kr_systems.knowledge_systems.properties.deriving import QUANTITIES, WORDS
from kr_systems.knowledge_systems.properties.materials import materials
from kr_systems.knowledge_systems.properties.property import Usual
from kr_systems.knowledge_systems.properties.things import LAID_OUT, kind_called, property_names


def test_an_apple_is_red_unless_the_world_says_that_it_is_green():
    usual, green = Apple(name="Apple"), Apple(name="apple_2", colour="green")
    assert usual.colour == "red" and usual.details("colour").origin == Origin.ASSUMED
    assert usual.details("colour").confidence < 1 and usual.details("colour").chances["green"] > 0
    assert green.colour == "green" and green.details("colour").origin == Origin.WORLD
    assert green.details("colour").confidence == 1 and not green.details("colour").is_assumed
    assert green.weight == usual.weight, "nothing else was said"


def test_what_follows_from_the_material_changes_with_it():
    usual, steel = Mug(name="Mug"), Mug(name="mug_3", material="steel")
    assert usual.brittle is True and usual.fragile is True and usual.heatable is False
    assert steel.brittle is False and steel.fragile is False and steel.heatable is True
    assert steel.colour == "silver" and steel.weight < usual.weight and steel.density > usual.density
    assert "steel" in steel.why("fragile") and steel.capacity == usual.capacity


def test_what_the_world_says_counts_more_than_what_follows():
    tough = Mug(name="mug_4", fragile=False)
    assert tough.brittle is True and tough.fragile is False and "world" in tough.why("fragile")
    assert not any(each.trait == "fragile" for each in tough.dispositions)
    odd = Mug(name="mug_5", material="steel", colour="red", weight=0.5)
    assert odd.colour == "red" and odd.weight == 0.5


def test_a_material_that_nobody_knows():
    mug = Mug(name="mug_6", material="bamboo")
    assert mug.material == "bamboo" and mug.brittle is NOT_KNOWN and mug.fragile is NOT_KNOWN
    assert mug.weight == Mug(name="Mug").weight
    assert mug.details("weight").confidence < Mug(name="Mug").details("weight").confidence


def test_other_words_for_a_material():
    assert Mug(name="m", material="stainless steel").material == "steel"
    assert Mug(name="m", material="Porcelain").fragile is True


def test_larger_things_hold_and_weigh_more():
    usual, large = Bowl(name="Bowl"), Bowl(name="bowl_1", length=240, width=240, height=100)
    assert large.capacity > usual.capacity and large.weight > usual.weight and large.opening_width > usual.opening_width
    assert large.details("capacity").origin == Origin.DERIVED
    assert large.grip_width == usual.grip_width, "the rim is as thick as before"
    small = Table(name="t", length=600, width=400)
    assert small.weight == Table(name="Table").weight, "a table is not solid"


def test_the_weight_of_a_solid_follows_from_its_density():
    apple = Apple(name="a", length=80, width=80, height=80, density=0.94)
    assert apple.weight == pytest.approx(0.94 * 0.512 * 0.524, rel=0.01)


def test_a_mug_without_its_handle_is_held_around_its_body():
    mug = Mug(name="m", has_handle=False)
    assert mug.grip_width == mug.width and Mug(name="Mug").grip_width < 20


def test_mixtures_of_materials_are_weighed():
    """Glass plates are brittle too, so a plate is more surely brittle than it is ceramic times how surely ceramic is brittle."""
    plate = Plate(name="Plate")
    ceramic = plate.details("material").confidence * materials()["ceramic"].usual("brittle").confidence
    assert ceramic < plate.details("brittle").confidence < 1
    assert Bottle(name="b", material="glass").fragile is True and Bottle(name="Bottle").fragile is False
    assert Bottle(name="b", material="glass").weight > 5 * Bottle(name="Bottle").weight


def test_what_makes_no_sense_and_what_nobody_said():
    milk = Milk(name="Milk")
    assert milk.width is DOES_NOT_APPLY and milk.width == None and milk.pourable is True
    assert milk.fragile is False and Mug(name="Mug").fill_level is NOT_KNOWN


def test_wrong_words_are_told():
    mug = Mug(name="Mug")
    with pytest.raises(NoSuchName, match="weight"):
        _ = mug.wieght
    with pytest.raises(NoSuchName, match="green"):
        _ = mug.colour == "gren"
    with pytest.raises(NotComparable):
        _ = mug.weight < mug.width
    for wrong in ({"colour": "gren"}, {"weight": "heavy"}, {"has_handle": "yes"}, {"width": mug.weight}):
        with pytest.raises(PropertyError):
            Mug(name="m", **wrong)


OF_NO_SINGLE_MATERIAL = {"Egg", "Cookie", "Flower", "Noodles", "Candy", "Soap"}
LEFT_OPEN = {(kind, trait) for kind in ("Candy", "Soap") for trait in ("fragile", "crushable", "rollable", "tippable")}
"""A sweet can be hard or soft, and soap a bar or a liquid."""


@pytest.mark.parametrize("kind", LAID_OUT, ids=lambda kind: kind.__name__)
def test_what_is_usual_makes_sense(kind):
    thing = kind(name=kind.__name__)
    for name in property_names():
        usual, found = kind.usual(name), thing.details(name)
        assert sum(usual.chances.values()) <= 1.0001 or name in QUANTITIES
        assert 0 <= found.confidence <= 1 and found.because and found.layer in tuple(Layer)
        assert found.is_known == (found.origin is not None) == (found.confidence > 0)
        assert all(each in thing.properties for each in found.rests_on)
        if name in QUANTITIES and found.is_known and usual.low is not None:
            assert usual.low <= usual.value <= usual.high
    if thing.material is not DOES_NOT_APPLY:
        assert thing.details("material").value in materials() or kind.__name__ in OF_NO_SINGLE_MATERIAL
        assert set(thing.details("material").chances) <= set(materials())
    if thing.capacity != None:
        assert thing.capacity * 1000 < thing.length * thing.width * thing.height, "it cannot hold more than its size"
        assert thing.opening_width <= thing.length
    for trait in (each.trait for each in DISPOSITIONS):
        assert getattr(thing, trait) in (True, False) or (kind.__name__, trait) in LEFT_OPEN, f"{trait} is left open"


def test_every_disposition_has_its_trait():
    traits = [name for name in property_names() if Thing.usual(name).layer == Layer.DISPOSITION]
    assert sorted(traits) == sorted(each.trait for each in DISPOSITIONS)
    for each in DISPOSITIONS:
        assert {condition.property for condition in each.rests_on} <= set(property_names())
        if each.is_hazard:
            assert each.brought_out_by and each.brought_out_by <= {*Happening}
            assert any(role.undergoes & each.brought_out_by for action in ACTIONS for role in action.roles)
        else:
            names = {role.name for role in each.affords.roles}
            assert each.bearer_role in names and each.trigger_role in names | {"vessel", "utensil"}


def test_what_things_are_disposed_to():
    properties = Properties()
    written = "Mug Glass Bowl Bottle MilkCarton Pot Plate Spoon Apple Table Countertop Floor Water Milk".split()

    def with_(trait):
        return {thing.name for thing in map(properties.of, written) if getattr(thing, trait)}

    assert with_("fragile") == {"Mug", "Glass", "Bowl", "Plate"}
    assert with_("fillable") == {"Mug", "Glass", "Bowl", "Bottle", "MilkCarton", "Pot"}
    assert with_("supporting") == {"Plate", "Table", "Countertop", "Floor"}
    assert with_("pourable") == {"Water", "Milk"} and with_("rollable") == {"Apple"}
    assert with_("drivable") == {"Floor"} and with_("blocking") == {"Table", "Countertop"}
    assert with_("tippable") == {"Bottle", "MilkCarton"} and with_("heatable") == {"Pot", "Spoon"}
    assert MilkCarton(name="c").crushable is True


CAME_FROM_THE_FRAMES = {
    ("staining", True): "Coffee Tea Juice Wine Sauce Strawberry Mustard Ketchup Smoothie HotChocolate",
    ("flammable", True): "Oil",
    ("slippery", True): "Oil DishSoap OilBottle Soap Shampoo",
    ("sticky", True): "Honey Jam Dough Candy Syrup Lemonade PeanutButter JamJar",
    ("meltable", True): "Butter Candy",
    (
        "fragile",
        True,
    ): "Mug WineGlass CasseroleDish Teapot WineBottle OilBottle SugarBowl Shaker Vase Egg Cookie Lamp Flower Phone Window Noodles Carafe PotLid PanLid Jar Cup Glass Bowl Jug Plate",
    (
        "heatproof",
        True,
    ): "Mug Pot Pan BakingTray CasseroleDish Kettle Teapot OvenMitt AluminiumFoil PotLid PanLid Cup Bowl",
    ("fragile", False): "PaperCup WaterBottle SoapBottle SprayBottle MeasuringCup",
    ("heatproof", False): "PaperCup Glass",
    ("absorbent", True): "PaperTowel Napkin Cloth Towel",
    ("crushable", True): "Banana Tomato Avocado Peach Berry Strawberry",
    ("hard", False): "Pillow Blanket",
    ("rollable", True): "Watermelon",
    ("foaming", True): "Broth HotChocolate Milk",
    ("permeable", True): "BreadBasket",
}
"""All that the frame generator said of its things before.  Only a bottle is another matter, since here it is usually one of plastic."""


@pytest.mark.parametrize("trait, value", CAME_FROM_THE_FRAMES)
def test_what_the_frames_said_before_is_known_here(trait, value):
    properties = Properties()
    for name in CAME_FROM_THE_FRAMES[trait, value].split():
        assert getattr(properties.of(name), trait) is value, name


def test_what_does_not_follow_can_be_said_of_a_kind():
    lamp = kind_called("Lamp")
    assert lamp(name="Lamp").brittle is False and lamp(name="Lamp").fragile is True
    assert [type(each) for each in lamp(name="Lamp").hazards].count(Breaking) == 1
    assert lamp(name="lamp_1", material="fabric").fragile is False, "it was said of lamps of the usual material"
    assert lamp(name="lamp_1", fragile=False).fragile is False


def test_new_materials():
    towel = kind_called("Towel")(name="towel", material="cotton")
    assert towel.material == "fabric" and towel.flammable is True and towel.absorbent is True
    assert Mug(name="mug", material="aluminum").heatable is True
    assert Mug(name="Mug").heatproof is True and Mug(name="mug", material="plastic").heatproof is False


def test_a_paste_has_no_shape_and_does_not_run():
    honey, dough = kind_called("Honey")(name="Honey"), kind_called("Dough")(name="Dough")
    assert honey.pourable is True and dough.pourable is False and dough.width is DOES_NOT_APPLY
    assert kind_called("cup") is Mug


def test_a_size_means_what_it_means_in_the_frame_generator():
    knife, mug, pan = (kind_called(name)(name=name) for name in ("Knife", "Mug", "Pan"))
    assert knife.width < 30 < 150 < knife.length, "the width is what is across, and the length what is longest"
    assert mug.length > mug.width and pan.length > 1.5 * pan.width, "the handle counts for the length only"
    with pytest.raises(NoSuchName, match="shorter side is called width"):
        _ = mug.depth


def test_a_handle_does_not_make_a_vessel_hold_more():
    usual = Mug(name="Mug")
    with_handle = Mug(name="m", length=140, width=usual.width, height=usual.height)
    without = Mug(name="m", length=usual.width, width=usual.width, height=usual.height)
    assert with_handle.capacity == without.capacity == pytest.approx(usual.capacity)


def test_the_weight_is_with_whatever_is_in_it():
    nobody_looked, empty, full = Mug(name="Mug"), Mug(name="e", fill_level=0), Mug(name="f", fill_level=1)
    assert empty.weight == empty.empty_weight == full.empty_weight
    assert full.weight == pytest.approx(full.empty_weight + full.capacity / 1000)
    assert nobody_looked.weight.low <= empty.weight and nobody_looked.weight.high >= full.weight
    assert nobody_looked.details("weight").confidence < empty.details("weight").confidence
    assert Mug(name="w", weight=0.7).weight == 0.7 and Mug(name="w", weight=0.7).empty_weight == empty.empty_weight
    assert Apple(name="Apple").empty_weight is DOES_NOT_APPLY


def test_what_is_full_is_known_only_if_the_world_says_how_full():
    assert Mug(name="Mug").full is NOT_KNOWN
    assert Mug(name="f", fill_level=0.95).full is True and Mug(name="h", fill_level=0.5).full is False
    assert Mug(name="f", fill_level=1).fillable is True, "it still is something to pour into, once it is empty"


def test_what_a_model_was_asked_once_says_so():
    bread = kind_called("Bread")(name="Bread")
    assert bread.details("length").origin == Origin.SUGGESTED and "claude" in bread.details("length").said_by
    assert Mug(name="Mug").details("length").said_by is None


@pytest.mark.parametrize("kind", ["Plate", "PotLid", "PanLid", "Cloth", "Apple"])
def test_something_of_the_usual_size_weighs_what_is_usual(kind):
    usual = kind_called(kind)
    sizes = {name: usual.usual(name).value for name in ("length", "width", "height")}
    assert usual(name="it", **sizes).weight == pytest.approx(usual.usual("weight").value)


def test_a_larger_plate_weighs_more_and_a_density_that_is_said_counts():
    usual = Plate(name="Plate")
    larger = Plate(name="larger", length=2 * usual.length, width=2 * usual.width, height=usual.height)
    assert larger.weight == pytest.approx(4 * usual.weight)
    assert Apple(name="it", length=100, width=100, height=100, density=1.0).weight == pytest.approx(0.524)


def test_the_usual_words_of_a_kind_are_never_more_than_all_of_them():
    said = [kind.usual(name) for kind in LAID_OUT for name in (*WORDS, "material")]
    assert all(sum(each.chances.values()) <= 1 + 1e-9 for each in said)


def test_a_model_is_relied_on_less_than_what_was_written_here():
    said = Usual(value=True, confidence=0.9)
    assert dataclasses.replace(said, said_by="a model").reliance < said.reliance == said.confidence
