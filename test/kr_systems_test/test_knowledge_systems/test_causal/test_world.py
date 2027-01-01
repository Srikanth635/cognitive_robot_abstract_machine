"""What the digital twin has measured counts before what is usual."""

import math

import pytest

from kr_systems.knowledge_systems.causal import CannotTakePart, CausalError, Known, Quantity, Scale, compare
from kr_systems.knowledge_systems.causal.digital_twin import CausalSystem
from kr_systems.knowledge_systems.causal.words import SourceOfNumber
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.semantic_annotations import Mug, Table
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale as BoxScale
from semantic_digital_twin.world_description.inertial_properties import Inertial
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body


@pytest.fixture
def scene():
    """A table, and a slender carton on it of which somebody can say how heavy it is."""
    world, root = World(), Body(name=PrefixedName(name="root"))

    def box(name, *size):
        x, y, z = size
        return Body(name=PrefixedName(name=name), collision=ShapeCollection(shapes=[Box(scale=BoxScale(x=x, y=y, z=z))]))

    table, carton = box("table", 1, 1, 0.1), box("carton", 0.07, 0.07, 0.2)
    with world.modify_world():
        for body in (table, carton):
            world.add_connection(connection=FixedConnection(parent=root, child=body))
        for each in (made := (Table(root=table), Mug(root=carton))):
            world.add_semantic_annotation(semantic_annotation=each)
    return made


def weighs(thing, mass):
    with thing._world.modify_world():
        thing.root.inertial = Inertial(mass=mass)


@pytest.mark.parametrize("by_body", [False, True])
def test_what_is_measured_counts_before_what_is_usual(scene, by_body):
    table, carton = scene
    weighs(carton, 5.0)
    model = CausalSystem().model_of("PickUpAction", object=carton.root if by_body else carton)
    [soon] = model.explain()
    heavy = soon.fact("object weight")
    assert (heavy.value, heavy.known) == ("heavy", Known.OBSERVED) and heavy.is_unusual
    reading = model.readings["object weight"]
    assert (reading.number, reading.source) == (5.0, SourceOfNumber.WORLD)
    assert soon.value_of("lift result") == "stays", "with the usual effort it is not lifted"
    assert model.what_if(lift_effort="high").is_success


def test_what_nobody_measured_stays_as_usual(scene):
    _, carton = scene
    model = CausalSystem().model_of("PickingUp", object=carton)
    assert model.readings == {}
    assert model.explain()[0].fact("object weight").known is Known.ASSUMED


def test_whoever_asks_about_another_case_is_told_of_that_one(scene):
    _, carton = scene
    weighs(carton, 5.0)
    model = CausalSystem().model_of("PickingUp", object=carton)
    assert model.explain(object_weight="light")[0].value_of("object weight") == "light"
    assert model.what_if(object_weight="light").value_of("lift result") == "comes away"


def test_each_thing_has_its_own_numbers(scene):
    table, carton = scene
    placing = CausalSystem().model_of("Placing", object=carton, support=table)
    assert placing.told == {"object shape": "narrow base", "object in hand": "straight", "support slope": "level"}


def test_a_run_keeps_what_was_measured_and_whose_words_it_rests_on(scene):
    _, carton = scene
    weighs(carton, 5.0)
    model = CausalSystem().model_of("PickingUp", object=carton)
    compare(model, source="a test", lift_result="stays")
    [run] = model.runs
    assert run.observed == {"object weight": "heavy", "lift result": "stays"}
    assert run.rests_on == (model.variable("object weight").scale.said_by,)


def test_a_number_that_was_set_says_what_was_chosen():
    model = CausalSystem().model_of("Placing")
    [reading] = model.tell(quantity=Quantity.LOWERING_SPEED, number=0.4, source="the plan")
    assert reading.value == model.told["lowering speed"] == "fast"
    assert model.tell(quantity=Quantity.LOWERING_SPEED, number=0.01, source="somebody else") == [], "the first one counts"
    assert model.tell(quantity=Quantity.TURNING_SPEED, number=1.0, source="the plan") == [], "it does not matter here"


@pytest.mark.parametrize("role", ["hand", "object"])
def test_nobody_plays_a_part_that_the_digital_twin_rules_out(scene, role):
    with pytest.raises(CannotTakePart) as refused:
        CausalSystem().model_of("PickingUp", **{role: scene[0]})
    assert (refused.value.role, refused.value.is_a) == (role, Table.__name__)


def test_a_scale_gives_each_word_its_numbers():
    scale = Scale(quantity=Quantity.MASS, starts={"heavy": 1.5, "light": 0.0}, said_by="a test")
    assert [scale.word_for(number=each) for each in (-1, 0, 1.4, 1.5, 9)] == ["light", "light", "light", "heavy", "heavy"]
    assert (scale.intervals["heavy"].least, scale.intervals["heavy"].below) == (1.5, math.inf)
    with pytest.raises(CausalError):
        Scale(quantity=Quantity.MASS, starts={"heavy": 1.5, "light": 1.5}, said_by="a test")


def test_every_scale_speaks_of_a_variable_in_the_library():
    system = CausalSystem()
    for name, entry in system._scales["scales"].items():
        assert {*entry["answer"]} == {each.name for each in system.model_of(name).variables if each.scale is not None}
