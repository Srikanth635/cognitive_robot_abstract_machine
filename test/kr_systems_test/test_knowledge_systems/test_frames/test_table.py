"""Rooms, several things of a kind, and end states."""

import pytest

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    FrameGenerator,
    InstructionInput,
    KnowledgeBase,
    Lookalike,
)
from kr_systems.knowledge_systems.frames.frame_classes.actions import Placing
from kr_systems.knowledge_systems.frames.frame_classes.designators import Bindings, Designator
from kr_systems.knowledge_systems.frames.frame_classes.entities import DiningTable, Knife, Robot
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import UnknownActionError
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import BreakfastTable, SetTable
from kr_systems.knowledge_systems.frames.frame_classes.scenes import Kitchen
from kr_systems.knowledge_systems.frames.reading.instructions import read_instruction, singular
from kr_systems.knowledge_systems.frames.reading.readers import PatternReader, Vocabulary
from kr_systems.knowledge_systems.frames.reading.requests import Wish

SETTING = {"middle": "Plate", "right": "Knife", "far right": "Spoon", "back right": "Cup"}
SHARED = ("MilkCarton", "BreadBasket", "JamJar")
ROOM = {"Countertop": 10, "DiningTable": 20, "Shelf": 10, "Sink": 5}


def should_be(people):
    """The finished table, written down independently of the scenario frame."""
    seats = {f"seat {n}, {where}": kind for n in range(1, people + 1) for where, kind in SETTING.items()}
    return seats | {f"middle of the table, {n}": kind for n, kind in enumerate(SHARED, start=1)}


# Reading -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "instruction, occasion, details",
    [
        ("Set the table for 2 for breakfast.", "breakfast", {"table": "Table", "people": 2.0}),
        ("lay the dining table for breakfast for three people", "breakfast", {"table": "DiningTable", "people": 3.0}),
        ("set the breakfast table for four", "breakfast", {"table": "Table", "people": 4.0}),
        ("set the table", None, {"table": "Table"}),
    ],
)
def test_wishes(instruction, occasion, details):
    assert read_instruction(instruction) == [Wish(scenario=SetTable, occasion=occasion, details=details)]


def test_several_things_are_several_requests():
    one, two = read_instruction("bring two paper cups to the table")
    assert one.roles["target"] == Designator(kind="PaperCup")
    assert two.roles["target"] == Designator(kind="PaperCup", tag="2")
    joined = read_instruction("pick up 2 knives from the shelf and place them on the table")
    assert [(r.action, r.origin, r.roles["target"].kind) for r in joined] == [(Placing, "Shelf", "Knife")] * 2


@pytest.mark.parametrize(
    "many, one", [("cups", "cup"), ("knives", "knife"), ("glasses", "glass"), ("dishes", "dish"), ("glass", "glass")]
)
def test_singular(many, one):
    assert singular(many) == one


def test_one_hand_holds_one_thing():
    with pytest.raises(UnknownActionError, match="one hand"):
        PatternReader().read(InstructionInput("pick up two cups"), Vocabulary(kinds=(), surfaces=(), occasions=()))


# Several of the same thing -----------------------------------------------------------


def test_bindings_release_individuals():
    bindings, cup = Bindings(), Designator(kind="Cup")
    bindings.bind(cup, "Cup 2")
    assert bindings.is_taken("Cup 2") and bindings.designator("Cup 2") == cup
    bindings.release("Cup 2")
    assert bindings.individual(cup) is None


# Rooms -------------------------------------------------------------------------------


def test_a_room_is_compared_with_what_is_usual():
    kitchen = Kitchen(surfaces=("Countertop", "Sink", "Shelf", "Trolley"))
    assert kitchen.oddities() == ["This Kitchen also has a Trolley.", "This Kitchen has no DiningTable."]
    assert kitchen.storage_for(Knife) == "CutleryTray" and kitchen.storage_for(Robot) is None


# End states ----------------------------------------------------------------------------


def breakfast(people=1):
    goal = BreakfastTable(people=float(people), table=DiningTable())
    return goal, {want.spot: want for want in goal.wanted}


def test_the_goal_frame_describes_the_table():
    goal, wants = breakfast(2)
    assert {spot: want.what.kind for spot, want in wants.items()} == should_be(2)
    assert len({want.what for want in goal.wanted}) == 11


def shown(**things):
    """The frame of a breakfast table for one, with the things that are there, each with its place and spot."""
    views = {place: {"things": []} for place in ROOM}
    for name, (place, spot) in things.items():
        views[place]["things"].append({"name": name, "category": name.split("_")[0], "spot": spot})
    beliefs = Beliefs.from_data({"context": "k", "surfaces": {p: p for p in ROOM}, "robot_at": "Sink", "views": views})
    generator = FrameGenerator(knowledge=KnowledgeBase(describer=Lookalike()))
    picture = generator.understand("set the table for 1 for breakfast", beliefs).representation()
    return picture, picture.of_role("end state")[0]


def test_a_finished_table_is_as_it_should_be():
    done = {f"{kind}_1": ("DiningTable", spot) for spot, kind in should_be(1).items()}
    _, table = shown(**done)
    assert [x.verdict for x in table.expectations] == ["satisfied"]


def test_an_unfinished_table_says_what_belongs_where_and_not_in_which_order():
    picture, table = shown(Cup_1=("Shelf", None))
    wanted = {slot.name: picture.frame(slot.frame) for slot in table.slots if slot.status == "wanted"}
    assert {spot: node.kind for spot, node in wanted.items()} == should_be(1)
    assert wanted["seat 1, back right"].grounding.entity == "Cup_1"
    assert wanted["seat 1, middle"].grounding.entity is None
    (expected,) = table.expectations
    assert (expected.verdict, expected.repair) == ("violated", "any Placing")
    assert not picture.of_role("action") and picture.frame("any Placing").role == "possible action"


def test_what_is_in_place_already_is_taken_first():
    picture, table = shown(Cup_1=("Shelf", None), Cup_2=("DiningTable", "seat 1, back right"))
    assert picture.frame(table.slot("seat 1, back right").frame).grounding.entity == "Cup_2"
