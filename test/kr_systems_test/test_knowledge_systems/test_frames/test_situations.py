"""What is going on, worked out from a believed world alone."""

import copy
import dataclasses
import json
import pathlib

import pytest

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    EventInput,
    ExampleDescriber,
    FrameGenerator,
    InstructionInput,
    KnowledgeBase,
    Lookalike,
    ModelDescriber,
    ModelReader,
    TextInput,
)
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import DescriberError, UnknownSituationError
from kr_systems.knowledge_systems.frames.knowledge.checks import check_situation
from kr_systems.knowledge_systems.frames.knowledge.explaining import explain
from kr_systems.knowledge_systems.frames.language.contracts import LanguageModel

MORNING = json.loads((pathlib.Path(__file__).parents[4] / "kr_systems" / "demos" / "frames" / "example_morning.json").read_text())
SIT = [{"name": "person 1", "at": "table_1"}]


def morning(people=(), visit="monday", without=(), **changes):
    data = copy.deepcopy(MORNING) | {"people": people if people is None else list(people), "visit": visit}
    table = data["views"]["table_1"]
    table["things"] = [thing for thing in table["things"] if thing["name"] not in without]
    for thing in table["things"]:
        thing["state"] |= changes
    return Beliefs.from_data(data)


def generator(describer=None):
    return FrameGenerator(knowledge=KnowledgeBase(describer=describer or ExampleDescriber()))


def going_on(beliefs, known=None):
    return (known or generator()).recognise(beliefs).representation().going_on


def test_a_believed_world_alone_gives_a_situation_with_reasons():
    known = generator()
    understanding = known.recognise(morning())
    shown = understanding.representation()
    assert understanding.problem is None and shown.goals == ()
    found, frame = shown.going_on, shown.of_role("situation")[0]
    assert found.frame == frame.id == "BreakfastFinished"
    assert frame.lineage == ("BreakfastFinished", "MealFinished", "Situation")
    assert "nobody is at the table" in found.because and "there is jam on the table" in found.because
    assert "there is no milk on the table" in found.against
    fillers = {shown.frame(s.frame).grounding.entity for s in frame.slots if s.name.startswith("used_dishes")}
    assert fillers == {"plate_1", "plate_2", "cup_1"}
    rejected = {other.kind: other.why_not for other in found.runners_up}
    assert rejected["BreakfastInProgress"] == "nobody is at the table"
    assert found.usually_wanted == (
        "make the room cleared, which is 0% there",
        "make the room tidy, which is 0% there",
    )
    json.dumps(shown.to_data())


def test_without_a_sign_of_breakfast_it_is_just_a_meal():
    assert going_on(morning(without=["jam_1"])).frame == "MealFinished"
    assert going_on(morning(used=False, without=["jam_1"])).frame == "TableLaid"


def test_what_nobody_looked_at_is_worth_finding_out():
    found = going_on(morning(people=None))
    question = next(q for q in found.to_find if q.terminal == "people_at_table")
    outcomes = {question.if_so.split()[0], question.if_not.split()[0]}
    assert outcomes == {"BreakfastFinished", "BreakfastInProgress"}


def test_it_switches_when_somebody_sits_down():
    known = generator()
    assert going_on(morning(), known).before is None
    found = going_on(morning(SIT), known)
    assert (found.before, found.frame, found.next) == ("BreakfastFinished", "BreakfastInProgress", "BreakfastFinished")
    assert going_on(morning(SIT), known).before is None  # still the same


def test_an_empty_kitchen_is_no_finished_breakfast():
    beliefs = Beliefs(context="flat 7", surfaces={"t": "DiningTable"}, people=[], views={})
    understanding = generator().recognise(beliefs)
    assert "nothing to tell what is going on" in understanding.problem
    assert understanding.representation().going_on is None


def test_the_situation_is_shown_with_an_instruction_or_an_event_as_well():
    known = generator()
    shown = known.understand(InstructionInput("bring the cup to the sink"), morning()).representation()
    assert shown.goals and shown.going_on.frame == "BreakfastFinished"
    glass = {"name": "glass_1", "category": "Glass", "features": {"width": 70, "height": 120, "has_handle": False}}
    data = {
        "context": "flat 8",
        "surfaces": {"shelf_1": "Shelf", "sink_1": "Sink"},
        "views": {"shelf_1": {"things": [glass]}},
    }
    shown = known.understand(EventInput("the glass fell off the shelf"), Beliefs.from_data(data)).representation()
    assert shown.going_on.frame == "MishapHappened"  # as likely as the glass broke
    broken = next(s for s in shown.frame("MishapHappened").slots if s.name == "broken_things")
    assert broken.confidence == 0.8


# Learning ------------------------------------------------------------------------------


def test_what_a_situation_looks_like_is_learned_by_room():
    known = generator()
    slots = lambda context: known.knowledge.slots(known.knowledge.situation("BreakfastFinished"), context)  # noqa: E731
    before = slots("flat 7")["milk"]
    for day in range(6):
        known.recognise(morning(visit=f"day {day}")).representation()
    known.learn()
    after = slots("flat 7")["milk"]
    assert before.typical is True and after.typical is False  # they have no milk here
    assert slots("elsewhere")["milk"].confidence != after.confidence
    assert going_on(morning(visit="later"), known).fit > going_on(morning()).fit
    assert "observations in flat 7" in explain(known.knowledge, "BreakfastFinished", "flat 7")


def test_what_comes_next_is_learned():
    known = generator()
    for day in range(4):
        going_on(morning(visit=f"{day}, early", without=["jam_1"], used=False), known)
        going_on(morning(visit=f"{day}, late"), known)
    known.learn()
    after = known.knowledge.slots(known.knowledge.situation("TableLaid"), "flat 7")["next"]
    assert after.typical == "BreakfastFinished"


def test_a_person_can_say_what_it_is():
    known = generator()
    understanding = known.recognise(morning(SIT))
    understanding.is_situation("BreakfastFinished")
    found = understanding.representation().going_on
    assert (found.frame, found.because[0]) == ("BreakfastFinished", "somebody said so")
    with pytest.raises(UnknownSituationError):
        understanding.is_situation("Nonsense")


def test_situations_are_saved(tmp_path):
    known = generator()
    groceries(known)
    known.learn()
    known.knowledge.save(tmp_path / "learned.json")
    loaded = KnowledgeBase.load(tmp_path / "learned.json", Lookalike())
    assert "GroceriesArrived" in loaded.situations
    assert loaded.slots(loaded.situation("GroceriesArrived"), "flat 7") == known.knowledge.slots(
        known.knowledge.situation("GroceriesArrived"), "flat 7"
    )


# New situations ------------------------------------------------------------------------


def groceries(known):
    bag = {"name": "bag_1", "category": "GroceryBag", "features": {"width": 60, "height": 400, "has_handle": True}}
    surfaces = {"worktop_1": "Countertop", "table_1": "DiningTable"}
    data = {"context": "flat 7", "surfaces": surfaces, "views": {"worktop_1": {"things": [bag]}}}
    return known.recognise(Beliefs.from_data(data))


def test_a_frame_is_asked_for_when_none_fits():
    known = generator()
    shown = groceries(known).representation()
    assert shown.going_on.frame == "GroceriesArrived"
    assert any("GroceriesArrived is a new situation (handwritten)" in line for line in shown.new)
    assert "nobody knows where such things are kept" in groceries(generator(Lookalike())).problem


class Canned(LanguageModel):
    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def answer(self, prompt, schema):
        self.prompts.append(str(prompt))
        return self.answers.pop(0)


def test_a_model_describes_a_situation_under_contract():
    example = ExampleDescriber()._situations[0]
    good = {k: v for k, v in json.loads(json.dumps(dataclasses.asdict(example))).items() if k != "origin"}
    bad = good | {"next": "Nothing", "aims": ["shiny"]}
    model = Canned(bad, good)
    knowledge = KnowledgeBase(describer=ModelDescriber(model=model))
    (described,) = knowledge.describer.describe_situation(knowledge, ("bag_1 is on worktop_1",))
    assert described.origin == "model" and described.name == "GroceriesArrived"
    assert "bag_1 is on worktop_1" in model.prompts[0]
    assert "cannot come next" in model.prompts[1] and "shiny is not a known state" in model.prompts[1]
    with pytest.raises(DescriberError):
        ModelDescriber(model=Canned(bad, bad, bad)).describe_situation(knowledge, ())


@pytest.mark.parametrize("change", [{"kind": "Item", "given": "target.nonsense == True"}, {"name": "Bad Name"}])
def test_a_wrong_terminal_is_noticed(change):
    example = ExampleDescriber()._situations[0]
    terminals = (dataclasses.replace(example.terminals[0], **change),)
    assert check_situation(generator().knowledge, dataclasses.replace(example, terminals=terminals))


# The room and the sort of input --------------------------------------------------------


def room_with(*surfaces, context="flat 7", room=None):
    return Beliefs(context=context, room=room, surfaces={f"{s} 1": s for s in surfaces}, people=[])


def recognised_room(beliefs, known=None):
    shown = (known or generator()).recognise(beliefs).representation()
    return shown.of_role("scene")[0].kind, shown


@pytest.mark.parametrize(
    "surfaces, room",
    [
        (("Countertop", "Sink", "Shelf"), "Kitchen"),
        (("DiningTable", "Shelf"), "DiningRoom"),
        (("CoffeeTable", "Sofa", "DiningTable"), "LivingRoom"),
        (("Washbasin", "Shelf"), "Bathroom"),
        (("Pond",), "Scene"),
        (("WashingMachine",), "LaundryRoom"),
    ],
)
def test_a_room_is_recognised_by_its_surfaces(surfaces, room):
    kind, shown = recognised_room(room_with(*surfaces))
    assert kind == room
    said = [*shown.assumptions, *shown.remarks]
    assert any(f"I took the room to be a {room}" in s or "do not recognise this sort of room" in s for s in said)


def test_a_caller_can_still_say_what_room_it_is():
    kind, shown = recognised_room(room_with("DiningTable", "Shelf", room="Kitchen"))
    assert kind == "Kitchen" and not shown.assumptions


def test_what_a_room_has_is_learned():
    known = generator()
    kitchen = known.knowledge.scene("Kitchen")
    before = known.knowledge.expected_surfaces(kitchen, "elsewhere")
    for flat in range(4):
        recognised_room(room_with("Countertop", "Sink", "Trolley", context=f"flat {flat}"), known)
    known.learn()
    after = known.knowledge.expected_surfaces(kitchen, "elsewhere")
    assert "Trolley" not in before and after["Trolley"].typical is True
    assert after["DiningTable"].typical is False and before["DiningTable"].typical is True


@pytest.mark.parametrize(
    "text, sort",
    [
        ("bring the cup to the table", "instruction"),
        ("wipe the used table", "instruction"),
        ("put the cup on the shelf, then go to the sink", "instruction"),
        ("tidy up", "instruction"),
        ("set the table for 2 for breakfast", "instruction"),
        ("the cup fell off the table", "event"),
        ("somebody spilled milk on the table", "event"),
        ("I put the cup on the shelf", "event"),
        ("the table is dirty", "scenario"),
        ("two people want breakfast", "scenario"),
        ("the milk is gone and the sink is dirty", "scenario"),
        ("the cup on the table is dirty", "scenario"),
        ("the glass broke and the table is dirty", "event"),
        ("the table is dirty and wipe the table", "scenario"),
    ],
)
def test_the_sort_of_input_is_recognised(text, sort):
    data = json.loads(json.dumps(MORNING))
    assert generator().understand(text, Beliefs.from_data(data)).representation().input == sort


def test_a_model_can_tell_the_sort_of_input():
    model = Canned({"sort": "event"})
    given = ModelReader(model=model).sort(TextInput("oh no, my cup"), None)
    assert given == EventInput("oh no, my cup") and "oh no, my cup" in model.prompts[0]
