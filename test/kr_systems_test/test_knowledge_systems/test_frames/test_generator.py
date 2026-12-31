"""The frame generator from outside: what goes in, what comes out, and which entities it is about."""

import dataclasses
import json
import pathlib
import re

import pytest

from kr_systems.knowledge_systems import frames
from kr_systems.knowledge_systems.frames import (
    Beliefs,
    EventInput,
    ExampleDescriber,
    FrameGenerator,
    InstructionInput,
    KnowledgeBase,
    Lookalike,
    ModelDescriber,
    ScenarioInput,
)
from kr_systems.knowledge_systems.frames.frame_classes.events import Chance
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import ContractError
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import SetTable
from kr_systems.knowledge_systems.frames.knowledge.checks import check_event
from kr_systems.knowledge_systems.frames.language.contracts import LanguageModel
from kr_systems.knowledge_systems.frames.reading.requests import Fact, Happened, Wish
from kr_systems.knowledge_systems.frames.reading.statements import read_event, read_scenario

STATUSES = {"observed", "stated", "inferred", "default", "given", "wanted", "open", "unknown"}


def world(robot_at="table_1", held=None, **views):
    """As another program would send it, with its own names for everything."""
    return json.loads(
        json.dumps(
            {
                "context": "flat 7",
                "surfaces": {"table_1": "DiningTable", "shelf_left": "Shelf", "shelf_right": "Shelf", "sink": "Sink"},
                "robot_at": robot_at,
                "held": held,
                "views": {place: {"things": things} for place, things in views.items()},
            }
        )
    )


def cup(name, **features):
    return {"name": name, "category": "Cup", "features": {"width": 80, "height": 95, "has_handle": True} | features}


def generator(describer=None):
    return FrameGenerator(knowledge=KnowledgeBase(describer=describer or ExampleDescriber()))


def understand(text, data, kind=InstructionInput, describer=None):
    return generator(describer).understand(kind(text), Beliefs.from_data(data))


def grounding(text, data, thing="Cup"):
    return understand(text, data).representation().frame(thing).grounding


# The boundary --------------------------------------------------------------------------


def test_the_generator_does_not_know_the_kitchen():
    for path in pathlib.Path(frames.__file__).parent.rglob("*.py"):
        assert "minsky_kitchen" not in path.read_text(), path


CONNECTIONS = {"digital_twin", "coraplex"}
"""What connects the frames to the rest of CRAM.  None of the layers may use it."""
LAYERS = ["frame_classes", "boundary", "language", "knowledge", "writing", "reading", "mind", "asking"]


def test_every_folder_depends_only_on_those_before_it():
    root = pathlib.Path(frames.__file__).parent
    assert {p.name for p in root.iterdir() if (p / "__init__.py").exists()} == {*LAYERS, *CONNECTIONS}
    for number, layer in enumerate(LAYERS):
        for path in (root / layer).glob("*.py"):
            used = set(re.findall(r"from kr_systems\.knowledge_systems\.frames\.(\w+)[\w.]* import", path.read_text())) - {layer}
            assert used <= set(LAYERS[:number]), path


def test_a_malformed_world_is_refused():
    with pytest.raises(ContractError):
        Beliefs.from_data({"context": "k", "surfaces": {}, "walls": "x"})


def test_without_a_world_it_is_an_ordinary_kitchen():
    shown = generator().understand(InstructionInput("pour the milk into the bowl")).representation()
    assert shown.problem is None and shown.goals == ("Pouring",)
    assert [node.kind for node in shown.of_role("action")] == ["Pouring", "PickingUp", "Navigating", "Navigating"]


# The picture ---------------------------------------------------------------------------


def test_actions_are_shown_with_before_and_after():
    shown = understand("bring the cup to the table", world(sink=[cup("cup_17")])).representation()
    assert "Cup.location: Sink becomes DiningTable" in shown.frame("Placing").changes
    needs = {x.sentence: x.repair for x in shown.frame("Placing").expectations}
    assert needs["the target is in the hand"] == "PickingUp"
    assert shown.frame("Cup").slot("width").status == "observed"
    assert shown.frame("Cup").slot("weight").status == "default"


def test_new_frames_are_kept_and_used_again():
    maker = generator()
    first = maker.understand(InstructionInput("pour the milk into the bowl")).representation()
    again = maker.understand(InstructionInput("pour the milk into the bowl")).representation()
    assert any(new.startswith("Pouring is a new action") for new in first.new) and not again.new


# Grounding -----------------------------------------------------------------------------


def test_the_only_one_is_meant():
    found = grounding("bring the cup to the table", world(sink=[cup("cup_17")]))
    assert (found.entity, found.certainty, found.others) == ("cup_17", "the only one", ())


def test_what_is_not_there_stays_as_an_assumption():
    shown = understand("bring the cup to the table", world()).representation()
    assert shown.frame("Cup").grounding.entity is None and shown.frame("Cup").grounding.certainty == "assumed"
    assert shown.frame("Cup").slot("weight").value == 0.3


def test_the_cup_is_ambiguous_and_a_cup_is_not():
    two = world(sink=[cup("cup_17"), cup("cup_18")])
    found = grounding("bring the cup to the table", two)
    assert (found.entity, found.certainty, found.others) == ("cup_17", "ambiguous", ("cup_18",))
    assert "cup_17, cup_18" in understand("bring the cup to the table", two).representation().questions[0]
    assert grounding("bring a cup to the table", two).certainty == "chosen"


def test_being_near_does_not_tell_which_is_meant_but_being_said_does():
    spread = world(robot_at="sink", sink=[cup("near")], shelf_left=[cup("far")])
    assert (found := grounding("bring the cup to the table", spread)).entity == "near"
    assert found.certainty == "ambiguous" and "in front of the robot" in found.reason
    found = grounding("bring the cup from the left shelf to the table", spread)
    assert (found.entity, found.certainty, found.reason) == ("far", "chosen", "it is where it was said to be")


def test_what_is_in_the_hand_is_meant():
    held = world(held=cup("mine"), sink=[cup("other")])
    assert grounding("put the cup on the table", held).entity == "mine"


def test_a_general_word_fits_a_special_thing():
    assert grounding("bring the vessel to the table", world(sink=[cup("cup_17")]), "Vessel").entity == "cup_17"


def test_two_surfaces_of_a_kind_are_told_apart():
    shown = understand("go to the right shelf", world()).representation()
    assert shown.frame("Navigating").slot("target").frame == "Shelf2"
    assert shown.frame("Shelf2").grounding.entity == "shelf_right"
    assert "fits no other" in shown.frame("Shelf2").grounding.reason


def test_a_surface_can_be_ambiguous_as_well():
    understanding = understand("bring the cup to the shelf", world(sink=[cup("cup_17")]))
    shown = understanding.representation()
    assert (shown.frame("Shelf").grounding.certainty, shown.problem) == ("ambiguous", None)
    assert shown.questions[0] == "Which Shelf is meant: shelf_left, shelf_right? I would take shelf_left."
    assert understand("go to a shelf", world()).representation().frame("Shelf").grounding.certainty == "chosen"
    understanding.ground("Shelf", "shelf_right")
    shown = understanding.representation()
    assert shown.frame("Placing").slot("destination").frame == "Shelf2" and not shown.questions
    assert shown.frame("Shelf2").grounding.certainty == "given"


def test_nothing_is_believed_of_a_surface_that_is_not_clear():
    problem = understand("the shelf is dirty", world(), ScenarioInput).representation().problem
    assert "shelf_left, shelf_right" in problem


def test_where_something_was_tells_which_surface_is_meant():
    data = world(shelf_right=[cup("cup_17")])
    shown = understand("the cup fell off the shelf", data, EventInput).representation()
    assert shown.problem is None and shown.frame("Falling").slot("origin").frame == "Shelf2"


def test_a_surface_is_never_called_the_only_one_if_there_are_two():
    data = world(shelf_right=[cup("cup_17")])
    shelf = understand("pick up the cup", data).representation().frame("Shelf2").grounding
    assert (shelf.certainty, shelf.reason, shelf.others) == ("chosen", "cup_17 is there", ("shelf_left",))
    shelf = understand("pick up the cup from the shelf", data).representation().frame("Shelf2").grounding
    assert (shelf.certainty, shelf.reason) == ("chosen", "of these, only it has a Cup")
    table = understand("go to the table", data).representation().frame("DiningTable").grounding
    assert (table.certainty, table.reason) == ("the only one", "there is no other DiningTable")


# Scenarios and events ------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, part",
    [
        ("The cup is on the shelf.", Fact(kind="Cup", slot="location", value="Shelf")),
        ("there is a paper cup on the table", Fact(kind="PaperCup", slot="location", value="Table")),
        ("the table is dirty", Fact(kind="Table", slot="clean", value=False)),
        ("the milk carton is not open", Fact(kind="MilkCarton", slot="open", value=False)),
        ("the stove is hot", Fact(kind="Stove", slot="hot", value=True)),
        ("two people want breakfast", Wish(scenario=SetTable, occasion="breakfast", details={"people": 2.0})),
        ("it is time for dinner", Wish(scenario=SetTable, occasion="dinner")),
        ("the cup fell off the table", Happened(event="Falling", nouns={"": "Cup", "off": "Table"}, clause="")),
    ],
)
def test_scenarios_say_what_is_the_case(text, part):
    (read,) = read_scenario(text)
    assert read == (part if not isinstance(part, Happened) else Happened(**vars(part) | {"clause": text}))


@pytest.mark.parametrize(
    "text, event, nouns",
    [
        ("Somebody spilled milk on the table!", "Spilling", {"": "Milk", "on": "Table"}),
        ("the cup was moved to the sink", "Moving", {"": "Cup", "to": "Sink"}),
        ("a guest dropped the glass", "Falling", {"": "Glass"}),
        ("the glass broke", "Breaking", {"": "Glass"}),
        ("somebody took the cup from the shelf", "Vanishing", {"": "Cup", "from": "Shelf"}),
        ("the jug has been moved to the shelf by the child", "Moving", {"": "Jug", "to": "Shelf"}),
    ],
)
def test_events_are_taken_apart(text, event, nouns):
    (read,) = read_event(text)
    assert (read.event, read.nouns) == (event, nouns)


def test_a_broken_thing_is_not_used():
    data = world(sink=[cup("cup_1") | {"state": {"broken": True}}, cup("cup_2")])
    assert grounding("bring the cup to the table", data).entity == "cup_2"


def test_chances_have_to_make_sense():
    falling = KnowledgeBase(describer=Lookalike()).events["Falling"]
    broken, spilled = falling.possible

    def problems(possibility):
        described = dataclasses.replace(falling, name="Tumbling", possible=(possibility,))
        return " ".join(check_event(KnowledgeBase(describer=Lookalike()), described, "Tumbling"))

    assert not problems(broken) and not problems(spilled)
    assert "empty" in problems(dataclasses.replace(spilled, chances=(Chance(kind="Item", confidence=0.5),)))
    assert "between 0 and 1" in problems(dataclasses.replace(broken, chances=(Chance(kind="Item", confidence=5.0),)))
    assert "at least one" in problems(dataclasses.replace(broken, chances=()))
    assert "Shelf is not a known Item" in problems(
        dataclasses.replace(broken, chances=(Chance(kind="Shelf", confidence=0.5),))
    )


def test_the_robot_can_know_what_somebody_else_did():
    shown = understand("somebody opened the milk carton", world(), EventInput).representation()
    assert shown.frame("MilkCarton").slot("open").value is True and not shown.goals


def test_what_nobody_can_repair_is_said():
    shown = understand("somebody spilled milk on the table", world(), EventInput, Lookalike()).representation()
    assert shown.problem is None and not shown.goals
    assert "I cannot see to it that the surface is clean again" in shown.remarks[-1]


def test_a_new_word_becomes_a_slot():
    maker = generator()
    shown = maker.understand(ScenarioInput("the cup is hot"), Beliefs.from_data(world())).representation()
    assert shown.frame("Cup").slot("hot").value is True and "hot" in maker.knowledge.slots(maker.knowledge.kind("Item"))
    assert "has no payload" in understand("the cup is payload", world(), ScenarioInput).representation().problem


def test_a_model_can_describe_an_event(tmp_path):
    class Canned(LanguageModel):
        def __init__(self):
            self.prompts = []

        def answer(self, prompt, schema):
            self.prompts.append(prompt)
            unfilled = {"typical": None, "confidence": 0.0}
            clean = {"kind": "Surface", "name": "clean", "yes_or_no": True, "unit": None, "transient": False}
            clean["is_sign"] = False
            slot = "destination.clean" if len(self.prompts) > 1 else "destination.tidy"
            return {
                "name": "Splashing",
                "summary": "A liquid falls in drops.",
                "roles": [
                    {"name": "target", "kind": "Vessel", "prepositions": [""]} | unfilled,
                    {
                        "name": "destination",
                        "kind": "Surface",
                        "prepositions": ["on"],
                        "typical": None,
                        "confidence": 0.0,
                    },
                ],
                "new_slots": [clean],
                "before": [{"slot": slot, "holds": "True"}],
                "after": [{"slot": slot, "holds": "False"}],
                "possible": [],
                "expectations": [],
                "traits": [{"name": "leaves_stains", "value": True, "confidence": 0.5, "unit": None, "because": ""}],
            }

    model = Canned()
    maker = generator(ModelDescriber(model=model))
    shown = maker.understand(EventInput("the jug splashed on the table"), Beliefs.from_data(world())).representation()
    assert shown.frame("Splashing").origin == "model" and shown.frame("DiningTable").slot("clean").value is False
    assert shown.frame("Splashing").slot("leaves_stains").use == "background"
    assert "has no slot tidy" in str(model.prompts[1])
    path = tmp_path / "learned.json"
    maker.knowledge.save(path)
    assert KnowledgeBase.load(path, Lookalike()).learned_events == maker.knowledge.learned_events


# What comes out ------------------------------------------------------------------------


@pytest.mark.parametrize("kind", [InstructionInput, ScenarioInput, EventInput])
def test_nonsense_gives_a_picture_with_a_problem(kind):
    understanding = understand("colourless green ideas", world(), kind)
    shown = understanding.representation()
    assert shown.problem and shown.goals == () and shown.input == kind.name


def test_the_caller_can_say_which_one():
    understanding = understand("bring the cup to the table", world(sink=[cup("cup_17"), cup("cup_18")]))
    understanding.ground("Cup", "cup_18")
    shown = understanding.representation()
    assert shown.frame("Cup").grounding.certainty == "given" and not shown.questions
    assert shown.frame("Cup").grounding.entity == "cup_18"
    for thing, entity in (("Bowl", "cup_18"), ("Cup", "cup_99")):
        with pytest.raises(ContractError):
            understanding.ground(thing, entity)


@pytest.mark.parametrize(
    "kind, text",
    [
        (InstructionInput, "pour the milk into the bowl"),
        (InstructionInput, "set the table for 2 for breakfast"),
        (InstructionInput, "bring the cup to the left shelf, then bring the glass to the table"),
        (ScenarioInput, "the table is dirty. three people want dinner"),
        (EventInput, "somebody spilled milk on the table"),
    ],
)
def test_a_picture_is_complete_and_changes_nothing(kind, text):
    understanding = understand(text, world(sink=[cup("cup_17")]), kind)
    shown = understanding.representation()
    assert shown.problem is None and understanding.representation() == shown
    json.dumps(shown.to_data())
    ids = {node.id for node in shown.frames}
    assert len(ids) == len(shown.frames)
    for node in shown.frames:
        for slot in node.slots:
            assert slot.status in STATUSES
            assert slot.frame is None or slot.frame in ids, (node.id, slot)
            assert (slot.status == "unknown") == (slot.value is None and slot.frame is None), (node.id, slot)
        assert node.serves is None or node.serves in ids
        assert all(x.repair is None or x.repair in ids for x in node.expectations)
    assert set(shown.goals) <= ids


def test_an_action_is_shown_with_how_it_is_usually_done():
    shown = generator().understand("pour the milk into the bowl").representation()
    pouring = shown.frame("Pouring")
    hold, tilt, _ = pouring.steps
    assert tilt.action == "Tilting" and "tilt" in tilt.words
    assert {role.name: role.frame for role in tilt.roles} == {
        "target": pouring.slot("source").frame, "over": pouring.slot("target").frame,
    }  # fmt: skip
    assert hold.action == "Holding" and "usually done like this" in str(shown)
    assert (pouring.slot("amount").value, pouring.slot("amount").unit) == (200.0, "ml")
    assert shown.frame("Bowl").slot("capacity").value == 500.0


def test_a_fact_counts_until_something_else_is_seen():
    maker = generator()
    told = maker.understand(ScenarioInput("the cup is on the left shelf"), Beliefs.from_data(world()))
    assert told.representation().frame("Cup").slot("location").status == "stated"
    shown = maker.understand(InstructionInput("bring the cup to the table")).representation()
    assert shown.frame("Navigating").slot("target").frame == shown.frame("Cup").slot("location").frame
    seen = world(robot_at="shelf_left", shelf_left=[], sink=[cup("cup_17")])
    shown = maker.understand(InstructionInput("bring the cup to the table"), Beliefs.from_data(seen)).representation()
    assert shown.frame("Cup").grounding.entity == "cup_17"


def test_nothing_in_it_tells_anybody_what_to_do_next():
    """It provides frames.  Whoever acts decides what to do, and how."""
    assert not {"pursue", "proposal", "tell"} & {*vars(frames.Understanding), *vars(frames.FrameGenerator)}
