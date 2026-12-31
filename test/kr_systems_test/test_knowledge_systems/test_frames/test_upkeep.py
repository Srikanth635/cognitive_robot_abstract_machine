"""A knowledge base that grows: duplicates, frames that cover two cases, history and questions."""

import dataclasses
import random

import pytest

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    ExampleDescriber,
    FrameGenerator,
    InstructionInput,
    KnowledgeBase,
    Lookalike,
)
from kr_systems.knowledge_systems.frames.frame_classes.actions import PickingUp
from kr_systems.knowledge_systems.frames.frame_classes.generated import Goal
from kr_systems.knowledge_systems.frames.knowledge.base import Default, Description, Origin
from kr_systems.knowledge_systems.frames.knowledge.conflicts import SameFrame
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence
from kr_systems.knowledge_systems.frames.knowledge.explaining import explain
from kr_systems.knowledge_systems.frames.knowledge.queries import QueryError, find
from kr_systems.knowledge_systems.frames.knowledge.upkeep import Upkeep


def described(name, parent="Vessel", serves=(), **slots):
    defaults = {slot: Default(value=value, confidence=0.5) for slot, value in slots.items()}
    return Description(
        name=name, parent=parent, summary=f"A {name}.", origin=Origin.MODEL, defaults=defaults, serves=serves
    )


MUG = described("Mug", serves=("drinking",), width=84.0, height=98.0, has_handle=True)


def knowing(*descriptions, describer=None):
    knowledge = KnowledgeBase(describer=describer or ExampleDescriber())
    for description in descriptions:
        knowledge.learn_kind(description)
    return knowledge


def believed(*things):
    data = {
        "context": "flat 7",
        "surfaces": {"table": "DiningTable", "shelf": "Shelf"},
        "robot_at": "table",
        "views": {"shelf": {"things": list(things)}},
    }
    return Beliefs.from_data(data)


def thing(name, category, **features):
    return {"name": name, "category": category, "features": features}


# Duplicates ------------------------------------------------------------------------------


def test_two_names_for_one_thing_are_merged():
    knowledge = knowing(MUG)
    knowledge.record(Evidence(kind="Mug", slot="weight", value=0.32, context="flat 7"))
    assert list(Upkeep(knowledge=knowledge).duplicates()) == [("Mug", "Cup")]
    assert Upkeep(knowledge=knowledge).look_after() == ["Mug: merged into Cup."]
    assert "Mug" not in knowledge.learned_kinds and knowledge.kind("Mug") is knowledge.kind("Cup")
    assert [e.value for e in knowledge.sightings("Cup", "weight")] == [0.32]
    assert not Upkeep(knowledge=knowledge).problems()


def test_the_old_name_is_still_understood(tmp_path):
    generator = FrameGenerator(knowledge=knowing(MUG))
    beliefs = believed(thing("mug_1", "Mug", width=84.0, height=98.0, has_handle=True))
    shown = generator.understand(InstructionInput("bring the mug to the table"), beliefs).representation()
    assert shown.frame("Mug").grounding.entity == "mug_1"
    generator.look_after()
    shown = generator.understand(InstructionInput("bring the mug to the table")).representation()
    assert shown.frame("Cup").grounding.entity == "mug_1"  # in the world it knew already
    shown = generator.understand(InstructionInput("bring the cup to the table"), beliefs).representation()
    assert shown.frame("Cup").grounding.entity == "mug_1"  # and in a new one
    generator.knowledge.save(tmp_path / "learned.json")
    assert KnowledgeBase.load(tmp_path / "learned.json", Lookalike()).canonical("Mug") == "Cup"


def test_everything_that_refers_to_a_merged_frame_follows():
    knowledge = knowing(MUG)
    generator = FrameGenerator(knowledge=knowledge)
    generator.understand(InstructionInput("pour the milk into the bowl")).representation()
    pouring = knowledge.learned_actions["Transferring"]
    target = dataclasses.replace(pouring.roles[0], typical="Mug", confidence=0.5)
    knowledge.learned_actions["Transferring"] = dataclasses.replace(pouring, roles=(target, *pouring.roles[1:]))
    knowledge.learned_kinds["Mug"] = MUG
    knowledge.usual_fillers = [dataclasses.replace(u, filler="Mug") for u in knowledge.usual_fillers]
    knowledge.merge("Mug", "Cup")
    assert knowledge.learned_actions["Transferring"].roles[0].typical == "Cup"
    assert {u.filler for u in knowledge.usual_fillers} == {"Cup"}
    assert knowledge.learned_kinds == {} or "Mug" not in knowledge.learned_kinds


def test_names_are_followed_through_several_merges():
    knowledge = knowing(MUG, dataclasses.replace(MUG, name="Teacup"))
    knowledge.merge("Teacup", "Mug")
    knowledge.merge("Mug", "Cup")
    assert knowledge.canonical("Teacup") == knowledge.canonical("Mug") == "Cup"


@pytest.mark.parametrize(
    "other",
    [
        described("Vase", serves=("decorating",), width=84.0, height=98.0, has_handle=True),
        described("Ladle", serves=("drinking",), width=84.0, height=300.0, has_handle=True),
        described("Thing"),
    ],
)
def test_what_differs_or_is_hardly_known_is_no_duplicate(other):
    knowledge = knowing(other)
    if other.name == "Thing":  # it has the slots of a Vessel, which say nothing
        assert knowledge.slots(knowledge.kind("Thing"))["width"].typical is None
    assert not [pair for pair in Upkeep(knowledge=knowledge).duplicates() if other.name in pair]


def test_a_person_decides_what_nobody_else_can():
    generator = FrameGenerator(knowledge=knowing(MUG, describer=Lookalike()))
    assert generator.look_after() == []
    (question,) = generator.questions
    assert question.question == "Is Mug just another name for Cup? Nothing I know tells them apart."
    generator.look_after()
    assert len(generator.questions) == 1
    generator.answer(question, False)
    assert not generator.questions and generator.look_after() == [] and not generator.questions
    generator = FrameGenerator(knowledge=knowing(MUG, describer=Lookalike()))
    generator.look_after()
    generator.answer(generator.questions[0], True)
    assert generator.knowledge.canonical("Mug") == "Cup"


def test_an_open_question_is_saved(tmp_path):
    knowledge = knowing(MUG, describer=Lookalike())
    Upkeep(knowledge=knowledge).look_after()
    knowledge.save(tmp_path / "learned.json")
    (question,) = KnowledgeBase.load(tmp_path / "learned.json", Lookalike()).conflicts
    assert isinstance(question, SameFrame) and question.other == "Cup"


def test_handwritten_frames_are_never_given_up():
    knowledge = knowing(MUG)
    with pytest.raises(ValueError):
        knowledge.merge("Cup", "Mug")
    with pytest.raises(ValueError):
        knowledge.merge("Mug", "Wiping")


# Two cases -------------------------------------------------------------------------------


def two_sizes(knowledge, kind="Cup", heights=(50.0, 52.0, 51.0, 110.0, 112.0, 108.0)):
    for height in heights:
        knowledge.record(Evidence(kind=kind, slot="height", value=height, context="flat 7"))


def test_a_frame_that_covers_two_cases_is_split():
    knowledge = knowing()
    two_sizes(knowledge)
    assert Upkeep(knowledge=knowledge).look_after()[-1] == "Cup: split by height into LowCup and TallCup."
    low, tall = (knowledge.slots(knowledge.kind(name))["height"] for name in ("LowCup", "TallCup"))
    assert (low.typical, tall.typical) == (51.0, 110.0)
    assert knowledge.slots(knowledge.kind("LowCup"))["has_handle"].typical is True  # stays with the general frame
    assert knowledge.kind("LowCup").serves == ("drinking",)
    assert knowledge.origin(knowledge.kind("LowCup")) is Origin.DERIVED
    assert not Upkeep(knowledge=knowledge).look_after() and not Upkeep(knowledge=knowledge).problems()


@pytest.mark.parametrize("heights", [(50, 51, 110, 111), (50, 60, 70, 80, 90, 100, 110), (90, 91, 92, 93, 94, 95, 96)])
def test_a_frame_is_not_split_without_a_clear_reason(heights):
    knowledge = knowing()
    two_sizes(knowledge, heights=map(float, heights))
    assert not Upkeep(knowledge=knowledge).look_after()


def test_things_are_told_apart_after_a_split():
    knowledge = knowing()
    two_sizes(knowledge)
    generator = FrameGenerator(knowledge=knowledge)
    beliefs = believed(thing("small", "Cup", height=52.0), thing("large", "Cup", height=109.0))
    generator.understand(InstructionInput("bring the cup to the table"), beliefs)
    generator.look_after()
    for beliefs_now in (None, beliefs):
        shown = generator.understand(InstructionInput("bring the cup to the table"), beliefs_now).representation()
        assert {shown.frame("Cup").grounding.entity, *shown.frame("Cup").grounding.others} == {"small", "large"}
        shown = generator.understand(InstructionInput("bring the tall cup to the table")).representation()
        assert shown.frame("TallCup").grounding.entity == "large"


# Many frames -----------------------------------------------------------------------------


def test_it_stays_consistent_with_hundreds_of_frames(tmp_path):
    class Judge(ExampleDescriber):
        def are_same(self, knowledge, name, other):
            return name.rstrip("0123456789") == other.rstrip("0123456789")

    chance = random.Random(0)
    knowledge = KnowledgeBase(describer=Judge())
    knowledge.action_or_new("Wiping")
    knowledge.action_or_new("Pouring")
    names = []
    for number in range(400):
        word = chance.choice(["Mug", "Pot", "Vase", "Tin", "Box", "Can"])
        size = {"Mug": 80, "Pot": 180, "Vase": 120, "Tin": 60, "Box": 250, "Can": 40}[word]
        parent = chance.choice([*names[-1:], *["Vessel"] * 30])
        name = f"{word}{number}"
        knowledge.learn_kind(described(name, parent=parent, width=float(size), height=size * 1.5, weight=size / 100))
        names.append(name)
        for _ in range(chance.randrange(4)):
            seen = Evidence(kind=name, slot="height", value=size * 1.5, context=f"flat {number % 7}")
            knowledge.record(seen)
    for number in range(20):
        wiping = knowledge.learned_actions["Wiping"]
        knowledge.learn_action(dataclasses.replace(wiping, name=f"Wiping{number}"))
    evidence = len(knowledge.evidence)
    upkeep = Upkeep(knowledge=knowledge)
    assert not upkeep.problems()
    done = upkeep.look_after()
    assert len(done) > 300 and not upkeep.problems() and not list(upkeep.duplicates())
    assert len(knowledge.evidence) == evidence
    assert all(knowledge.knows(name) for name in names)  # every name is still understood
    assert [a for a in knowledge.learned_actions if a.startswith("Wiping")] == ["Wiping"]
    knowledge.save(tmp_path / "learned.json")
    again = KnowledgeBase.load(tmp_path / "learned.json", Lookalike())
    assert not Upkeep(knowledge=again).problems()
    assert again.history == knowledge.history and again.learned_kinds == knowledge.learned_kinds


def test_problems_are_found():
    knowledge = knowing(MUG)
    knowledge.record(Evidence(kind="Ghost", slot="height", value=1.0))
    knowledge.aliases["Mug"] = "Nothing"
    assert len(Upkeep(knowledge=knowledge).problems()) >= 2


# History and questions -------------------------------------------------------------------


def test_a_world_that_was_only_looked_at_teaches_something():
    generator = FrameGenerator(knowledge=knowing())
    beliefs = believed(thing("cup_1", "Cup", width=70.0, height=90.0))
    generator.understand(InstructionInput("bring the cup to the table"), beliefs)
    assert not generator.knowledge.evidence
    generator.understand(InstructionInput("bring the cup to the table"), beliefs)  # another world
    assert [e.value for e in generator.knowledge.sightings("Cup", "width")] == [70.0]
    generator.learn()
    generator.learn()
    assert len(generator.knowledge.sightings("Cup", "width")) == 1  # it is still the same cup


def test_questions_about_slots_that_only_events_change():
    assert find(knowing(), "events that make Surface.clean false") == ["Falling", "Breaking", "Spilling"]


def test_questions_are_answered():
    knowledge = knowing(MUG)
    generator = FrameGenerator(knowledge=knowledge)
    knowledge.action_or_new("Wiping")
    assert generator.find("Vessel where width < 80 and has_handle == False") == ["Glass"]
    assert "Mug" in find(knowledge, "Vessel where has_handle")
    assert find(knowledge, "Cutlery") == ["Cutlery", "Knife", "Spoon"]
    assert find(knowledge, "actions that make Surface.clean true") == ["Wiping"]
    assert find(knowledge, "events that make DiningTable.clean false") == ["Falling", "Breaking", "Spilling"]
    assert find(knowledge, "actions that make Cup.held true") == [PickingUp.__name__]
    assert "Falling" in find(knowledge, "events") and "tidy" in find(knowledge, "states")
    before = len(knowledge.history)
    for nonsense in ("Ghost", "Cup where shine > 1", "what is this", "actions that make Cup.shine true"):
        with pytest.raises(QueryError):
            find(knowledge, nonsense)
    assert len(knowledge.history) == before  # asking changes nothing
    assert knowledge.action_for(Goal(kind="Surface", slot="clean", value=True)) == "Wiping"


def test_two_actions_that_come_down_to_the_same_are_merged():
    class Synonyms(ExampleDescriber):
        def are_same(self, knowledge, name, other):
            return {name, other} == {"Wiping", "Cleaning"}

    knowledge = KnowledgeBase(describer=Synonyms())
    knowledge.action_or_new("Wiping")
    knowledge.learn_action(dataclasses.replace(knowledge.learned_actions["Wiping"], name="Cleaning"))
    assert Upkeep(knowledge=knowledge).look_after() == ["Cleaning: merged into Wiping."]
    assert knowledge.action("Cleaning") is knowledge.action("Wiping")
    shown = FrameGenerator(knowledge=knowledge).understand("clean the table").representation()
    assert shown.goals == ("Wiping",)


def test_the_history_says_what_changed_and_why():
    knowledge = KnowledgeBase(describer=ExampleDescriber())
    FrameGenerator(knowledge=knowledge).understand("wipe the table with the sponge")
    entries = {(e.frame, e.change): e for e in knowledge.history}
    assert entries["Wiping", "new action (handwritten)"].because == "wipe the table with the sponge"
    assert [e.number for e in knowledge.history] == list(range(1, len(knowledge.history) + 1))
    knowledge = knowing(MUG)
    knowledge.merge("Mug", "Cup")
    assert knowledge.history[-1].before["defaults"]["width"]["value"] == 84.0  # nothing is lost
    assert "Mug: merged into Cup" in explain(knowledge, "Mug", "flat 7")
