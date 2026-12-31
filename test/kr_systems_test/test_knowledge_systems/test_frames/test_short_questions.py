"""
A new thing is asked about in seven short questions, the first three at once and the others when there is time.  The
answers in here were written by hand.  No model has given any of them.
"""

import json

import pytest
from .planted import USABLE

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    FrameGenerator,
    KnowledgeBase,
    Look,
    Lookalike,
    Prepared,
    Sighting,
    StepByStep,
)
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item, Vessel
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import DescriberError, UnknownFrameError
from kr_systems.knowledge_systems.frames.frame_classes.hints import Advice
from kr_systems.knowledge_systems.frames.knowledge.completeness import Completeness
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Default
from kr_systems.knowledge_systems.frames.knowledge.recognition import FrameMatcher
from kr_systems.knowledge_systems.frames.knowledge.topics import AT_ONCE, Told, Topic
from kr_systems.knowledge_systems.frames.language.contracts import ask
from kr_systems.knowledge_systems.frames.writing.short_questions import CONTRACTS, FamilyContract, TopicQuestion


class Listening(Prepared):
    """Notes what it is asked, and can be told to say something else."""

    def __init__(self, **instead):
        super().__init__()
        self.asked, self.prompts = [], []
        self._answers = self._answers | {name.replace("__", ": "): answer for name, answer in instead.items()}

    def answer(self, prompt, schema):
        self.asked.append(prompt.title)
        self.prompts.append(str(prompt))
        return super().answer(prompt, schema)


def knowing(model=None, *names):
    knowledge = KnowledgeBase(describer=StepByStep(model=model or Listening()))
    for name in names:
        knowledge.kind_or_new(name, Item)
    return knowledge


def topic_question(knowledge, name="Thermos"):
    return TopicQuestion(knowledge=knowledge, name=name, frame=knowledge.kind(name))


def test_only_three_questions_are_asked_at_once():
    model = Listening()
    knowledge = knowing(model, "Thermos")
    assert model.asked == ["FamilyContract: Thermos", "BuildContract: Thermos", "ShapeContract: Thermos"]
    slots = knowledge.slots(knowledge.kind("Thermos"))
    assert (slots["material"].typical, slots["form"].typical, slots["colour"].typical) == ("steel", "cylinder", None)
    assert "cap" in knowledge.parts(knowledge.kind("Thermos"))


def test_every_question_shows_the_answers_before_it():
    model = Listening()
    knowledge = knowing(model, "Thermos")
    assert "= steel" not in model.prompts[1] and "Most like a Jug" in model.prompts[1]
    assert "material = steel" in model.prompts[2]
    assert "form = cylinder" in str(CONTRACTS[Topic.LOOKS].prompt(topic_question(knowledge)))


def test_the_others_are_asked_when_there_is_time():
    model = Listening()
    knowledge = knowing(model, "Thermos")
    generator = FrameGenerator(knowledge=knowledge)
    assert len(generator.fill("Thermos", most=2)) == 2 and len(model.asked) == 5
    assert len(generator.fill("Thermos")) == 2
    assert generator.fill("Thermos") == [] and len(model.asked) == 8  # the last one is which actions use it
    slots = knowledge.slots(knowledge.kind("Thermos"))
    assert slots["finish"].typical == "matt" and slots["keeps_temperature"].typical is True
    assert "keeping drinks hot" in knowledge.purposes(knowledge.kind("Thermos"))
    assert "dented: leaking" in knowledge.cues


def test_what_is_met_most_comes_first():
    knowledge = knowing(None, "Thermos")
    beliefs = Beliefs(
        context="home",
        surfaces={"shelf": "Shelf"},
        robot_at="shelf",
        views={"shelf": Look(things=[Sighting(name="t", category="Thermos", features={"width": 75.0})])},
    )
    generator = FrameGenerator(knowledge=knowledge)
    generator.recognise(beliefs)
    generator.learn()
    assert {name for name, topic in Completeness(knowledge=knowledge).gaps() if topic is Topic.LOOKS} == {"Thermos"}
    (first, _), *_ = [gap for gap in Completeness(knowledge=knowledge).gaps() if gap[1] is Topic.MIXED_UP]
    assert first == "Thermos"


def test_gaps_in_frames_written_by_hand_are_filled_and_nothing_else():
    knowledge = knowing()
    before = knowledge.slots(knowledge.kind("Apple"))
    assert knowledge.fill("Apple", Topic.BUILD)
    after = knowledge.slots(knowledge.kind("Apple"))
    assert (before["material"].typical, after["material"].typical) == (None, "fruit")
    told = Told(defaults={"width": Default(value=20.0, confidence=0.9)})
    knowledge.learn_more("Apple", told, Topic.BUILD)
    assert knowledge.slots(knowledge.kind("Apple"))["width"] == before["width"]


def test_what_is_told_is_examined_like_any_other_word_of_a_model():
    besides = {"value": True, "confidence": 0.9, "unit": None, "because": ""}
    answer = {"purposes": [], "traits": [{"name": "poisonous"} | besides, *({"name": name} | besides for name in ("fragile", "sharp"))]}
    knowledge = knowing(Listening(UsesContract__Thermos=answer), "Thermos")
    knowledge.fill("Thermos", Topic.USES)
    assert knowledge.claim("Thermos", "poisonous").doubt or knowledge.claim("Thermos", "poisonous").trust not in USABLE
    assert not {"fragile", "sharp"} & set(knowledge.slots(knowledge.kind("Thermos"))), "that is asked elsewhere"


@pytest.mark.parametrize(
    "topic, answer, complaint",
    [
        (Topic.SHAPE, {"usual": {"form": {"value": "round"}}, "parts": []}, "form has to be one of"),
        (Topic.BUILD, {"usual": {"weight": {"value": 40}}}, "weight cannot be 40"),
        (Topic.BUILD, {"usual": {"location": {"value": "Moon"}}}, "not a known surface"),
        (Topic.MIXED_UP, {"advice": [{"slot": "has_handle", "direction": "more", "instead": "Jug"}]}, "yes or no"),
        (Topic.MIXED_UP, {"advice": [{"slot": "height", "direction": "more", "instead": "Tower"}]}, "no other known"),
        (Topic.BEFORE_USE, {"questions": [{"slot": "hot", "question": "Hot", "before": ["Flying"]}]}, "no action"),
        (Topic.USES, {"purposes": ["drinking " * 10], "traits": []}, "too long"),
    ],
)
def test_answers_that_make_no_sense_go_back(topic, answer, complaint):
    filling = {
        "usual": {"confidence": 0.5, "because": "", "others": []},
        "advice": {"because": ""},
        "questions": {"because": ""},
        "new": {
            "how_likely": 0.5, "summary": "", "becomes": True, "given": None, "role": "target", "care": [],
            "because": "",
        },
    }  # fmt: skip
    knowledge = KnowledgeBase(describer=Lookalike())
    question = TopicQuestion(knowledge=knowledge, name="Thermos", frame=Vessel)
    if usual := answer.get("usual"):
        slots = [slot for slot in question.open_slots if slot in topic.slots]
        form = CONTRACTS[topic].schema(question)["properties"]["usual"]["properties"]
        others = {"has_handle": False, "open_at": "top"}  # these always have an answer
        said = {slot: usual.get(slot) or (None if "anyOf" in form[slot] else {"value": others[slot]}) for slot in slots}
        answer = answer | {"usual": {slot: item and filling["usual"] | item for slot, item in said.items()}}
    else:
        answer = {
            name: [filling.get(name, {}) | item if isinstance(item, dict) else item for item in items]
            for name, items in answer.items()
        }
    model = Listening(**{f"{type(CONTRACTS[topic]).__name__}__Thermos": answer})
    with pytest.raises(DescriberError, match=complaint):
        ask(model, CONTRACTS[topic], question)
    assert len(model.asked) == 3 and complaint.split()[0] in model.prompts[-1]


def test_advice_says_what_to_try_next():
    knowledge = knowing(None, "WineGlass")
    knowledge.learned_advice.append(Advice(kind="Cup", slot="has_handle", direction="no", instead="WineGlass"))
    features = {"width": 80.0, "height": 95.0, "has_handle": False}
    tried = FrameMatcher(knowledge=knowledge).recognise(features, "Shelf", "home").tried
    assert tried[tried.index("Cup") + 1] == "WineGlass"
    assert str(knowledge.advice[0]) == "like a Cup but without handle: try WineGlass"


def test_a_frame_shows_what_to_find_out_until_it_is_known():
    generator = FrameGenerator(knowledge=knowing(None, "Thermos"))
    generator.fill("Thermos")
    frame = generator.understand("bring the thermos to the table").representation().frame("Thermos")
    assert "Is what is in it hot? (before PickingUp)" in frame.to_find_out
    assert frame.said_by == "answers written by hand, no model"
    seen = Sighting(name="t", category="Thermos", state={"hot": False})
    beliefs = Beliefs(
        context="home",
        surfaces={"shelf": "Shelf", "table": "DiningTable"},
        robot_at="shelf",
        views={"shelf": Look(things=[seen])},
    )
    shown = generator.understand("bring the thermos to the table", beliefs).representation()
    [frame] = [frame for frame in shown.frames if frame.kind == "Thermos"]
    assert not any("hot" in question for question in frame.to_find_out)


def test_the_report_says_what_is_missing():
    generator = FrameGenerator(knowledge=knowing())
    report = generator.missing("Apple")
    assert "missing: material" in report and f"- {Topic.MIXED_UP.value}: nothing" in report
    assert generator.missing().count("\n") >= 7
    assert generator.missing("PickingUp").startswith("PickingUp:")
    with pytest.raises(UnknownFrameError):
        generator.fill("Unicorn")


def test_what_was_told_is_saved(tmp_path):
    knowledge = knowing(None, "Thermos")
    FrameGenerator(knowledge=knowledge).fill("Thermos")
    knowledge.save(tmp_path / "store.json")
    again = KnowledgeBase.load(tmp_path / "store.json", Lookalike())
    assert Completeness(knowledge=again).report("Thermos") == Completeness(knowledge=knowledge).report("Thermos")
    assert again.enquiries_about("Thermos") == knowledge.enquiries_about("Thermos")


def test_the_prepared_answers_keep_their_contracts():
    model = Prepared()
    titles = json.loads(model.path.read_text())
    knowledge = knowing(model, *(t.split(": ")[1] for t in titles if t.startswith(FamilyContract.__name__)))
    remarks = []
    knowledge.adviser.start_over(remarks)
    for title in titles:
        contract, name = title.split(": ")
        topic = next((t for t, c in CONTRACTS.items() if type(c).__name__ == contract), None)
        assert topic is None or topic in AT_ONCE and name != "Apple" or knowledge.fill(name, topic), remarks


def test_no_slot_is_left_out_without_a_word():
    prepared = json.loads(Prepared().path.read_text())["BuildContract: Thermos"]
    told = {slot: value for slot, value in prepared["usual"].items() if slot != "capacity"}
    model = Listening(BuildContract__Thermos={"usual": told})
    knowledge = KnowledgeBase(describer=Lookalike())
    with pytest.raises(DescriberError, match="usual lacks capacity"):
        ask(model, CONTRACTS[Topic.BUILD], TopicQuestion(knowledge=knowledge, name="Thermos", frame=Vessel))
    nothing = Listening(BuildContract__Thermos={"usual": told | {"capacity": None}})
    question = TopicQuestion(knowledge=knowledge, name="Thermos", frame=Vessel)
    assert "capacity" not in ask(nothing, CONTRACTS[Topic.BUILD], question).defaults
