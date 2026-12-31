"""
How steady the frames are that a model describes.  It never says the same twice, sometimes says something else than
usual, and now and then something of no use.  What the frames are good for should hardly change by that.
"""

import json
import random

import pytest
from .varying import Varying

from kr_systems.knowledge_systems.frames import (
    Agreeing,
    Beliefs,
    FrameGenerator,
    KnowledgeBase,
    Look,
    ModelDescriber,
    Recorded,
    Sighting,
)
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import DescriberError, OutsideError
from kr_systems.knowledge_systems.frames.frame_classes.expressions import canonical
from kr_systems.knowledge_systems.frames.frame_classes.generated import NewSlot
from kr_systems.knowledge_systems.frames.frame_classes.naming import class_name, is_same_property
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import SetTable
from kr_systems.knowledge_systems.frames.knowledge.checks import said_already
from kr_systems.knowledge_systems.frames.language.agreement import Vote
from kr_systems.knowledge_systems.frames.language.contracts import Contract, LanguageModel, ask, record
from kr_systems.knowledge_systems.frames.writing.questions import (
    ActionContract,
    ActionQuestion,
    KindContract,
    KindQuestion,
)

ROOM = Beliefs(
    context="flat 7",
    room="Kitchen",
    surfaces={"table": "DiningTable", "worktop": "Countertop", "sink": "Sink"},
    robot_at="worktop",
    views={
        "worktop": Look(
            things=[
                Sighting(
                    name="carton", category="MilkCarton", features={"width": 70}, state={"open": False, "empty": False}
                ),
                Sighting(name="bowl", category="Bowl", state={"empty": True}),
            ]
        ),
        "sink": Look(things=[Sighting(name="sponge", category="Sponge")]),
        "table": Look(things=[Sighting(name="jar", category="JamJar")], surface_state={"clean": False}),
    },
)


def function_of(picture):
    """What every frame is good for: its family, what it expects, what it takes and what it changes."""
    found = {}
    for node in picture.frames:
        if node.role in ("similar kind", "situation"):
            continue  # which one is nearest, and whether a thing is out of place, is left to the numbers
        expects = sorted((x.sentence.lower().removeprefix("usually: "), x.verdict, x.repair) for x in node.expectations)
        effects = sorted(node.changes) if node.role == "possible action" else []
        found[node.id] = json.dumps([node.lineage, expects, effects])
    return found


def frames_by(model, text="pour the milk into the bowl"):
    generator = FrameGenerator(knowledge=KnowledgeBase(describer=ModelDescriber(model=model)))
    return function_of(generator.understand(text, ROOM).network())


def alike(one, other):
    """The share of frames that are good for the same."""
    return sum(one.get(name) == other.get(name) for name in {*one, *other}) / len({*one, *other})


TASKS = (
    "pour the milk into the bowl",
    "wipe the table",
    "open the jam jar",
    "the carton is leaking",
    "make the room safe",
)


@pytest.mark.parametrize("text", TASKS)
def test_other_words_and_numbers_give_frames_that_are_good_for_the_same(text):
    usual = frames_by(Varying(0, spread=0, nonsense=0), text)
    for seed in range(1, 5):
        assert frames_by(Agreeing(model=Varying(seed)), text) == usual


def test_several_answers_are_steadier_than_one():
    usual = frames_by(Varying(0, spread=0, nonsense=0))
    one, several = [], []
    for seed in range(1, 9):
        one.append(alike(frames_by(Varying(seed, dissent=0.25)), usual))
        several.append(alike(frames_by(Agreeing(model=Varying(seed, dissent=0.25))), usual))
    assert sum(several) > sum(one) and sum(several) / len(several) > 0.9


def test_what_was_agreed_on_can_be_repeated_without_the_model(tmp_path):
    path = tmp_path / "answers.json"
    first = frames_by(Agreeing(model=Recorded(path=path, model=Varying(1, nonsense=0))))
    assert frames_by(Agreeing(model=Recorded(path=path))) == first


def test_the_same_question_is_put_in_the_same_words_whatever_was_learned_first():
    prompts = []
    for order in (("MilkCarton", "Sponge", "JamJar"), ("JamJar", "Sponge", "MilkCarton")):
        knowledge = KnowledgeBase(describer=ModelDescriber(model=Varying(0, spread=0, nonsense=0)))
        for name in order:
            knowledge.kind_or_new(name, Item)
        kind = KindContract().prompt(KindQuestion(knowledge=knowledge, name="Mug", bound=Item))
        action = ActionContract().prompt(
            ActionQuestion(knowledge=knowledge, name="Peeling", goal=None, instruction=None)
        )
        prompts.append((str(kind), str(action)))
    assert prompts[0] == prompts[1]


# Every sort of frame ---------------------------------------------------------------------


@pytest.fixture(params=range(3))
def knowledge(request):
    return KnowledgeBase(describer=ModelDescriber(model=Agreeing(model=Varying(request.param, dissent=0.1))))


def test_a_thing_is_a_frame_in_minskys_sense(knowledge):
    carton = knowledge.kind_or_new("MilkCarton", Item)
    slots = knowledge.slots(carton)
    assert carton.__base__.__name__ == "Carton" and knowledge.is_provisional("MilkCarton") is False
    filled = [slot for slot in slots.values() if slot.typical is not None]
    assert len(filled) >= 8 and all(0 <= slot.confidence <= 1 for slot in filled)  # terminals with loose defaults
    assert knowledge.parts(carton)["cap"].__name__ == "ScrewCap"  # a frame within the frame
    assert knowledge.purposes(carton) == knowledge.purposes(carton.__base__)  # inherited


def test_an_action_is_one_too(knowledge):
    pouring = knowledge.action_or_new("Pouring")
    transition = knowledge.transition(pouring)
    assert [kind.__name__ for kind in pouring.lineage()[:2]] == ["Pouring", "Transferring"]
    assert {str(change).split(":")[0] for change in transition.changes} == {"target.empty"}
    assert any(x.is_repairable for x in knowledge.expectations(pouring))
    assert transition.before.lineage[0] == "BeforePouring" and knowledge.is_provisional("Pouring")


def test_and_an_event_a_state_a_table_a_room_and_a_situation(knowledge):
    leaking = knowledge.event_or_new("Leaking", "the carton is leaking").described_by
    assert leaking.transition.changes or leaking.possible
    assert knowledge.state_or_new("safe").described_by.rules
    [occasion] = Varying.examples.occasions
    assert knowledge.scenario(SetTable, occasion).occasion == occasion
    room = knowledge.new_scene("LaundryRoom", ("WashingMachine",))
    assert room.usual_surfaces and all(0 <= sure <= 1 for sure in room.usual_surfaces.values())
    [situation] = knowledge.adviser.describe_situation(("bags are on the floor",))
    assert knowledge.learn_situation(situation).terminals


# One way to say it -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "said, meant",
    [
        ("tool.held", "tool.held == True"),
        ("True == tool.held", "tool.held == True"),
        ("not target.open", "target.open == False"),
        ("target.open != True", "target.open == False"),
        ("not tool.held == False", "tool.held == True"),
        ("tool.held and not target.open", "tool.held == True and target.open == False"),
        ("target.weight <= robot.payload", "target.weight <= robot.payload"),
        ("robot.location == target", "robot.location == target"),
        ("what is this", "what is this"),
    ],
)
def test_a_condition_is_spelled_in_one_way(said, meant):
    assert canonical(said) == meant


@pytest.mark.parametrize("one, other, same", [
    ("is_open", "open", True), ("closed", "open", True), ("opened", "open", True), ("unused", "used", True),
    ("not_clean", "dirty", True), ("open", "clean", False), ("broken", "used", False), ("is_hot", "is_held", False),
    ("has_peel", "peeled", False), ("has_opened", "open", True),
])  # fmt: skip
def test_two_words_for_one_property_are_noticed(one, other, same):
    assert is_same_property(one, other) == same


def test_a_model_cannot_add_a_slot_that_is_there_under_another_name():
    knowledge = KnowledgeBase(describer=ModelDescriber(model=Varying(0)))
    for name in ("is_open", "closed"):
        assert "Use that" in said_already(knowledge, NewSlot(kind="Item", name=name, yes_or_no=True))
    assert said_already(knowledge, NewSlot(kind="Item", name="peeled", yes_or_no=True)) is None


def test_what_is_spelled_like_a_class_stays():
    assert [class_name(n) for n in ("USBStick", "TV", "Cup", "wine glass", "")] == [
        "USBStick",
        "TV",
        "Cup",
        "WineGlass",
        "",
    ]


# Holding answers against each other ------------------------------------------------------


def slots(**values):
    return [{"slot": name, "value": value} for name, value in values.items()]


def test_what_matters_is_put_to_the_vote_and_numbers_lie_in_the_middle():
    answers = [
        {"parent": "Vessel", "summary": "a", "defaults": slots(width=80.0, height=90.0)},
        {"parent": "Item", "summary": "b", "defaults": slots(width=500.0)},
        {"parent": "Vessel", "summary": "c", "defaults": slots(height=110.0, width=84.0, fragile=True)},
        {"parent": "Vessel", "summary": "d", "defaults": slots(width=95.0, height=100.0)},
    ]
    for _ in range(5):
        random.shuffle(answers)
        vote = Vote(answers=tuple(answers), beside=("defaults",))
        merged = vote.merged()
        assert vote.is_settled(5) and merged["parent"] == "Vessel"
        assert {d["slot"]: d["value"] for d in merged["defaults"]} == {"width": 84.0, "height": 100.0}


def test_numbers_in_different_units_are_not_mixed():
    answers = ({"unit": "h", "value": 2.0}, {"unit": "min", "value": 120.0}, {"unit": "h", "value": 3.0})
    assert Vote(answers=answers).merged() == {"unit": "h", "value": 2.0}


def test_of_a_mere_list_each_item_counts_by_itself():
    answers = tuple(
        {"actions": names} for names in (["Pouring", "Opening"], ["Opening"], ["Pouring", "Shaking", "Opening"])
    )
    assert sorted(Vote(answers=answers, is_separable=True).merged()["actions"]) == ["Opening", "Pouring"]


def step(action, **roles):
    return {"action": action, "roles": [{"name": name, "value": value} for name, value in roles.items()]}


def test_the_roles_of_one_action_are_not_mixed_with_those_of_another():
    answers = tuple(
        {"main": main}
        for main in (step("Rubbing", target="target"), step("Turning", target="tool", into="target"), step("Turning", target="tool", into="target"))
    )
    for given in (answers, answers[::-1]):
        assert Vote(answers=given, is_separable=True).merged() == {"main": step("Turning", target="tool", into="target")}


def test_whether_there_is_anything_comes_before_what_it_is():
    """Two of three say that something comes before, though not the same, so that it is not left out."""
    something = ({"before": step("Rubbing")}, {"before": step("Turning")}, {"before": None})
    assert Vote(answers=something, is_separable=True).merged()["before"] is not None
    nothing = ({"before": step("Rubbing")}, {"before": None}, {"before": None})
    assert Vote(answers=nothing, is_separable=True).merged()["before"] is None


class Choosing(Contract):
    task = "Choose."
    may_be_outside = True

    def subject(self, question):
        return question

    def background(self, question):
        return {}

    def request(self, question):
        return "Choose."

    def schema(self, question):
        return record(word={"type": "string"})

    def read(self, question, data):
        return data["word"]

    def check(self, question, answer):
        return ["Not that."] if answer == "wrong" else []


class Saying(LanguageModel):
    def __init__(self, *words):
        self.words, self.count = list(words), 0

    def answer(self, prompt, schema):
        self.count += 1
        word = self.words.pop(0)
        return {"word": "", "outside_household": "It flies."} if word == "outside" else {"word": word}


def test_nobody_is_asked_more_often_than_it_takes():
    model = Saying("cup", "cup", "mug")
    assert ask(Agreeing(model=model, voices=3), Choosing(), "a thing") == "cup" and model.count == 2
    model = Saying("cup", "mug", "mug", "cup", "cup")
    assert ask(Agreeing(model=model, voices=5), Choosing(), "a thing") == "cup" and model.count == 5


def test_a_second_opinion_is_asked_for_once():
    class Doubting(Choosing):
        is_asked_once = True

    model = Saying("cup", "glass", "glass")
    assert ask(Agreeing(model=model, voices=3), Doubting(), "a thing") == "cup" and model.count == 1


def test_an_answer_that_breaks_the_contract_has_no_voice():
    model = Saying("wrong", "wrong", "wrong", "cup", "wrong", "cup")
    assert ask(Agreeing(model=model, voices=3), Choosing(), "a thing") == "cup"


def test_most_have_to_say_that_it_is_outside_a_household():
    assert ask(Agreeing(model=Saying("outside", "cup", "cup"), voices=3), Choosing(), "a thing") == "cup"
    with pytest.raises(OutsideError):
        ask(Agreeing(model=Saying("cup", "outside", "outside"), voices=3), Choosing(), "a rocket")
    with pytest.raises(DescriberError):
        ask(Agreeing(model=Saying(*["wrong"] * 9), voices=3), Choosing(), "a thing")
