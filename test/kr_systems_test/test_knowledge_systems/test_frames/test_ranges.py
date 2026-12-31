"""What a number usually lies between: who says so, what it is good for, and how experience changes it."""

import copy
import dataclasses

import pytest
from .test_network import network, of
from .varying import Varying

from kr_systems.knowledge_systems.frames import ExampleDescriber, KnowledgeBase, Lookalike, ModelDescriber
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot
from kr_systems.knowledge_systems.frames.knowledge.checks import range_problem
from kr_systems.knowledge_systems.frames.knowledge.evidence import widened
from kr_systems.knowledge_systems.frames.knowledge.recognition import Appearance, FrameMatcher


@pytest.fixture
def knowledge():
    return KnowledgeBase(describer=ExampleDescriber())


@pytest.mark.parametrize(
    ("typical", "least", "most", "part"),
    [
        (80.0, 65.0, 95.0, None),
        (80.0, None, None, None),
        (80.0, 85.0, 95.0, "between its least"),
        (80.0, 65.0, None, "both"),
        (80.0, 80.0, 80.0, "not always exactly"),
        (80.0, 1.0, 900.0, "nearly everything"),
        (0.5, -1.0, 2.0, "less than nothing"),
        ("glass", 1.0, 2.0, "no number"),
        (True, 1.0, 2.0, "no number"),
    ],
)
def test_a_range_has_to_make_sense(typical, least, most, part):
    problem = range_problem("width", typical, least, most)
    assert problem is None if part is None else part in problem


def test_what_is_typical_is_always_usual():
    assert Slot(typical=99.0, confidence=0.5, span=(65.0, 95.0)).usual_range == (65.0, 99.0)
    assert Slot(typical=99.0, confidence=0.5).usual_range is None


class Contrary(Varying):
    """Gives a range that does not go with the number, until it is told."""

    def __init__(self, stubborn):
        super().__init__(0, spread=0, nonsense=0)
        self.stubborn = stubborn

    def answer(self, prompt, schema):
        found = copy.deepcopy(super().answer(prompt, schema))
        if self.stubborn or not prompt.sections.get("problems_with_your_last_answer"):
            for default in found.get("defaults", []):
                if "least" in default:
                    default["least"] = default["value"] * 1.1
        return found


def test_a_model_is_asked_for_a_range_and_told_if_it_is_wrong(knowledge):
    model = Contrary(stubborn=False)
    learned = KnowledgeBase(describer=ModelDescriber(model=model))
    learned.kind_or_new("MilkCarton", Item)
    ours, theirs = knowledge.kind_or_new("MilkCarton", Item), learned.kind("MilkCarton")
    assert learned.slots(theirs)["width"].span == knowledge.slots(ours)["width"].span == (60.0, 95.0)
    assert [title for title in model.asked if "MilkCarton" in title][1]  # it took a second try


def test_a_range_can_be_left_out():
    model = Varying(0, spread=0, nonsense=0)
    kind = model.kind

    def without_ends(prompt, subject):
        found = kind(prompt, subject)
        between = found["between"] or {"defaults": []}
        for default in (*found["defaults"], *between["defaults"]):
            default.pop("least", None), default.pop("most", None)
        return found

    model.kind = without_ends
    learned = KnowledgeBase(describer=ModelDescriber(model=model))
    slots = learned.slots(learned.kind_or_new("MilkCarton", Item))
    assert slots["width"].typical and slots["width"].span is None


def test_one_odd_thing_is_an_exception_and_two_are_not():
    usual = (65.0, 95.0)
    assert widened(usual, [80.0, 120.0], 2) == usual
    assert widened(usual, [120.0, 104.0, 80.0], 2) == (65.0, 104.0)
    assert widened(usual, [50.0, 60.0, 130.0], 2) == (60.0, 95.0)
    assert widened(None, [50.0, 60.0], 2) is None


def test_a_range_is_what_makes_a_difference(knowledge):
    """A cup may well be 98 mm wide, though that is more than a fifth above the usual.  A spoon of 24 mm is no spoon."""
    matcher = FrameMatcher(knowledge=knowledge)
    assert not matcher.fit("Cup", Appearance(features={"width": 98.0}, context="test")).differences
    assert matcher.fit("Cup", Appearance(features={"width": 104.0}, context="test")).differences
    fork = {"width": 24.0, "height": 11.7, "weight": 0.06, "has_handle": False}
    assert matcher.recognise(fork, None, "test").kind != "Spoon"


def test_the_network_shows_it():
    bowl = of(network(), "bowl_1")
    weight = bowl.slot("weight")
    assert weight.status == "default" and weight.span == (0.2, 0.9)
    assert "usually 0.2 to 0.9" in str(weight)
    assert all(slot.span is None for node in network().frames for slot in node.slots if slot.status == "observed")


def test_it_is_kept(knowledge, tmp_path):
    knowledge.kind_or_new("MilkCarton", Item)
    knowledge.save(tmp_path / "k.json")
    again = KnowledgeBase.load(tmp_path / "k.json", Lookalike())
    before, after = (base.slots(base.kind("MilkCarton")) for base in (knowledge, again))
    assert {n: s.span for n, s in before.items()} == {n: s.span for n, s in after.items()}
    assert dataclasses.asdict(before["width"]) == dataclasses.asdict(after["width"])
