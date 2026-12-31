"""Who plays a role that the instruction leaves open, and what the model is told about names that are taken."""

import dataclasses

import pytest

from kr_systems.knowledge_systems.frames import ExampleDescriber, FrameGenerator, KnowledgeBase
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import UnreachableError
from kr_systems.knowledge_systems.frames.knowledge.checks import check_actions
from kr_systems.knowledge_systems.frames.writing.questions import (
    ActionContract,
    ActionQuestion,
    list_slots_to_come,
    with_slots_to_come,
)


class GuessesAJug(ExampleDescriber):
    """Says like a real model that people pour from a jug, though not how often that is so."""

    def __init__(self, confidence, filler="MilkCarton"):
        super().__init__()
        self.confidence, self.filler, self.asked = confidence, filler, []

    def describe_action(self, knowledge, name, goal, instruction):
        def guessing(action):
            guess = {"typical": "Jug", "confidence": self.confidence}
            roles = tuple(dataclasses.replace(r, **guess) if r.name == "source" else r for r in action.roles)
            return dataclasses.replace(action, roles=roles)

        return tuple(map(guessing, super().describe_action(knowledge, name, goal, instruction)))

    def name_filler(self, knowledge, action, role, instruction):
        self.asked.append(role)
        if isinstance(self.filler, Exception):
            raise self.filler
        return self.filler


def source_of_the_milk(describer):
    understanding = FrameGenerator(knowledge=KnowledgeBase(describer=describer)).understand(
        "pour the milk into the bowl"
    )
    assert understanding.problem is None
    shown = understanding.representation()
    return next(frame for frame in shown.frames if frame.kind == "Pouring").slot("source").frame


@pytest.mark.parametrize(
    "confidence, filler, source",
    [
        (0.4, "MilkCarton", "MilkCarton"),
        (0.6, "MilkCarton", "MilkCarton"),
        (0.8, "MilkCarton", "Jug"),  # it is nearly always one, so nobody is asked
        (0.4, None, "Jug"),
        (0.4, "Apple", "Jug"),  # that is no vessel
        (0.4, UnreachableError("gone"), "Jug"),
    ],
)
def test_the_instruction_counts_more_than_a_weak_guess(confidence, filler, source):
    describer = GuessesAJug(confidence, filler)
    assert source in str(source_of_the_milk(describer))
    assert ("source" in describer.asked) is (confidence < 0.7)


def test_the_model_is_told_which_names_are_taken():
    knowledge = KnowledgeBase(describer=ExampleDescriber())
    assert "- empty of a Vessel: true or false, as it is at the moment" in list_slots_to_come(knowledge)
    question = ActionQuestion(knowledge=knowledge, name="Pouring", goal=None, instruction="pour the milk")
    assert "empty of a Vessel" in str(ActionContract().background(question))
    knowledge.action_or_new("Pouring")
    assert "empty" not in list_slots_to_come(knowledge)  # every vessel has it by now


def test_a_slot_with_a_name_need_not_be_described_again():
    """A real model used a slot, as it was told to, and did not say what it is."""
    knowledge = KnowledgeBase(describer=ExampleDescriber())
    general, pouring = ExampleDescriber().describe_action(knowledge, "Pouring", None, None)
    left_out = dataclasses.replace(general, new_slots=tuple(s for s in general.new_slots if s.name != "empty"))
    assert check_actions(knowledge, (left_out, pouring), "Pouring")
    completed = with_slots_to_come(knowledge, (left_out, pouring))
    assert check_actions(knowledge, completed, "Pouring") == []
    assert {s.name for s in completed[0].new_slots} == {s.name for s in general.new_slots}
    assert not completed[1].new_slots
