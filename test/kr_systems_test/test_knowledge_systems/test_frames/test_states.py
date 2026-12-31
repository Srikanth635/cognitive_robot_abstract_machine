"""How a whole room should be: rules as data, and what follows from the ones that are broken."""

import dataclasses

import pytest

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    ExampleDescriber,
    FrameGenerator,
    InstructionInput,
    KnowledgeBase,
    Lookalike,
    ModelDescriber,
    ScenarioInput,
)
from kr_systems.knowledge_systems.frames.frame_classes.generated import GeneratedExpectation, RepairBy
from kr_systems.knowledge_systems.frames.frame_classes.records import pack
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import SetTable
from kr_systems.knowledge_systems.frames.frame_classes.states import STATES, RoomState, Rule
from kr_systems.knowledge_systems.frames.knowledge.checks import check_state
from kr_systems.knowledge_systems.frames.language.contracts import LanguageModel
from kr_systems.knowledge_systems.frames.reading.readers import PatternReader, Vocabulary

TIDY = STATES[0]
WORDS = Vocabulary(kinds=(), surfaces=(), occasions=(), states={TIDY.word: TIDY.phrases})


@pytest.mark.parametrize(
    "given, state",
    [
        (InstructionInput("Tidy up!"), "tidy"),
        (InstructionInput("clean up the kitchen"), "tidy"),
        (InstructionInput("make the kitchen cosy"), "cosy"),
        (InstructionInput("get the room ready for cooking"), "cooking"),
        (ScenarioInput("The kitchen is a mess."), "tidy"),
        (ScenarioInput("the kitchen should be safe"), "safe"),
    ],
)
def test_a_state_is_asked_for_in_several_ways(given, state):
    (wish,) = PatternReader().read(given, WORDS)
    assert (wish.scenario, wish.occasion) == (RoomState, state)


def test_a_state_can_be_one_wish_among_others():
    first, second = PatternReader().read(InstructionInput("tidy up and then set the table for breakfast"), WORDS)
    assert (first.scenario, second.scenario) == (RoomState, SetTable)


def test_what_is_seen_shows_which_rules_are_broken():
    data = {
        "context": "flat 7",
        "surfaces": {"table": "DiningTable", "shelf": "Shelf", "sink": "Sink"},
        "robot_at": "sink",
        "views": {
            "table": {"things": [{"name": "cup_1", "category": "Cup"}], "surface_state": {"clean": False}},
            "shelf": {"things": [{"name": "cup_2", "category": "Cup"}], "surface_state": {"clean": True}},
            "sink": {"things": [{"name": "sponge", "category": "Sponge"}]},
        },
    }
    generator = FrameGenerator(knowledge=KnowledgeBase(describer=ExampleDescriber()))
    shown = generator.understand(InstructionInput("tidy up"), Beliefs.from_data(data)).representation()
    (room,) = shown.of_role("end state")
    broken = {x.sentence: x.repair for x in room.expectations if x.verdict == "violated"}
    assert broken == {"cup_1: it is where such things are kept": "Placing", "table: it is clean": "Wiping"}
    assert shown.frame("Wiping").slot("tool").frame == "Sponge"
    assert "Does this hold for sink: it is clean?" in shown.questions
    assert not any("cup_2" in node.id for node in shown.of_role("action"))


def test_an_unknown_state_is_refused():
    generator = FrameGenerator(knowledge=KnowledgeBase(describer=Lookalike()))
    assert "to be festive" in generator.understand(InstructionInput("make the room festive")).problem


def test_a_model_can_describe_a_state():
    class Canned(LanguageModel):
        prompts = []

        def answer(self, prompt, schema):
            self.prompts.append(prompt)
            data = pack(ExampleDescriber()._states["safe"]) | {"word": "childproof"}
            del data["origin"]
            if len(self.prompts) == 1:
                data["rules"] = [data["rules"][0] | {"given": "target.sharpness > 3"}]
            return data

    generator = FrameGenerator(knowledge=KnowledgeBase(describer=ModelDescriber(model=Canned())))
    generator.understand(InstructionInput("make the room childproof"))
    assert generator.knowledge.states["childproof"].origin == "model"
    assert "has no slot sharpness" in str(Canned.prompts[1])


def test_rules_are_checked():
    def problems(**changes):
        description = dataclasses.replace(TIDY, word="neat", **changes)
        return " ".join(check_state(KnowledgeBase(describer=Lookalike()), description, "neat"))

    def rule(kind, condition, repair=None):
        return Rule(kind=kind, expectation=GeneratedExpectation(condition=condition, sentence="", otherwise=repair))

    assert not problems()
    assert "at least one rule" in problems(rules=())
    assert "known Item or Surface" in problems(rules=(rule("Ghost", "True"),))
    assert "no slot shine" in problems(rules=(rule("Cup", "target.shine > 1"),))
    assert "has no role place" in problems(
        rules=(
            rule(
                "Cup",
                "target.held == False",
                RepairBy(action="Placing", target="target", others=(dataclasses.replace(HOME, name="place"),)),
            ),
        )
    )


HOME = TIDY.rules[2].expectation.otherwise.others[0]
