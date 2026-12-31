"""The system is for a household, above all its kitchen.  Nothing else gets a frame."""

import pytest

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    ExampleDescriber,
    FrameGenerator,
    KnowledgeBase,
    Lookalike,
    ModelDescriber,
    StepByStep,
)
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import OutsideError, UnreachableError
from kr_systems.knowledge_systems.frames.language.contracts import Contract, LanguageModel
from kr_systems.knowledge_systems.frames.language.scope import OUTSIDE, SCOPE
from kr_systems.knowledge_systems.frames.writing import questions, short_questions


class Refusing(LanguageModel):
    """Says of everything that it has no place in a household."""

    def __init__(self):
        self.prompts, self.schemas = [], []

    def answer(self, prompt, schema):
        self.prompts.append(prompt)
        self.schemas.append(schema)
        return {OUTSIDE: "it is found in a harbour"}


HOME = {
    "context": "home",
    "surfaces": {"table_1": "DiningTable", "shelf_1": "Shelf"},
    "views": {
        "shelf_1": {"things": [{"name": "anchor_1", "category": "Anchor"}, {"name": "cup_1", "category": "Cup"}]}
    },
}


def shown(text, describer=None, world=HOME):
    generator = FrameGenerator(knowledge=KnowledgeBase(describer=describer or ExampleDescriber()))
    return generator.understand(text, Beliefs.from_data(world)).representation()


# Guests -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "4 guests are coming for dinner tomorrow",
        "four friends are coming over for dinner",
        "We are having four guests for dinner tonight.",
    ],
)
def test_guests_mean_a_table_for_so_many(text):
    said = shown(text)
    [table] = [frame for frame in said.frames if frame.kind == "DinnerTable"]
    assert table.slot("people").value == 4
    assert any("dishes of 4 guests" in remark for remark in said.remarks)
    assert any("room tidy" in remark for remark in said.remarks)


def test_nobody_said_how_many():
    said = shown("guests are coming for dinner")
    assert any("Nobody said how many" in remark for remark in said.remarks)
    assert any("people" in question for question in said.assumptions)


def test_a_meal_of_the_household_is_no_visit():
    assert not any("guests" in remark for remark in shown("four people want breakfast").remarks)


def test_social_occasions_get_no_frame():
    said = shown("Jane was invited to Jack's birthday party")
    assert said.problem and not any(
        "present" in slot.name for f in said.frames for slot in f.slots if slot.name != "present"
    )
    assert not {"BirthdayParty", "Party"} & {frame.kind for frame in said.frames}


# What a model is asked ----------------------------------------------------------------------------


def test_every_question_says_what_the_robot_is_for():
    model = Refusing()
    with pytest.raises(OutsideError):
        KnowledgeBase(describer=ModelDescriber(model=model)).action_or_new("Anchoring")
    assert SCOPE in model.prompts[0].system and len(model.prompts) == 1


def test_whoever_is_asked_for_a_new_frame_can_refuse():
    contracts = [c for m in (questions, short_questions) for c in vars(m).values() if isinstance(c, type)]
    may = {c.__name__ for c in contracts if issubclass(c, Contract) and c.may_be_outside}
    assert may == {
        "KindContract",
        "ActionContract",
        "EventContract",
        "TableContract",
        "StateContract",
        "SituationContract",
        "SceneContract",
        "SlotContract",
        "FamilyContract",
    }


@pytest.mark.parametrize("sort", [ModelDescriber, StepByStep])
def test_a_thing_from_elsewhere_stays_a_thing_without_knowledge(sort):
    said = shown("bring the cup to the table", sort(model=Refusing()))
    assert not said.problem and any("no place in a household: it is found in a harbour" in r for r in said.remarks)


def test_an_action_from_elsewhere_is_refused():
    said = shown("anchor the cup", ModelDescriber(model=Refusing()))
    assert "no place in a household" in said.problem


def test_the_rooms_are_those_of_a_home():
    assert set(KnowledgeBase(describer=Lookalike()).scenes) == {"Kitchen", "DiningRoom", "LivingRoom", "Bathroom"}


def test_out_of_scope_is_not_unreachable():
    assert not issubclass(OutsideError, UnreachableError)
