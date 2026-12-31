"""
A new action is asked about in short questions.  What a model would say is taken from actions written by hand, in the form of an answer.
"""

import pytest

from kr_systems.knowledge_systems.frames import KnowledgeBase, Lookalike, StepByStep, household
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import DescriberError, OutsideError
from kr_systems.knowledge_systems.frames.frame_classes.generated import ActionDescription
from kr_systems.knowledge_systems.frames.frame_classes.records import violations
from kr_systems.knowledge_systems.frames.knowledge.mending import at_odds, consequences, remedies, ways
from kr_systems.knowledge_systems.frames.language.contracts import LanguageModel
from kr_systems.knowledge_systems.frames.writing.action_questions import (
    STEPS,
    ActionSoFar,
    BesidesContract,
    ChangesContract,
    NeedsContract,
    StepsContract,
    WhoContract,
    conditions,
)


@pytest.fixture(scope="module")
def knowledge():
    return KnowledgeBase(describer=household(StepByStep(model=Imitating("Peeling"))))


class Imitating(LanguageModel):
    """Describes a new action as one that is on file is described, and says something else at first where a test wants that."""

    name = "an imitation"

    def __init__(self, like, **at_first):
        self.like, self.at_first = like, {name: list(said) for name, said in at_first.items()}
        self.asked, self.prompts = [], []

    def answer(self, prompt, schema):
        contract = prompt.title.split(": ")[0]
        self.asked.append(contract)
        self.prompts.append(prompt)
        if self.at_first.get(contract):
            said = self.at_first[contract].pop(0)
            if isinstance(said, Exception):
                raise said
            return said
        knowledge = KnowledgeBase(describer=household())
        told = knowledge.describer.written_actions[self.like]
        step = next(step for step in STEPS if type(step).__name__ == contract)
        answer = step.as_answer(so_far(knowledge, told))
        if contract == "ChangesContract":
            answer["done"] = "pared" if self.like == "Peeling" else "diced"  # what is new gets a word of its own
        return answer


def so_far(knowledge, told):
    begun = ActionSoFar.begin(knowledge, told.name, None, None)
    return begun.but(told)


def described(model, name="Paring", instruction="pare the apple with a knife", goal=None):
    knowledge = KnowledgeBase(describer=household(StepByStep(model=model)))
    return knowledge, StepByStep(model=model).describe_action(knowledge, name, goal, instruction)[-1]


# Which action repairs what -----------------------------------------------------------------------------------


def whole(knowledge, action):
    general = knowledge.describer.written_actions.get(action.parent)
    return action.completed_by(general) if general else action


def kinds_of(action: ActionDescription):
    return {"robot": "Robot"} | {role.name: role.kind for role in action.roles}


def test_repairs_that_people_wrote_follow_from_the_frames(knowledge):
    """Nobody has to be asked what makes a condition true, because the frames before and after already say it."""
    found = missed = 0
    for action in (whole(knowledge, action) for action in knowledge.describer.written_actions.values()):
        for expected in action.expectations:
            if expected.otherwise:
                repairs = [remedy.repair for remedy in remedies(knowledge, expected.condition, kinds_of(action))]
                found += expected.otherwise in repairs
                missed += expected.otherwise not in repairs
    assert found > 150 and missed == 0


def test_no_action_on_file_expects_what_cannot_be(knowledge):
    for action in (whole(knowledge, action) for action in knowledge.describer.written_actions.values()):
        assert not at_odds(knowledge, [x.condition for x in action.expectations], kinds_of(action)), action.name


def test_an_empty_hand_follows_from_letting_go(knowledge):
    assert consequences(ways(knowledge), "tool.held", "False") == {"robot.hand_empty": ("False", "True")}
    assert consequences(ways(knowledge), "tool.held", "True") == {"robot.hand_empty": ("True", "False")}


@pytest.mark.parametrize(
    "given, complaint",
    [
        (("tool.held == True", "target.held == True"), "both tool.held == True and target.held == True"),
        (("tool.held == True", "robot.hand_empty == True"), "robot.hand_empty is False whenever tool.held == True"),
        (("robot.location == target.location", "robot.location == tool.location"), "only be one of them at a time"),
        (("tool.held == True", "robot.location == target.location", "target.present == True"), None),
        (("target.location == place", "tool.location == place"), None),  # one after the other
    ],
)
def test_what_contradicts_what_is_said_exactly(knowledge, given, complaint):
    kinds = {"robot": "Robot", "target": "Food", "tool": "Item", "place": "Surface"}
    problems = at_odds(knowledge, given, kinds)
    assert bool(problems) == bool(complaint) and (not complaint or complaint in " ".join(problems))


# One question after another ----------------------------------------------------------------------------------


def test_an_action_is_put_together_from_short_answers():
    model = Imitating("Peeling")
    knowledge, action = described(model)
    assert model.asked[:4] == ["WhoContract", "ChangesContract", "NeedsContract", "StepsContract"]
    on_file = knowledge.describer.written_actions["Peeling"]
    assert action.name == "Paring" and action.origin == "model"
    assert [(r.name, r.kind) for r in action.roles] == [(r.name, r.kind) for r in on_file.roles]
    assert {x.condition: x.otherwise for x in action.expectations} == {
        x.condition: x.otherwise for x in on_file.expectations
    }
    assert [step.action for step in action.steps] == ["DrawingAlong"]  # to hold the apple is no step of its own
    assert action.steps[-1].until == "target.pared == True"
    assert [(a.slot, a.holds) for a in action.after] == [("target.pared", "True")]
    assert "pared" in [slot.name for slot in action.new_slots]
    knowledge.learn_action(action)
    assert knowledge.knows_action("Paring")


def test_every_question_shows_what_was_answered_before():
    model = Imitating("Peeling")
    described(model)
    who, changes, needs, *_ = model.prompts
    assert not who.sections["so_far"] and "target: a" in changes.sections["so_far"]
    assert "target.pared: False becomes True" in needs.sections["so_far"]


def test_no_question_is_long():
    """A small model has to find in it what matters."""
    model = Imitating("Peeling")
    described(model)
    assert max(len(str(prompt)) for prompt in model.prompts) < 20_000


def test_what_goes_against_the_frame_before_is_not_offered(knowledge):
    peeling = knowledge.describer.written_actions["Peeling"]
    offered = conditions(so_far(knowledge, peeling))
    assert "target.peeled == True" not in offered  # it would be done already
    assert "target.peeled == False" not in offered  # nobody can undo it
    assert offered["target.present == True"] == "else Searching"


def test_an_answer_that_contradicts_itself_goes_back():
    twice = {"action": "Rubbing", "roles": [{"name": n, "value": "target"} for n in ("target", "tool")], "repeats": True}
    model = Imitating("Peeling", StepsContract=[{"before": None, "main": twice | {"words": "rub it"}, "after": None}])
    _, action = described(model)
    assert model.asked.count("StepsContract") == 2
    second = model.prompts[model.asked.index("StepsContract") + 1]
    assert "Nobody plays two roles in a step" in second.sections["problems_with_your_last_answer"]
    assert action.steps


def test_what_was_done_is_called_after_the_verb():
    """Whatever else is true of it then, so that it has the same name each time."""
    said = {"passes": False, "same_as": "target.cut == True", "released": None}
    model = Imitating("Peeling", ChangesContract=[said | {"done": "sharp"}, said | {"done": "pared"}])
    _, action = described(model)
    second = model.prompts[model.asked.index("ChangesContract") + 1]
    assert "sharp is not the past participle" in second.sections["problems_with_your_last_answer"]
    assert [(a.slot, a.holds) for a in action.after] == [("target.pared", "True"), ("target.cut", "True")]
    assert [(a.slot, a.holds) for a in action.before] == [("target.pared", "False"), ("target.cut", None)]


def test_a_property_that_a_condition_needs_becomes_a_slot():
    needs = {"hand": "tool", "where": None, "also": ["target.washed == True"]}
    _, action = described(Imitating("Peeling", NeedsContract=[needs]))
    assert "washed" in [slot.name for slot in action.new_slots]


@pytest.mark.parametrize("where", ["target", None])
@pytest.mark.parametrize("also", [["target.washed == True", "target.cooked == True"], ["target.cooked == True", "target.washed == True"]])
def test_conditions_come_in_one_order_whatever_was_said_first(where, also):
    _, action = described(Imitating("Peeling", NeedsContract=[{"hand": "tool", "where": where, "also": also}]))
    assert [(x.condition, x.sentence) for x in action.expectations] == [
        ("target.present == True", "the target is where it is believed to be"),
        ("target.cooked == True", "the target is cooked"),
        ("target.washed == True", "the target is washed"),
        ("tool.held == True", "the tool is in the hand"),
        ("robot.location == target.location", "the robot is where the target is"),
    ]


def test_who_leaves_something_has_it_in_the_hand_and_goes_there():
    """So neither is asked, and neither can be forgotten."""
    left = {"done": "pared", "passes": False, "same_as": None, "released": {"what": "tool", "where": "target.location"}}
    model = Imitating("Peeling", ChangesContract=[left], NeedsContract=[{"also": []}])
    _, action = described(model)
    assert [x.condition for x in action.expectations] == [
        "target.present == True", "tool.held == True", "robot.location == target.location",
    ]  # fmt: skip
    after = {a.slot: a.holds for a in action.after}
    assert after["tool.held"] == "False" and after["robot.hand_empty"] == "True"


def test_what_is_left_where_it_is_itself_is_not_left():
    left = {"done": "pared", "passes": False, "same_as": None, "released": {"what": "tool", "where": "tool.location"}}
    _, action = described(Imitating("Peeling", ChangesContract=[left]))
    assert [(a.slot, a.holds) for a in action.after] == [("target.pared", "True")]


def test_whoever_holds_the_target_goes_to_the_next_one_that_has_a_place():
    """Else the robot would have the thing in its hand and be nowhere near what it is done with."""
    _, action = described(Imitating("Peeling", NeedsContract=[{"hand": "target", "where": None, "also": []}]))
    assert "robot.location == tool.location" in [x.condition for x in action.expectations]


def test_a_known_action_is_only_done_with_what_it_can_be_done_with():
    """A knife cannot be poured, so the model is told what is wrong and says something else."""
    poured = {"action": "Pouring", "roles": [{"name": "substance", "value": "tool"}], "repeats": False, "words": "pour it"}
    model = Imitating("Peeling", StepsContract=[{"before": None, "main": poured, "after": None}])
    _, action = described(model)
    second = model.prompts[model.asked.index("StepsContract") + 1]
    assert "The substance of Pouring has to be a" in second.sections["problems_with_your_last_answer"]
    assert [step.action for step in action.steps] == ["DrawingAlong"]


def test_roles_have_the_names_that_known_actions_have(knowledge):
    question = ActionSoFar.begin(knowledge, "Paring", None, "pare the apple")
    names = {role.name for action in knowledge.describer.written_actions.values() for role in action.roles}
    assert {role.name for role in question.players.values()} <= names - {"target"}
    form = WhoContract().schema(question)["properties"]["others"]["items"]["properties"]["role"]
    assert form["enum"] == list(question.players)


def test_what_is_only_good_to_know_can_stay_open():
    _, action = described(Imitating("Peeling", BesidesContract=[DescriberError("No idea.")] * 3))
    assert action.steps and not action.parameters


def test_what_the_action_cannot_do_without_cannot():
    with pytest.raises(DescriberError, match="No idea"):
        described(Imitating("Peeling", StepsContract=[DescriberError("No idea.")] * 3))


# Whether it has a place in a household ------------------------------------------------------------------------


def outside(knowledge):
    told = knowledge.describer.written_actions["Peeling"]
    return WhoContract().as_answer(so_far(knowledge, told)) | {"outside_household": "People do it in the kitchen."}


def test_a_refusal_is_asked_about_once_more(knowledge):
    model = Imitating("Peeling", WhoContract=[outside(knowledge)], HouseholdContract=[{"at_home": True}])
    _, action = described(model)
    assert model.asked[:3] == ["WhoContract", "HouseholdContract", "WhoContract"] and action.steps


def test_a_refusal_that_is_meant_stands(knowledge):
    model = Imitating("Peeling", WhoContract=[outside(knowledge)], HouseholdContract=[{"at_home": False}])
    with pytest.raises(OutsideError):
        described(model)


# The examples -------------------------------------------------------------------------------------------------


def test_examples_have_the_form_of_the_answer(knowledge):
    """They are actions on file, read back in the very form that is asked for."""
    for name in ("Peeling", "Wiping", "Closing", "Covering"):
        told = knowledge.describer.written_actions[name]
        question = so_far(knowledge, told)
        for step in (WhoContract(), ChangesContract(), NeedsContract(), StepsContract(), BesidesContract()):
            answer = step.as_answer(question)
            if not violations(step.schema(question), answer):
                assert isinstance(step.read(question, answer), ActionDescription)
        assert question.like_it


def test_every_question_can_be_put_without_a_library():
    knowledge = KnowledgeBase(describer=Lookalike())
    question = ActionSoFar.begin(knowledge, "Paring", None, "pare the apple")
    assert "Food" in str(WhoContract().prompt(question)) and not WhoContract().examples(question)


def test_a_role_says_what_usually_plays_it():
    said = {"tool": {"usual": "Peeler", "confidence": 0.6, "others": ["Knife"]}}
    _, action = described(Imitating("Peeling", PlayersContract=[said]))
    [tool] = [role for role in action.roles if role.name == "tool"]
    assert (tool.typical, tool.fits) == ("Peeler", ("Peeler", "Knife"))


def test_a_special_case_says_only_what_is_different():
    model = Imitating("Cutting")
    knowledge = KnowledgeBase(describer=household(StepByStep(model=model)))
    knowledge.action_or_new("Cutting")
    model.at_first["SpecialCaseContract"] = [{"special_case_of": "Cutting"}]
    [action] = StepByStep(model=model).describe_action(knowledge, "Dicing", None, "dice the apple")
    assert action.parent == "Cutting" and not any(role.name == "target" for role in action.roles)
    assert action.completed_by(knowledge.action("Cutting").described_by).steps
