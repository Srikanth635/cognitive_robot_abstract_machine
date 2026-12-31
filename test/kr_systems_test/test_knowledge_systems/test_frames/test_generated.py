"""Actions nobody wrote a class for: their descriptions, their classes, and what is wrong with a bad one."""

import dataclasses
import json

import pytest

from kr_systems.knowledge_systems.frames import ExampleDescriber, KnowledgeBase, Lookalike
from kr_systems.knowledge_systems.frames.frame_classes.actions import Action, PickingUp
from kr_systems.knowledge_systems.frames.frame_classes.entities import Bowl, Cup, Item, Robot, Surface, Vessel
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import DescriberError
from kr_systems.knowledge_systems.frames.frame_classes.expectations import Verdict
from kr_systems.knowledge_systems.frames.frame_classes.expressions import AllOf, ExpressionError, Not, SlotOf, evaluate, parse, paths
from kr_systems.knowledge_systems.frames.frame_classes.frame import UnknownValue
from kr_systems.knowledge_systems.frames.frame_classes.generated import (
    Argument,
    GeneratedAction,
    GeneratedExpectation,
    Goal,
    NewSlot,
    Parameter,
    RepairBy,
    Role,
    DescribedStep,
    usual_repair,
)
from kr_systems.knowledge_systems.frames.frame_classes.records import json_schema, pack, unpack
from kr_systems.knowledge_systems.frames.frame_classes.transitions import Aspect
from kr_systems.knowledge_systems.frames.knowledge.base import Origin
from kr_systems.knowledge_systems.frames.knowledge.checks import ActionChecker, brings_about, check_actions
from kr_systems.knowledge_systems.frames.knowledge.conflicts import Person
from kr_systems.knowledge_systems.frames.reading.instructions import gerund


class SaysNo(Person):
    def answer(self, conflict):
        return False


@pytest.fixture
def knowledge():
    return KnowledgeBase(describer=ExampleDescriber())


def example(name):
    return next(d for d in ExampleDescriber()._actions if d.name == name)


def motions(report, *names):
    return [step for step in report.steps if step.startswith(names)]


# The expression language --------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "__import__('os').system('true')",
        "target.__class__",
        "target._secret",
        "open('x')",
        "target.weight.real()",
        "[x for x in target]",
        "lambda: 1",
        "target['weight']",
        "'text'",
        "2 ** 99999",
        "min(*target)",
        "1 +",
        "target.weight * 2",
        "max(target.weight, 1)",
        "1 + " * 100 + "1",
    ],
)
def test_expressions_can_do_nothing_else(text):
    with pytest.raises(ExpressionError):
        evaluate(text, PickingUp(robot=Robot(), target=Cup()))


def test_expressions_read_slots_and_compare():
    action = PickingUp(robot=Robot(), target=Cup())
    assert evaluate("target.weight <= robot.payload and not target.held", action) is True
    assert paths("target.weight < robot.payload") == [["target", "weight"], ["robot", "payload"]]
    with pytest.raises(UnknownValue):
        evaluate("target.location == robot.location", action)
    with pytest.raises(ExpressionError, match="cannot be worked out"):
        evaluate("target.weight < target", action)


@pytest.mark.parametrize(
    "text",
    [
        "target.weight <= robot.payload",
        "target.held == False and target.location == home",
        "(target.broken or target.location == origin) and (not target.used == True)",
        "target.material == 'glass'",
        "amount > -2.5",
    ],
)
def test_a_condition_is_an_object_that_can_be_written_again(text):
    assert str(parse(text)) == text and parse(str(parse(text))) == parse(text)


def test_the_parts_of_a_condition_can_be_looked_at():
    condition = parse("not target.held and target.location.clear")
    assert condition == AllOf((Not(SlotOf("target", "held")), SlotOf("target", "location.clear")))
    assert condition.slots == (SlotOf("target", "held"), SlotOf("target", "location.clear"))
    assert str(condition.canonical()) == "target.held == False and target.location.clear == True"


def test_a_method_of_an_action_tells_its_condition():
    conditions = [str(expectation.formula) for expectation in PickingUp.written_expectations()]
    assert conditions == [
        "robot.hand_empty == True", "target.present == True", "robot.location == target.location",
        "target.weight <= robot.payload",
    ]  # fmt: skip
    repairs = [usual_repair(expectation) for expectation in PickingUp.written_expectations()]
    assert repairs == [
        ("EmptyingHand", {}),
        ("Searching", {"target": "target"}),
        ("Navigating", {"target": "target.location"}),
        None,
    ]


# From a description to a class -------------------------------------------------------


def test_a_description_becomes_an_action_class(knowledge):
    pouring = knowledge.action_or_new("Pouring")
    assert pouring.__mro__[1:4] == (knowledge.action("Transferring"), GeneratedAction, Action)
    assert knowledge.origin(pouring) is Origin.HANDWRITTEN and knowledge.is_provisional("Pouring")
    action = pouring(robot=Robot(), substance=knowledge.kind("Substance")(), source=Vessel(), target=Bowl())
    assert action.amount == 200.0
    large_enough = next(x for x in knowledge.expectations(pouring) if "amount <=" in x.condition)
    assert large_enough.check(action).verdict is Verdict.SATISFIED  # as bowls usually are
    action.target.observe("capacity", 100.0)
    assert large_enough.check(action).verdict is Verdict.VIOLATED


def test_written_classes_stay_as_they_were(knowledge):
    knowledge.learn_action(example("Wiping"))
    assert "clean" in knowledge.slots(Surface) and not hasattr(Surface, "clean")
    assert "clean" not in KnowledgeBase(describer=Lookalike()).slots(Surface)


@pytest.mark.parametrize("name", ["Wiping", "Pouring", "Scooping", "Opening", "Serving"])
def test_examples_pass_the_checks(knowledge, name):
    described = knowledge.describer.describe_action(knowledge, name, None, None)
    assert described[-1].name == name and check_actions(knowledge, described, name) == []


def changed(**changes):
    return dataclasses.replace(example("Wiping"), **changes)


def timed(**changes):
    return changed(parameters=(Parameter(name="duration", typical=30.0, confidence=0.5, unit="s"),), **changes)


def step(action="Rubbing", until=None, words="rub it", **roles):
    fillers = tuple(Argument(name=name, value=value) for name, value in roles.items())
    return changed(steps=(DescribedStep(action=action, roles=fillers, until=until, repeats=False, words=words),))


BAD = {
    "must be called Wiping": changed(name="Mopping"),
    "exists already": changed(name="Placing"),
    "role called target": changed(roles=(Role(name="tool", kind="Item", prepositions=("with",)),)),
    "Spaceship is not a known class": changed(
        roles=(Role(name="target", kind="Spaceship", prepositions=("",)),), expectations=(), before=(), after=()
    ),
    "introduced by 'with'": changed(
        roles=(
            Role(name="target", kind="Surface", prepositions=("", "with")),
            Role(name="tool", kind="Item", prepositions=("with",)),
        )
    ),
    "'roles' cannot be used": changed(parameters=(Parameter(name="roles", typical=1.0, confidence=0.5, unit="s"),)),
    "Surface has no slot clean": changed(new_slots=()),
    "something of that name": changed(new_slots=(NewSlot(kind="Item", name="weight", yes_or_no=False),)),
    "There is no cloth": changed(expectations=(GeneratedExpectation(condition="cloth.held == True", sentence="x"),)),
    "must give a bool": timed(expectations=(GeneratedExpectation(condition="duration", sentence="x"),)),
    "cannot be worked out": timed(expectations=(GeneratedExpectation(condition="duration < tool", sentence="x"),)),
    "is not a thing": timed(
        expectations=(
            GeneratedExpectation(
                condition="tool.held == True", sentence="x", otherwise=RepairBy(action="PickingUp", target="duration")
            ),
        )
    ),
    "the target of PickingUp has to be a Item, unlike target": changed(
        expectations=(
            GeneratedExpectation(
                condition="tool.held == True", sentence="x", otherwise=RepairBy(action="PickingUp", target="target")
            ),
        )
    ),
    "at least one step": changed(steps=()),
    "must be a short phrase": step(words="rub it " * 40),
    "must not have numbers": step(words="press with 5 N"),
    "Levitating is neither a known action nor a movement": step("Levitating"),
    "Wiping cannot be a step of itself": step("Wiping"),
    "Rubbing has no role speed": step(speed="target"),
    "PickingUp has no role along": step("PickingUp", along="target"),
    "cloth is neither a role of the action nor a class": step(target="cloth"),
    "Starship is not a known class": step(target="Starship"),
    "Surface has no slot shiny": step(until="target.shiny == True"),
    "'target' must give a bool": step(until="target"),
    "must be a slot of a role": changed(after=Aspect.all({"clean": "True"})),
    "the frame before needs it as well": changed(before=()),
    "but tool.held == True is expected": changed(before=Aspect.all({"tool.held": "False", "target.clean": "False"})),
    "'duration' must give a bool": timed(before=Aspect.all({"target.clean": "duration"})),
}


@pytest.mark.parametrize("complaint", BAD)
def test_bad_descriptions_are_explained(knowledge, complaint):
    assert complaint in " ".join(ActionChecker(knowledge, BAD[complaint]).check("Wiping"))


def test_what_an_action_brings_about(knowledge):
    assert brings_about(PickingUp, Goal(kind="Cup", slot="held", value=True), Cup)
    assert not brings_about(PickingUp, Goal(kind="Cup", slot="held", value=False), Cup)
    assert knowledge.action_for(Goal(kind="Cup", slot="held", value=True)) == "PickingUp"


def test_descriptions_survive_json():
    pouring = example("Pouring")
    assert unpack(type(pouring), pack(pouring)) == pouring


def test_the_schema_is_closed():
    def visit(schema):
        if schema.get("type") == "object":
            assert schema["additionalProperties"] is False and set(schema["required"]) >= {*schema["properties"]} - {
                "least",
                "most",
                "fits",
            }
            for inner in schema["properties"].values():
                visit(inner)
        for inner in [*schema.get("anyOf", []), *([schema["items"]] if "items" in schema else [])]:
            visit(inner)

    schema = json_schema(type(example("Wiping")), leave_out=("origin",))
    visit(schema)
    assert "origin" not in schema["properties"]


@pytest.mark.parametrize(
    "verb, name",
    [
        ("wipe", "Wiping"),
        ("pour", "Pouring"),
        ("cut", "Cutting"),
        ("open", "Opening"),
        ("transfer", "Transferring"),
        ("offer", "Offering"),
        ("tie", "Tying"),
    ],
)
def test_verbs_name_actions(verb, name):
    assert gerund(verb) == name


# In the kitchen ----------------------------------------------------------------------


def test_an_unusable_example_is_reported(knowledge):
    knowledge.describer._actions = [changed(steps=())]
    with pytest.raises(DescriberError, match="at least one step"):
        knowledge.action_or_new("Wiping")


def test_new_slots_reach_things_already_imagined(knowledge):
    from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot
    from kr_systems.knowledge_systems.frames.knowledge.imagination import Imagination

    imagination = Imagination(knowledge=knowledge, context="k")
    cup = imagination.the("Cup", Item)
    knowledge.learn_slot(Item, Slot(name="labelled", yes_or_no=True))
    imagination.recognise()
    assert cup.labelled is None and "labelled" in cup.beliefs


# As others get them ------------------------------------------------------------------


def test_everything_is_there_after_loading(knowledge, tmp_path):
    knowledge.action_or_new("Pouring")
    knowledge.action_or_new("Wiping")
    knowledge.save(tmp_path / "learned.json")
    loaded = KnowledgeBase.load(tmp_path / "learned.json", ExampleDescriber())
    assert loaded == knowledge
    pouring = loaded.action("Pouring")
    assert [str(x) for x in loaded.expectations(pouring)] == [
        str(x) for x in knowledge.expectations(knowledge.action("Pouring"))
    ]


def test_steps_that_were_only_words_can_still_be_read(knowledge, tmp_path):
    knowledge.action_or_new("Pouring")
    path = tmp_path / "learned.json"
    knowledge.save(path)
    saved = json.loads(path.read_text())
    saved["format"] = 3
    for action in saved["learned_actions"].values():
        action["steps"] = [step["words"] for step in action["steps"]]
    path.write_text(json.dumps(saved))
    steps = KnowledgeBase.load(path, ExampleDescriber()).action("Pouring").described_by.steps
    assert [step.words for step in steps] == [step.words for step in example("Pouring").steps]
    assert not any(step.action or step.roles for step in steps)


@pytest.mark.parametrize("name", ["Wiping", "Pouring", "Scooping", "Opening", "Serving"])
def test_a_frame_says_how_it_is_usually_done(knowledge, name):
    steps = knowledge.action_or_new(name).described_by.steps
    assert 1 <= len(steps) <= 4 and not any(character.isdigit() for step in steps for character in step.words)
    assert all(step.action for step in steps)
