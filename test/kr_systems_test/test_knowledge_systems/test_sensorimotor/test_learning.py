"""Asking a model about other actions, with answers that were written down."""

import copy
import json

import pytest

from kr_systems.knowledge_systems.sensorimotor import (
    Action,
    LiftOff,
    NoAnswer,
    NoSuchAction,
    Prepared,
    Role,
    Sense,
    SensorimotorError,
    SensorimotorSystem,
)
from kr_systems.knowledge_systems.sensorimotor.checks import problems_of, read
from kr_systems.knowledge_systems.sensorimotor.questions import FORM, AskedAction, PhasesOfAnAction


def so(first, relation, second="none", state=""):
    return {"first": first, "relation": relation, "second": second, "state": state}


def phase(name, needs, happens, first, second, subgoal, grip, load, senses=("touch",), **more):
    return {
        "name": name,
        "needs": needs,
        "motion": {"moves": "hand", "way": "towards", "words": f"the hand does the {name}"},
        "ends_with": {"happens": happens, "first": first, "second": second},
        "subgoal": subgoal,
        "grip": dict(zip(("during", "at_the_end"), grip, strict=True)),
        "load": dict(zip(("during", "at_the_end"), load, strict=True)),
        "signals": [{"sense": each, "what": "a knock"} for each in senses],
        "rests_on": ["weight"],
        "tells": [],
        "if_it_does_not_come": {"means": "it is heavier", "response": "pull harder", "corrects": "weight"},
        "if_it_comes_too_early": {"means": "it is lighter", "response": "stop", "corrects": "none"},
    } | more


NAIL = "strike a nail with a hammer"
HOLDING = so("hand", "holds", "tool")
REACH = phase("reach", [so("tool", "rests on", "support")], "begin to touch", "hand", "tool", HOLDING, ("none", "starts"), ("none", "none"))
LIFT = phase(
    "lift", [HOLDING, so("tool", "rests on", "support")], "stop touching", "tool", "support", so("tool", "does not touch", "support"),
    ("follows the load", "follows the load"), ("rises", "reaches the weight"),
)  # fmt: skip
SWING = phase(
    "swing", [HOLDING, so("tool", "does not touch", "support")], "begin to touch", "tool", "object", so("tool", "touches", "object"),
    ("follows the load", "rises"), ("stays the same", "passes to what is touched"), ("touch", "sight", "sound"),
)  # fmt: skip
HAMMER = {
    "found": "done with the hand",
    "parts": {"object": "nail", "tool": "hammer", "support": "table", "goal": "none", "contents": "none"},
    "touching_at_start": [{"first": "tool", "second": "support"}],
    "phases": [REACH, LIFT, SWING],
}
"""The example of the paper of 2009."""


def changed(**changes):
    return copy.deepcopy(HAMMER) | changes


def test_a_model_fills_the_phases():
    system = SensorimotorSystem()
    with system.asking(Prepared(answers={NAIL: HAMMER})) as asked:
        action = system.expect(NAIL, tool="my hammer")
    reach, lift, swing = action.phases
    assert isinstance(lift.ends_with, LiftOff) and lift.ends_with.tracked_object == "my hammer"
    assert swing.ends_with.senses == set(Sense) and swing.holding == ("my hammer",)
    assert [each.brought_about_by for each in lift.preconditions] == [reach, None]
    assert {each.brought_about_by for each in swing.preconditions} == {reach, lift}
    assert action.said_by == lift.motion.said_by == "prepared answers" and action.is_hypothesis
    assert len(asked.calls) == 1 and system.expect(NAIL).events[2].with_object is Role.OBJECT
    assert any(getattr(each, "name", None) == NAIL for each in system.stored) and action.name == NAIL


def test_nobody_is_asked_outside():
    with pytest.raises(NoSuchAction, match="Nothing was learned"):
        SensorimotorSystem().expect(NAIL)
    with pytest.raises(SensorimotorError, match="Nobody can be asked"):
        SensorimotorSystem().ask_again("Placing")


def test_a_wrong_answer_is_asked_once_more():
    wrong = changed(touching_at_start=[])
    system, model = SensorimotorSystem(), Prepared(answers={NAIL: [wrong, HAMMER]})
    with system.asking(model):
        assert len(system.expect(NAIL).events) == 3
    assert "they cannot stop touching" in model.asked[1].text


def test_a_wrong_answer_is_refused_in_the_end():
    system = SensorimotorSystem()
    with system.asking(Prepared(answers={NAIL: changed(phases=[])})) as asked:
        for _ in range(2):
            with pytest.raises(NoSuchAction, match="between 1 and"):
                system.expect(NAIL)
    assert len(asked.calls) == 2


def test_an_action_that_it_came_with_can_be_asked_anew():
    """What was learned counts more than what the system came with, until it is forgotten."""
    system = SensorimotorSystem()
    before = system.expect("PickingUp").said_by
    parts = HAMMER["parts"] | {"object": "thing", "tool": "none"}
    swapped = json.loads(json.dumps(changed(phases=[REACH, LIFT], parts=parts)).replace('"tool"', '"object"').replace('"object": "none", ', "", 1))
    swapped["parts"] = parts
    with system.asking(Prepared(answers={"PickingUp": swapped})):
        assert system.ask_again("PickUpAction")
    assert system.expect("PickingUp").said_by == "prepared answers" and len(system.expect("PickingUp").phases) == 2
    assert system.forget("PickingUp") and system.expect("PickingUp").said_by == before


@pytest.mark.parametrize(
    ("phases", "problem"),
    [
        ([LIFT, SWING], "which is not so when it starts"),
        ([LIFT, SWING], "the hand touches neither"),
        ([REACH, LIFT, SWING, SWING | {"name": "again"}], "already touch"),
        ([REACH, LIFT, SWING | {"name": "lift"}], "Two phases have the name Lift"),
        ([REACH, LIFT], "tool never touches the object"),
        ([REACH, LIFT | {"needs": [so("tool", "rests on", "support")]}, SWING], "the chain is broken"),
        ([REACH, LIFT | {"needs": []}, SWING], "does not say what it needs"),
        ([REACH, LIFT | {"subgoal": HOLDING}, SWING], "was already so before it"),
        ([REACH, LIFT | {"subgoal": so("tool", "rests on", "support")}, SWING], "is not so after the event"),
        ([REACH, LIFT | {"subgoal": so("tool", "is")}, SWING], "but not in which"),
        ([REACH, LIFT | {"grip": {"during": "stays the same", "at_the_end": "stays the same"}}, SWING], 'the grip "follows the load"'),
        ([REACH | {"grip": {"during": "rises", "at_the_end": "starts"}}, LIFT, SWING], 'grip and load are "none"'),
        ([REACH, LIFT | {"signals": [{"sense": "sight", "what": "it rises"}]}, SWING], "so the event is felt by touch"),
        ([REACH, LIFT | {"signals": []}, SWING], "how the event that ends it is sensed"),
        ([REACH | {"ends_with": {"happens": "begin to touch", "first": "hand", "second": "goal"}}], "there is none among the parts"),
        ([REACH | {"ends_with": {"happens": "begin to touch", "first": "hand", "second": "hand"}}], "two different parts"),
        ([REACH | {"ends_with": {"happens": "begins to run into", "first": "hand", "second": "tool"}}], "does not fit"),
        ([REACH, LIFT, SWING, phase("drop", [HOLDING], "stop touching", "hand", "tool", so("hand", "does not touch", "tool"),
          ("falls", "ends"), ("falls", "ends")), phase("fall", [so("hand", "does not touch", "tool")], "stop touching", "tool", "object",
          so("tool", "does not touch", "object"), ("none", "none"), ("none", "none"), ("sight",))], "the hand touches neither"),
    ],
)  # fmt: skip
def test_what_cannot_be(phases, problem):
    assert problem in " ".join(problems_of(read(changed(phases=phases))))


def test_the_hammer_can_be():
    assert problems_of(read(HAMMER)) == []


def test_a_dropped_thing_may_land():
    drop = phase("drop", [so("hand", "holds", "object")], "stop touching", "hand", "object", so("hand", "does not touch", "object"),
                 ("falls", "ends"), ("stays the same", "ends"))  # fmt: skip
    fall = phase("fall", [so("hand", "does not touch", "object")], "begin to touch", "object", "goal", so("object", "is in", "goal"),
                 ("none", "none"), ("none", "none"), ("sight", "sound"))  # fmt: skip
    parts = {"object": "ball", "tool": "none", "support": "none", "goal": "bin", "contents": "none"}
    ball = changed(parts=parts, touching_at_start=[{"first": "hand", "second": "object"}], phases=[drop, fall])
    assert problems_of(read(ball)) == []
    in_the_air = " ".join(problems_of(read(ball | {"phases": [drop]})))
    assert "hang in the air" in in_the_air
    felt = " ".join(problems_of(read(ball | {"phases": [drop, fall | {"signals": [{"sense": "touch", "what": "a knock"}]}]})))
    assert "cannot be felt by touch" in felt


def test_a_door_may_be_let_go():
    """It is fixed to something that is no part of the action, so it does not fall."""
    held, is_open = so("hand", "holds", "object"), so("object", "is", state="open")
    reach = phase("reach", [so("hand", "does not touch", "object")], "begin to touch", "hand", "object", held, ("none", "starts"), ("none", "none"))
    pull = phase("pull", [held], "goal state is reached", "object", "none", is_open, ("follows the load", "falls"), ("rises", "falls"))
    release = phase("release", [is_open], "stop touching", "hand", "object", so("hand", "does not touch", "object"), ("falls", "ends"), ("none", "none"))
    parts = {"object": "door", "tool": "none", "support": "none", "goal": "none", "contents": "none"}
    assert problems_of(read(changed(parts=parts, touching_at_start=[], phases=[reach, pull, release]))) == []


def test_no_agreed_form():
    with pytest.raises(NoAnswer):
        read({"found": "done with the hand"})
    contract, about = PhasesOfAnAction(), AskedAction(name=NAIL)
    assert contract.broken(about, HAMMER) == [] and contract.broken(about, HAMMER | {"found": "maybe"})
    assert contract.schema(about) is FORM


def test_actions_without_contact():
    system = SensorimotorSystem()
    nothing = changed(found="no contact", phases=[], touching_at_start=[])
    with system.asking(Prepared(answers={"walk": nothing})), pytest.raises(NoSuchAction, match="no contact"):
        system.expect("walk")


def test_a_file_keeps_what_was_learned(tmp_path):
    file = tmp_path / "learned.json"
    system = SensorimotorSystem(learned=file)
    with system.asking(Prepared(answers={NAIL: HAMMER}, name="somebody")):
        system.expect(NAIL)
    later = SensorimotorSystem(learned=file)
    assert later.expect(NAIL.upper()).said_by == "somebody"
    assert later.forget(NAIL) and not json.loads(file.read_text())["actions"]
    file.write_text("{")
    with pytest.raises(SensorimotorError, match="damaged"):
        SensorimotorSystem(learned=file)


@pytest.mark.parametrize("bad", [{"found": "done with the hand"}, changed(phases=[REACH, SWING])])
def test_one_bad_answer_spoils_nothing_else(tmp_path, bad):
    file = tmp_path / "learned.json"
    entry = {"model": "somebody", "when": ""}
    file.write_text(json.dumps({"actions": {NAIL: entry | {"answer": HAMMER}, "bad": entry | {"answer": bad}, "Placing": entry | {"answer": bad}}}))
    system = SensorimotorSystem(learned=file)
    assert {*system.unusable} == {"bad", "Placing"}
    said_by = {each.name: each.said_by for each in system.stored if isinstance(each, Action)}
    assert said_by.keys() == {"PickingUp", "Placing", "Pouring", "Carrying", NAIL}
    assert said_by["Placing"] == SensorimotorSystem().expect("Placing").said_by, "what the system came with counts then"
    with pytest.raises(NoSuchAction, match="cannot be right"):
        system.expect("bad")
