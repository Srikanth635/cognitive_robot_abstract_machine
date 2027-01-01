"""What a model is asked, and what of its answers is refused.  The answers are written down here."""

import copy
import functools
import json

import pytest
from kr_systems import violations

from kr_systems.knowledge_systems.image_schemas import ACTIONS, ImageSchemaError, ImageSchemas, NoSuchEvent, Prepared, Support
from kr_systems.knowledge_systems.image_schemas.checks import problems_of, read
from kr_systems.knowledge_systems.image_schemas.playing import played
from kr_systems.knowledge_systems.image_schemas.questions import FORM, AskedEvent, ScenesOfAnEvent

EVENT = "put a ball into a box"


def so(schema, first, second="none"):
    return {"schema": schema, "first": first, "second": second}


def move(mover, start="none", goal="none", way="along a path"):
    return {"mover": mover, "start": start, "goal": goal, "way": way}


def scene(words, *, begins=(), ends=(), moves=()):
    return {"words": words, "begins": [*begins], "ends": [*ends], "moves": [*moves]}


BALL = {
    "found": "event with things",
    "participants": [{"name": n, "kind": k} for n, k in (("hand", "hand"), ("ball", "thing"), ("box", "thing"), ("floor", "place"))],
    "at_start": [so("Support", "ball", "floor"), so("Support", "box", "floor"), so("Opening", "box")],
    "scenes": [
        scene("the hand reaches for the ball", moves=[move("hand", goal="ball")]),
        scene("it lifts the ball", begins=[so("Link", "ball", "hand")], ends=[so("Support", "ball", "floor")], moves=[move("hand", "floor", "box")]),
        scene("the ball is in the box", begins=[so("Containment", "ball", "box")]),
        scene("the hand lets go", ends=[so("Link", "ball", "hand")], moves=[move("hand", "box")]),
    ],
}


def problems(change):
    data = copy.deepcopy(BALL)
    change(data)
    assert not violations(FORM, data)
    return " ".join(problems_of(read(data)))


def test_a_good_answer_has_no_problems():
    assert problems(lambda data: None) == ""


@pytest.mark.parametrize(
    ("change", "says"),
    [
        (lambda d: d["at_start"].pop(2), "box has no free opening"),
        (lambda d: d["scenes"][1]["moves"].clear(), "neither of the two moves"),
        (lambda d: d["scenes"][1]["begins"].clear(), "ends, but it was not so before"),
        (lambda d: d["scenes"][2]["begins"].clear(), "nothing begins or ends"),
        (lambda d: d["scenes"][3]["ends"].append(so("Containment", "ball", "box")), "Nothing supports, contains or holds ball at the end"),
        (lambda d: d["at_start"].append(so("Support", "ball", "sofa")), "'sofa' is not one of the participants"),
        (lambda d: d["participants"].append({"name": "cat", "kind": "living being"}), "'cat' takes part in nothing"),
        (lambda d: d["scenes"][0]["moves"].append(move("box", goal="ball")), "nothing moves box"),
        (lambda d: d["scenes"][0]["moves"].append(move("floor")), "a place stays where it is"),
        (lambda d: d["at_start"].append(so("Contact", "ball", "ball")), "the same participant twice"),
        (lambda d: d["at_start"].append(so("Contact", "ball")), "needs a second participant"),
        (lambda d: d["at_start"].append(so("Blockage", "floor", "box")), "a place goes nowhere"),
        (lambda d: d["scenes"][1]["begins"].append(so("Covering", "ball", "box")), "is covered and has a free Opening as well"),
        (lambda d: d["scenes"].__delitem__(slice(1, None)), "at least two scenes"),
    ],
)
def test_what_cannot_be_right_is_said(change, says):
    assert says in problems(change)


def test_what_goes_into_a_substance_needs_no_opening():
    def into_sand(data):
        data["participants"][2]["kind"] = "substance"
        data["at_start"].pop(2)

    assert problems(into_sand) == ""


def test_only_the_closest_container_is_named():
    def change(data):
        data["participants"].append({"name": "room", "kind": "place"})
        data["at_start"] += [so("Containment", "box", "room"), so("Containment", "ball", "room")]

    assert "Name only the closest container" in problems(change)


def test_reaching_for_a_thing_does_not_move_it_and_putting_it_down_does():
    data = copy.deepcopy(BALL)
    data["scenes"][1] = scene("it grips the ball", begins=[so("Link", "ball", "hand")], moves=[move("hand", goal="ball")])
    assert "ball" not in played(read(data))[1].moving
    data["scenes"][2:] = [
        scene(
            "it puts the ball into the box and lets go",
            begins=[so("Containment", "ball", "box")],
            ends=[so("Link", "ball", "hand"), so("Support", "ball", "floor")],
            moves=[move("hand", goal="box")],
        )
    ]
    assert "ball" in played(read(data))[2].moving and problems_of(read(data)) == []


def test_an_answer_is_asked_for_once_and_kept(tmp_path):
    file = tmp_path / "learned.json"
    system, ball = ImageSchemas(learned=file), object()
    with system.asking(Prepared(answers={EVENT: BALL})) as asked:
        event = system.imagine(EVENT, ball=ball)
        assert system.imagine(EVENT).name == EVENT
    assert len(asked.calls) == 1 and asked.learned == [EVENT]
    assert event.gained[0].contained is ball and event.said_by == asked.model.name
    again = ImageSchemas(learned=file)
    assert EVENT in [each.name for each in again.events]
    assert again.forget(EVENT) and not again.forget(EVENT)


def test_a_wrong_answer_goes_back_and_is_refused_in_the_end():
    wrong = copy.deepcopy(BALL)
    wrong["at_start"].pop(2)
    system = ImageSchemas()
    with system.asking(Prepared(answers={EVENT: wrong})) as asked, pytest.raises(NoSuchEvent, match="no free opening"):
        system.imagine(EVENT)
    assert len(asked.calls) == ScenesOfAnEvent.attempts and EVENT not in [each.name for each in system.events]


def test_what_is_no_event_is_kept_too():
    nothing = {"found": "nothing moves or changes", "participants": [], "at_start": [], "scenes": []}
    system = ImageSchemas()
    with system.asking(Prepared(answers={"love": nothing})) as asked:
        for _ in range(2):
            with pytest.raises(NoSuchEvent, match="nothing moves or changes"):
                system.imagine("Love")
    assert len(asked.calls) == 1


def test_the_names_that_the_caller_has_are_asked_for_and_checked():
    contract, about = ScenesOfAnEvent(), AskedEvent(name=EVENT, participants=("ball", "carton"))
    assert "ball, carton" in contract.question(about).text
    assert contract.check(about, read(BALL)) == ["The participant 'carton' is missing."]


def test_harmless_slips_are_no_reason_to_ask_again():
    data = copy.deepcopy(BALL)
    data["at_start"][2] = so("Opening", "box", "box")
    data["scenes"][0]["begins"], data["at_start"] = data["at_start"], []
    assert problems_of(read(ScenesOfAnEvent().tidied(data))) == []


def test_a_coat_does_not_take_the_hook_along():
    data = {
        "found": "event with things",
        "participants": [{"name": n, "kind": k} for n, k in (("hand", "hand"), ("coat", "thing"), ("hook", "place"))],
        "at_start": [so("Link", "coat", "hand")],
        "scenes": [
            scene("the hand lifts the coat to the hook", moves=[move("hand", goal="hook")]),
            scene("the coat hangs", begins=[so("Link", "coat", "hook")], moves=[move("hand")]),
            scene("the hand lets go", ends=[so("Link", "coat", "hand")]),
        ],
    }
    assert problems_of(read(data)) == []


def test_an_action_has_the_same_roles_however_it_is_called():
    system, box = ImageSchemas(), object()
    placing = system.imagine("PlaceAction", support=box)
    assert placing.name == "Placing" and [each.supporting for each in placing.gained if isinstance(each, Support)] == [box]
    model = Prepared(answers={"Placing": BALL})
    with system.asking(model) as asked:
        assert not system.ask_again("PlaceAction")
    assert "'object' is missing" in " ".join(asked.calls[0].problems)


def test_the_system_comes_with_every_action_that_has_a_name():
    system = ImageSchemas()
    for each in ACTIONS:
        assert set(each.roles) <= set(system.imagine(each.name).participants)


def test_capitals_spaces_and_a_full_stop_make_no_other_event():
    system, said = ImageSchemas(), "pour milk from a carton into a mug"
    assert system.imagine(" Pour milk  from a carton into a mug. ").name == system.imagine(said).name == said


@pytest.mark.parametrize("name", ["NavigateAction", "MoveAndPickUpAction", "MoveAndPlaceAction", "PickAndPlaceAction"])
def test_the_model_would_be_asked_for_the_same_roles_as_the_scenes_have(name):
    system = ImageSchemas()
    [action] = [each for each in ACTIONS if each.also_called == name]
    assert list(system.imagine(name).participants) == list(action.roles)


def test_moving_first_changes_nothing_in_how_it_ends():
    system = ImageSchemas()
    for alone, moving in (("PickUpAction", "MoveAndPickUpAction"), ("PlaceAction", "MoveAndPlaceAction"), ("TransportAction", "PickAndPlaceAction")):
        ends = [{*map(str, system.imagine(each).scenes[-1].relations)} for each in (alone, moving)]
        assert ends[1] - ends[0] <= {"PartWhole(hand, robot)"} and ends[0] <= ends[1]


def with_names(**names):
    """The ball and the box under other names."""
    return json.loads(functools.reduce(lambda text, each: text.replace(f'"{each[0]}"', f'"{each[1]}"'), names.items(), json.dumps(BALL)))


def test_who_asks_first_does_not_fix_the_names_for_all_others(tmp_path):
    file, toy, said = tmp_path / "learned.json", object(), "put it away"
    others = f"{said} (bin, toy)"
    system = ImageSchemas(learned=file)
    with system.asking(Prepared(answers={said: BALL, others: with_names(ball="toy", box="bin")})) as asked:
        first = system.imagine(said, ball=object(), box=object())
        for _ in range(2):
            second = system.imagine(said, toy=toy, bin="bin")
    assert asked.learned == [said, others], "nobody is asked twice"
    assert set(first.participants) >= {"ball", "box"} and second.participants["toy"] is toy
    again = ImageSchemas(learned=file)
    assert again.imagine(said, toy=toy).name == others and again.imagine(said, ball=toy).name == said
    with pytest.raises(ImageSchemaError, match="Nobody called car"):
        again.imagine(said, car=toy)


def test_a_wrong_role_of_an_action_is_no_reason_to_ask():
    system = ImageSchemas()
    with system.asking(Prepared(answers={})) as asked, pytest.raises(ImageSchemaError, match="Nobody called cup"):
        system.imagine("PickUpAction", cup=object())
    assert asked.calls == []
