"""How a language model is asked, and what is not accepted from it.  All answers here were written by hand."""

import pytest
from .conftest import when

from kr_systems.knowledge_systems.causal import CausalError, CausalSystem, NoSuchModel, Prepared
from kr_systems.knowledge_systems.causal.checks import problems_of, read
from kr_systems.knowledge_systems.causal.questions import AskedAction, CausesOfAnAction, plain


def ask(answer, name="water a plant", **things):
    system = CausalSystem()
    model = Prepared(answers={name: answer})
    with system.asking(model) as asked:
        try:
            return system.model_of(name, **things), asked, model
        except NoSuchModel as error:
            return error, asked, model


def test_nobody_is_asked_twice(answer, tmp_path):
    system = CausalSystem(learned=tmp_path / "learned.json")
    with system.asking(Prepared(answers={"water a plant": answer})) as asked:
        system.model_of("water a plant"), system.model_of("Water  a plant")
    assert len(asked.calls) == 1
    again = CausalSystem(learned=tmp_path / "learned.json")
    assert again.model_of("water a plant").said_by == "prepared answers"
    assert again.forget("water a plant")
    with pytest.raises(NoSuchModel, match="A model can be asked"):
        again.model_of("water a plant")


def test_things_take_the_place_of_names(answer):
    can = object()
    model, _, _ = ask(answer, can=can)
    assert model.variable("fill_level").about is can and model.variable("pot_size").about == "pot"
    with pytest.raises(CausalError, match="Nobody called spoon"):
        system = CausalSystem()
        with system.asking(Prepared(answers={"water a plant": answer})):
            system.model_of("water a plant")
        system.model_of("water a plant", spoon=1)


def test_evidence_is_kept_from_one_time_to_the_next(answer):
    from kr_systems.knowledge_systems.causal import compare

    system = CausalSystem()
    with system.asking(Prepared(answers={"water a plant": answer})):
        compare(system.model_of("water a plant"), source="a person", tilt_speed="fast", flow="gentle")
    assert [each.agrees for each in system.model_of("water a plant", can=object()).mechanisms[0].evidence] == [False]


def test_a_wrong_answer_is_asked_again_with_what_was_wrong(answer):
    import copy

    wrong = copy.deepcopy(answer)
    wrong["variables"][5]["usual"] = "much"
    found, asked, model = ask([wrong, answer])
    assert found.name == "water a plant" and len(asked.calls) == 2
    assert "the rules give nothing" in model.asked[1].text


def test_what_is_no_action_has_no_model():
    empty = {"found": "nothing can turn out differently", "participants": [], "variables": [], "mechanisms": []}
    error, _, _ = ask(empty, "the number seven")
    assert "nothing can turn out differently" in str(error)


def test_a_named_action_is_always_asked_with_its_roles():
    contract = CausesOfAnAction()
    system, model = CausalSystem(), Prepared(answers={})
    system._library = type(system._library)(None, sorts=("actions",))
    with system.asking(model), pytest.raises(NoSuchModel):
        system.model_of("PouringAction", object=1)
    assert "hand, object, contents, goal" in model.asked[0].text
    assert contract.question(AskedAction(name="x")).form == model.asked[0].form


def test_names_are_written_in_one_way():
    assert plain("Half-Full") == plain("half_full") == "half full"


def change(answer, what):
    variables, mechanisms = answer["variables"], answer["mechanisms"]
    match what:
        case "circle":
            variables[0]["role"] = "follows"
            mechanisms.append(
                {"effect": "tilt speed", "how": "", "rules": [{"when": [{"variable": "spilled", "is": ["much"]}], "then": "slow"}], "otherwise": "medium"}
            )
        case "idle cause":
            for each in mechanisms[0]["rules"]:
                each["when"].append({"variable": "pot size", "is": ["small", "large"]})
        case "idle rule":
            mechanisms[1]["rules"].append(mechanisms[1]["rules"][0] | {"then": "little"})
        case "never":
            variables[4]["values"].append("none")
        case "acts on nothing":
            variables.append(variables[0] | {"name": "colour of can", "values": ["red", "blue"], "usual": "red"})
        case "usually bad":
            variables[5]["wanted"] = ["much"]
        case "no mechanism":
            mechanisms.pop(0)
        case "chosen and decided":
            variables[4]["role"] = "chosen"
        case "unknown value":
            mechanisms[0]["otherwise"] = "dripping"
        case "nothing to choose":
            variables[0]["role"] = variables[1]["role"] = "given"
        case "cannot fail":
            variables[5]["wanted"] = ["nothing", "little", "much"]
    return answer


@pytest.mark.parametrize(
    ("what", "told"),
    [
        ("circle", "act on each other in a circle"),
        ("idle cause", "to change it alone never changes flow"),
        ("idle rule", "never decides"),
        ("never", "flow can never be none"),
        ("acts on nothing", "colour of can acts on no outcome"),
        ("usually bad", "The usual case has to be a success"),
        ("no mechanism", "there is no mechanism for it"),
        ("chosen and decided", "so it cannot have a mechanism"),
        ("unknown value", "dripping, which is none of its values"),
        ("nothing to choose", "Nothing can be chosen"),
        ("cannot fail", "so nothing can go wrong with it"),
    ],
)
def test_what_cannot_be_right(answer, what, told):
    assert problems_of(read(answer)) == []
    assert any(told in each for each in problems_of(read(change(answer, what)))), problems_of(read(answer))


def test_every_answer_in_the_library_passes_the_checks():
    system = CausalSystem()
    assert len(system.models) == len(system._library["actions"]) >= 7
    assert all(each.what_if().is_success for each in system.models)


def test_what_a_robot_can_set_is_named_or_left_out(answer):
    system = CausalSystem(library=None)
    model = Prepared(answers={"water a plant": [answer | {"left_out": []}, answer | {"left_out": ["colour of can"]}]})
    with system.asking(model) as asked:
        assert system.ask_again("water a plant", consider=("tilt_speed", "colour of can"))
    assert asked.calls[0].problems == ("colour of can has to be either a variable under exactly this name, or left out.",)
    assert "left_out" in model.asked[0].form["properties"] and "left_out" not in CausesOfAnAction().question(AskedAction(name="x")).form["properties"]


def test_the_same_in_other_words_is_no_mechanism(answer):
    flow = next(each for each in answer["variables"] if each["name"] == "flow")
    flow.update(name="can speed", values=["slow", "medium", "fast"], usual="medium")
    answer["mechanisms"][0] = {"effect": "can speed", "how": "", "rules": [when("slow", tilt_speed="slow"), when("fast", tilt_speed="fast")], "otherwise": "medium"}
    for rule in answer["mechanisms"][1]["rules"]:
        for each in rule["when"]:
            if each["variable"] == "flow":
                each.update(variable="can speed", **{"is": ["fast"]})
    answer["variables"] = [each for each in answer["variables"] if each["name"] != "fill level"]
    assert any("says the same as tilt speed" in each for each in problems_of(read(answer)))
