"""One entry that somebody has spoiled in a file costs nothing but that entry."""

import json

import pytest

from kr_systems.knowledge_systems.causal import CausalModel, CausalSystem, NoSuchModel, Prepared, compare

PLANT = "water a plant"


def entry(answer):
    return {"model": "somebody", "when": "", "answer": answer}


def spoiled(answer, way):
    """
    :return: The same answer as somebody may have left it in the file.
    """
    match way:
        case "no variables":
            del answer["variables"]
        case "nothing found":
            del answer["found"]
        case "no such cause":
            answer["mechanisms"][0]["rules"][0]["when"][0]["variable"] = "moon"
        case "text for a list":
            answer["mechanisms"] = "none"
    return answer


WAYS = ("no variables", "nothing found", "no such cause", "text for a list")


@pytest.mark.parametrize("way", WAYS)
def test_a_wrong_answer_hides_none_that_the_system_came_with(tmp_path, answer, way):
    file = tmp_path / "learned.json"
    bad = spoiled(answer, way)
    file.write_text(json.dumps({"actions": {"Pouring": entry(bad), PLANT: entry(bad)}, "earlier": {}}))
    system, fresh = CausalSystem(learned=file), CausalSystem()
    assert system.model_of("Pouring").said_by == fresh.model_of("Pouring").said_by
    assert {each.name for each in system.models} == {each.name for each in fresh.models}
    assert len([each for each in system.stored if isinstance(each, CausalModel)]) == len(fresh.models)
    assert {*system.unusable} == {"Pouring", PLANT} and all(system.unusable.values())
    with pytest.raises(NoSuchModel, match="cannot be right"):
        system.model_of(PLANT)


def test_a_wrong_answer_is_asked_for_again_and_others_stay_in_the_file(tmp_path, answer):
    file = tmp_path / "learned.json"
    actions = {PLANT: entry({"found": "causes and effects"}), "other": entry({})}
    file.write_text(json.dumps({"actions": actions, "earlier": {}}))
    system = CausalSystem(learned=file, library=None)
    with system.asking(Prepared(answers={PLANT: answer})):
        assert system.model_of(PLANT).variables
    assert {*system.unusable} == {"other"}
    assert json.loads(file.read_text())["actions"]["other"] == entry({}), "so that somebody can put it right"
    assert system.forget("other") and not system.unusable


@pytest.mark.parametrize("bad", [{"action": PLANT}, {"action": PLANT, "observed": "much"}, {"action": PLANT, "observed": {"flow": ["strong"]}}, {"observed": {}}])
def test_a_wrong_run_costs_no_other(tmp_path, answer, bad):
    file, runs = tmp_path / "learned.json", tmp_path / "learned.runs.json"
    file.write_text(json.dumps({"actions": {PLANT: entry(answer)}, "earlier": {}}))
    good = {"action": PLANT, "observed": {"flow": "strong"}}
    runs.write_text(json.dumps({"runs": {"1": entry(bad), "2": entry(good)}}))
    system = CausalSystem(learned=file)
    model = system.model_of(PLANT)
    assert [each.observed for each in model.runs] == [{"flow": "strong"}]
    assert {*system.unusable_runs} == {"1"}
    compare(model, source="a robot", spilled="much")
    assert json.loads(runs.read_text())["runs"]["1"] == entry(bad)
    assert len(CausalSystem(learned=file).model_of(PLANT).runs) == 2


def test_a_wrong_link_between_steps_hides_none_that_the_system_came_with(tmp_path):
    steps = (("PickingUp", {"object": "mug"}), ("Carrying", {"object": "mug"}))
    fresh = CausalSystem().sequence(*steps)
    links = {"sequences": {fresh.name: entry({"links": [{"effect": "moon"}]})}}
    (tmp_path / "learned.links.json").write_text(json.dumps(links))
    assert len(CausalSystem(learned=tmp_path / "learned.json").sequence(*steps).mechanisms) == len(fresh.mechanisms)
