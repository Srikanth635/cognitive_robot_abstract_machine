"""Several things going on in one room at the same time."""

import pytest
from .test_relations import USED, dish, generator, going_on, jam, two_tables

from kr_systems.knowledge_systems.frames import InstructionInput
from kr_systems.knowledge_systems.frames.knowledge.settings import Settings, Situations


def thing(name, category, **state):
    features = {"width": 70, "height": 120, "has_handle": False}
    return {"name": name, "category": category, "features": features, "state": state}


GLASS = thing("glass_1", "Glass", broken=True)
BREAKFAST = [*USED, jam("jam_1")]


def kinds(found):
    return {found.frame, *(other.frame for other in found.besides)}


def fillers(shown, situation, terminal=""):
    return {
        shown.frame(slot.frame).grounding.entity
        for slot in shown.frame(situation).slots
        if slot.name.startswith(terminal) and slot.frame
    }


def test_people_eat_at_one_table_and_have_left_the_other():
    shown = generator().recognise(two_tables(USED, [dish("plate_3", True)], ["table_2"])).representation()
    assert kinds(shown.going_on) == {"MealInProgress", "MealFinished"}
    assert fillers(shown, "MealInProgress", "used_dishes") == {"plate_3"}
    assert fillers(shown, "MealFinished", "used_dishes") == {"plate_1", "plate_2"}
    assert not shown.going_on.unexplained and shown.going_on.fit == 1.0


def test_the_same_can_go_on_twice():
    second = [dish("plate_3", True), jam("jam_2")]
    shown = generator().recognise(two_tables(BREAKFAST, second, ["table_1", "table_2"])).representation()
    names = [shown.going_on.frame, *(other.frame for other in shown.going_on.besides)]
    assert [shown.frame(name).kind for name in names] == ["BreakfastInProgress"] * 2 and len(set(names)) == 2


def test_a_mishap_during_breakfast_is_both():
    found = going_on(two_tables(BREAKFAST, [GLASS], ["table_1"]))
    assert found.frame == "BreakfastInProgress" and kinds(found) == {"BreakfastInProgress", "MishapHappened"}
    said = "\n".join(found.lines())
    assert "at the same time: [MishapHappened]" in said and "make the room swept" in said


@pytest.mark.parametrize("people", [(), ("table_1",)])
def test_one_thing_is_one_situation(people):
    assert not going_on(two_tables(BREAKFAST, [], people)).besides
    assert not going_on(two_tables(USED, [jam("jam_1")], people)).besides  # jam alone is no breakfast


def test_nothing_is_a_part_of_two_situations():
    both = thing("glass_1", "Glass", broken=True, used=True)
    shown = generator().recognise(two_tables([*USED, both], [])).representation()
    names = [shown.going_on.frame, *(other.frame for other in shown.going_on.besides)]
    parts = [fillers(shown, name) for name in names]
    assert sum(map(len, parts)) == len(set().union(*parts))


def test_what_is_too_much_for_one_frame_is_not_too_much_for_several():
    """Cooking, a meal and a mishap: whichever is taken alone leaves more unexplained than it explains."""
    beliefs = two_tables(USED, [GLASS], ["table_1"])
    beliefs = type(beliefs).from_data(
        {
            "context": "kitchen",
            "surfaces": {"table_1": "DiningTable", "counter_1": "Countertop", "sink_1": "Sink"},
            "views": {
                "table_1": {"things": USED},
                "counter_1": {"things": [thing("knife_1", "Knife", used=True)]},
                "sink_1": {"things": [GLASS]},
            },
            "people": [{"name": "person 1", "at": "table_1"}, {"name": "person 2", "at": "counter_1"}],
            "visit": "1",
        }
    )
    assert kinds(going_on(beliefs)) == {"MealInProgress", "CookingInProgress", "MishapHappened"}


def test_how_many_can_be_limited():
    known = generator()
    known.knowledge.settings = Settings(situations=Situations(at_once=1))
    found = known.recognise(two_tables(USED, [dish("plate_3", True)], ["table_2"])).representation().going_on
    assert not found.besides and found.unexplained


def test_each_of_them_is_learned_from():
    known = generator()
    known.recognise(two_tables(BREAKFAST, [GLASS], ["table_1"]))
    known.learn()
    seen = {evidence.kind for evidence in known.knowledge.evidence if evidence.value is True}
    assert {"BreakfastInProgress", "MishapHappened"} <= seen


def test_what_ended_is_told_from_what_goes_on():
    known = generator()
    known.recognise(two_tables(BREAKFAST, [GLASS], ["table_1"], visit="1"))
    later = known.recognise(two_tables(BREAKFAST, [GLASS], [], visit="2")).representation().going_on
    changed = {found.frame: found.before for found in (later, *later.besides)}
    assert changed == {"BreakfastFinished": "BreakfastInProgress", "MishapHappened": None}


def test_what_is_wanted_can_come_from_any_of_them():
    """People are still eating, but something is broken, so putting things in order means sweeping."""
    beliefs = two_tables(BREAKFAST, [GLASS], ["table_1"])
    shown = generator().understand(InstructionInput("clean up"), beliefs).representation()
    assert shown.goals == ("SweptRoom",)
