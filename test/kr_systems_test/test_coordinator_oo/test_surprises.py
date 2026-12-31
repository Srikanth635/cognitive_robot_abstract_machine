"""
What a step that went wrong says of what it rested on, and what is asked because of it.
"""

import pytest
from kr_systems.knowledge_core import BasicFact, Claim, Extent, Rank, Standing, Usage
from krrood.entity_query_language.factories import entity, variable

from kr_systems.coordinator_oo import KnownEnding, KnownGap, Mistake, Named, Says, Situation, Tracing
from kr_systems.coordinator_oo.structure import ReliedOn
from kr_systems.coordinator_oo.words import Ended, Requirement

from .conftest import KINEMATIC, SPEED, Kitchen

RESULT, OTHER = Named(name="it stands"), Named(name="it is shut")


def relied(*names):
    return tuple(ReliedOn(system="somebody", what=Named(name=each)) for each in names)


def ending(number, *, well=False, rested_on=(), missed=(RESULT,), came_out=(), **more):
    return KnownEnding(**{
        "number": number,
        "situation": Situation(action="PutAction", parts_in_it=()),
        "ended": Ended.AS_WANTED if well else Ended.NOT_AS_WANTED,
        "mistake": None if well else Mistake.OPEN,
        "source": "a run",
        "decided": (),
        "missed": () if well else missed,
        "came_out": (RESULT,) if well else came_out,
        "rested_on": relied(*rested_on),
    } | more)  # fmt: skip


def trace(now, *earlier):
    return Tracing(now=now, earlier=earlier).trace()


def test_one_failure_doubts_nothing():
    found = trace(ending(1, rested_on="ab"))
    assert found.suspected == relied("a", "b") and found.doubted is None
    assert found.missing == found.never_came_out == ()


def test_what_failures_share_and_no_success_rested_on_is_doubted():
    well, before = ending(1, well=True, rested_on="ab"), ending(2, rested_on="bcd")
    found = trace(ending(3, rested_on="ac"), well, before)
    assert (found.doubted,) == found.suspected == relied("c")


def test_several_that_cannot_be_told_apart_stay_suspected():
    well = ending(1, well=True)
    found = trace(ending(3, rested_on="cd"), well, ending(2, rested_on="cd"))
    assert found.suspected == relied("c", "d") and found.doubted is None


def test_if_everything_held_something_is_missing():
    found = trace(ending(2, rested_on="ab"), ending(1, well=True, rested_on="abc"))
    assert found.missing == (RESULT,) and not found.suspected


def test_what_never_came_out_is_no_reason_to_doubt_what_was_said():
    found = trace(ending(2, rested_on="a"), ending(1, rested_on="ab"))
    assert found.never_came_out == (RESULT,) and found.doubted is None


def test_a_motion_that_failed_shows_nothing_of_what_it_rested_on():
    failed = {"ended": Ended.NOT_DONE, "mistake": Mistake.THE_MOTION}
    assert trace(ending(1, rested_on="a", **failed)) is None
    assert trace(ending(2), ending(1, **failed)).never_came_out == ()


def finish(kitchen, *, stands):
    kitchen.stands = stands
    step = kitchen.step()
    with kitchen.coordinator.asking(kitchen.model):
        step.prepare()
    step.finish(done=True, source=KINEMATIC)
    return step


@pytest.fixture
def kitchen(tmp_path):
    return Kitchen(memory=tmp_path / "memory.json")


def answers(kitchen, *, has_to_be, questions=()):
    """
    Has the model answer what is missing, and everything else as before.
    """
    before = kitchen.model.answer

    def answer(question):
        if not question.subject.startswith("what is missing"):
            return before(question)
        kitchen.model.asked.append(question)
        return {
            "results": [{"what": "it stands on the goal", "because": "?", "has_to_be": has_to_be}],
            "questions": [{"field": SPEED, "ask": each, "question": "?"} for each in questions],
        }, Usage()  # fmt: skip

    kitchen.model.answer = answer


def times_asked(kitchen):
    return kitchen.model.subjects().count("what is missing")


def test_the_step_keeps_what_it_rested_on_and_what_came_out(kitchen):
    finish(kitchen, stands=True)
    (known,) = kitchen.coordinator.experience.endings
    assert [each.system for each in known.rested_on] == ["places"] and known.came_out
    again = Kitchen(memory=kitchen.memory).coordinator.experience.endings
    assert again[0].rested_on == known.rested_on


def test_a_gap_is_asked_about_once_and_what_was_forgotten_from_then_on(kitchen):
    answers(kitchen, has_to_be="so", questions=["causes / risks"])
    for _ in range(4):
        step = finish(kitchen, stands=False)
    gap = variable(KnownGap, kitchen.coordinator.experience.gaps)
    (found,) = entity(gap).where(gap.is_open == False).tolist()  # noqa: E712
    assert times_asked(kitchen) == 1 and found.times > 1
    assert found.has_to_be is Requirement.SO
    asked = [each for each in step.questions if each.topic == "risks"]
    assert any(not each.is_added for each in asked)


def test_what_was_never_needed_is_not_expected_any_more(kitchen):
    answers(kitchen, has_to_be="either way")
    for _ in range(4):
        step = finish(kitchen, stands=False)
    assert step.expected == [] and step.ending.mistake is None


def test_what_comes_out_after_all_is_no_question(kitchen):
    finish(kitchen, stands=True)
    finish(kitchen, stands=False)
    assert [each.is_open for each in kitchen.coordinator.experience.gaps] == [True]
    with kitchen.coordinator.moving():  # so nobody is asked
        finish(kitchen, stands=True)
    assert [each.is_open for each in kitchen.coordinator.experience.gaps] == [False]


def size(thing, height):
    return Claim(kind="Jar", thing=thing, fact=BasicFact.HEIGHT, value=Extent(low=height, high=height), rank=Rank.MEASURED, told_by="the twin")  # fmt: skip


def notice(kitchen, *claims):
    return kitchen.coordinator._notice(measured=claims)


def known(kitchen):
    return kitchen.coordinator.basic_facts.of("Jar", BasicFact.HEIGHT)


def test_what_was_measured_is_known_of_the_next_thing_also_in_another_run(kitchen):
    assert notice(kitchen, size("one", 0.2)) == []
    again = Kitchen(memory=kitchen.memory)
    (surprise,) = notice(again, size("two", 0.9))
    assert surprise.thing == "two"
    assert known(again).value.high == 0.2, "one that is far off changes nothing yet"
    notice(again, size("three", 0.9), size("four", 0.95))
    assert known(again).value.high == 0.95, "three of them do"


def test_the_same_thing_measured_again_is_still_one(kitchen):
    for _ in range(3):
        notice(kitchen, size("one", 0.2))
    assert len(kitchen.coordinator.experience.sizes) == 1


def test_a_doubted_statement_counts_as_wrong_for_its_reading(kitchen):
    kitchen.model.means = [("fragile", SPEED, Says.AGAINST, False, "")]
    finish(kitchen, stands=True)
    kitchen.places.says["usual"] = [
        {"words": "the jar belongs on the ledge", "option": "ledge", "says": Says.FOR}
    ]
    steps = [finish(kitchen, stands=False) for _ in range(2)]
    assert steps[-1].ending.trace.doubted.what == Named(name="the jar belongs on the ledge")
    (reading,) = [each for each in steps[-1].readings if "belongs" in each.said.words]
    assert reading.standing is Standing.DISAGREED


def test_the_digital_twin_says_how_large_things_are_from_outside():
    from kr_systems.coordinator_sdt.sizes import sizes_of

    from . import small_scene

    found = {each.fact: each for each in sizes_of(thing=small_scene.make().milk)}
    assert round(found[BasicFact.HEIGHT].value.low, 2) == 0.19
    assert found[BasicFact.WIDTH].value.low <= found[BasicFact.LENGTH].value.low
    assert BasicFact.MASS not in found, "the twin gives a mass to whatever has none"
