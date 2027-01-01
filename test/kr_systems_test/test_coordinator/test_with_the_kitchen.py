"""
The part that knows the digital twin, Coraplex and the five real systems, in CRAM's
apartment.

It takes about a minute, and no model is asked: what Claude Haiku said to exactly these
questions is in the folder ``recorded``.  It is left out if CRAM is not there.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from kr_systems import NOT_KNOWN, Prepared
from krrood.entity_query_language.factories import entity, variable

from kr_systems.coordinator import By, Coordinator, Decision, Ended, Grade, Mistake, SettledBy

pytest.importorskip("coraplex")
pytest.importorskip("kr_systems.coordinator.cram")
from kr_systems.coordinator import cram  # noqa: E402
from kr_systems.coordinator.cram.action.one_action import AsDecided  # noqa: E402
from kr_systems.coordinator.cram.action.ways import Helpers, open_ways, transformations  # noqa: E402
from kr_systems.world.world_agent import DoorsOf, WorldAgent  # noqa: E402

RECORDED = Path(__file__).with_name("recorded")
REVISED_BY = "claude-opus-5-6"
"""
Who has revised the causes of placing and written down what the additions mean.
"""


@pytest.fixture(scope="module")
def kitchen():
    from . import small_scene

    return small_scene.make()


@pytest.fixture
def put_away(kitchen, tmp_path):
    def made(memory=RECORDED, **more):
        if memory is not None:
            shutil.copytree(memory, tmp_path, dirs_exist_ok=True)
        coordinator = Coordinator(
            experts=cram.all_five(kitchen.world, "kitchen", keep=tmp_path),
            memory=tmp_path / "coordinator.json",
        )
        return cram.PuttingAway(
            coordinator=coordinator,
            context=kitchen.context,
            graspable=kitchen.milk,
            arm=kitchen.arm,
            intention="Put the milk away",
            **more,
        )

    return made


def test_the_speeds_and_their_range_come_from_cram(kitchen):
    from coraplex.robot_plans.actions.core.pick_up import PickUpAction
    from coraplex.robot_plans.actions.core.placing import PlaceAction

    speeds = {
        each.name: each
        for each in cram.open_speeds(PlaceAction, kitchen.arm)
    }
    assert {
        "placing_cruise_linear_velocity",
        "max_release_opening_velocity",
    } <= speeds.keys()
    assert (
        speeds["placing_cruise_linear_velocity"].high,
        speeds["max_release_opening_velocity"].high,
    ) == (0.4, 0.5)
    assert (
        "final descent" in speeds["placing_cruise_linear_velocity"].words
        and "`" not in speeds["placing_cruise_linear_velocity"].words
    )
    assert cram.open_speeds(
        PickUpAction, kitchen.arm
    )  # another action, and nothing was written for it


def test_what_a_system_found_out_is_kept(put_away):
    """
    Once it forgot, and then the same question to the coordinator was another one in
    every run.
    """
    system = put_away().coordinator.expert_named(name="properties").system
    drawer = system.of("Drawer")
    assert drawer.hollow is True and "claude-haiku-5-5" in str(
        drawer.details("hollow")
    )


def test_the_options_are_what_the_world_has(put_away):
    away = put_away(None)
    facts = {fact.option: fact for fact in away.step.ground()}
    assert (
        facts["Fridge cabinet3"].needs == "open cabinet3_door_top_left"
        and not facts["Fridge cabinet3"].rules_out
    )
    assert facts["CounterTop island_countertop"].holds is True
    shut = [each for name, each in facts.items() if name.startswith("Drawer")]
    assert shut and all(
        each.grade is Grade.NOT_SEEN and each.holds is NOT_KNOWN for each in shut
    )
    assert "ShelfLayer fridge_shelf" not in facts  # it is part of the fridge


def test_the_same_place_has_the_same_door_in_whatever_order_they_come(
    put_away, monkeypatch
):
    places = put_away(None).places
    cabinet = next(each for each in places.options() if each.name == "Cabinet cabinet1")
    first = [str(each) for each in cabinet.look()]
    doors = DoorsOf.__call__
    monkeypatch.setattr(DoorsOf, "__call__", lambda self: doors(self)[::-1])
    places.world = WorldAgent(world=places.world.world, seed=places.world.seed)
    places.world.prepare()
    assert (
        "cabinet1_door" in first[0] and [str(each) for each in cabinet.look()] == first
    )


def test_each_system_says_what_it_says_itself(put_away):
    away = put_away(None)
    said = {
        expert.name: [
            each
            for topic in expert.topics
            for each in expert.answer(topic=topic.name, step=away.step)
        ]
        for expert in away.coordinator.experts
    }
    assert [(each.option, each.rank) for each in said["frames"]][:2] == [
        ("Fridge cabinet3", 0),
        ("CounterTop countertop", 1),
    ]
    assert (
        any("spill" in each.words for each in said["properties"])
        and len(said["flanagan"]) == 3
        and said["image schemas"]
        and said["causes"]
    )
    assert all(
        each.said_by == "claude-sonnet-5-6"
        for name in ("flanagan", "image schemas")
        for each in said[name]
    )
    assert {each.said_by for each in said["causes"]} == {REVISED_BY}


def test_the_milk_goes_into_the_fridge_and_slowly(put_away):
    away = put_away()
    with away.coordinator.asking(Prepared(answers={})) as asked:
        assert away.step.prepare()
    assert (
        not asked.calls and not away.coordinator.lent
    )  # neither the coordinator nor a system had to ask anybody
    goal, speed = (
        away.step.decisions["goal_pose"],
        away.step.decisions["placing_cruise_linear_velocity"],
    )
    assert (
        (goal.value, goal.settled_by) == ("Fridge cabinet3", By.EXPERT)
        and speed.settled_by is By.REASONING
        and speed.number < 0.4
    )
    assert away.places.door_to_open().root.name.name == "cabinet3_door_top_left"
    decision = variable(Decision, away.coordinator.decisions)
    assert (
        goal
        in entity(decision).where(SettledBy(decision=decision) == "the expert").tolist()
    )


def test_without_a_model_the_robot_does_not_begin(put_away):
    assert not put_away(None).step.prepare()


def test_the_next_place_comes_once_all_of_an_option_have_failed(put_away):
    away = put_away()
    away.step.prepare()
    given = iter(away.places)
    first = next(
        given
    )  # nothing in the fridge can be reached as long as its doors are shut, so it is the next best at once
    assert away.places.take(pose=first).name.startswith("CounterTop")
    assert away.step.decisions[
        "goal_pose"
    ].earlier.value == "Fridge cabinet3" and away.places.skipped[
        "Fridge cabinet3"
    ].endswith("is shut")
    names = {
        away.places.take(pose=each).name
        for each, _ in zip(given, range(4), strict=False)
    }
    assert len(names) >= 1 and all(each.startswith("CounterTop") for each in names)


def test_what_is_measured_afterwards(put_away):
    away = put_away()
    away.step.prepare()
    away.follower.ran = {
        name: number for name, number in away.numbers_decided.items()
    } | {"goal_pose": "Fridge cabinet3"}
    ending = away.finish(
        done=True
    )  # it says that it is done, and the milk is still where it was
    assert (
        ending.ended is Ended.NOT_AS_WANTED
        and "milk does not stand on Fridge cabinet3" in ending.because
        and ending.mistake is Mistake.OPEN
    )
    assert any("pressed" in str(each) for each in ending.not_shown)


def test_an_action_that_never_ran_is_not_done(put_away):
    away = put_away()
    away.step.prepare()
    assert away.finish(done=True).ended is Ended.NOT_DONE


def test_a_number_that_the_plan_gives_is_left_alone(put_away, kitchen):
    from types import SimpleNamespace

    away = put_away()
    away.step.prepare()
    action = SimpleNamespace(
        **dict.fromkeys(
            each.name for each in away.step.fields if each.name != "goal_pose"
        ),
        graspable=kitchen.milk,
    )
    action.placing_cruise_linear_velocity = 0.02
    AsDecided(one=away).apply(plan_node=action)
    assert (
        action.placing_cruise_linear_velocity == 0.02
        and action.transport_cruise_linear_velocity
        == away.numbers_decided["transport_cruise_linear_velocity"]
    )


def test_where_nothing_is_to_be_minded_the_plan_keeps_its_own_number(put_away):
    away = put_away()
    away.step.prepare()
    away.step.decisions["max_release_opening_velocity"].settled_by = By.USUAL
    assert (
        "max_release_opening_velocity" not in away.numbers_decided
        and "placing_cruise_linear_velocity" in away.numbers_decided
    )


def test_what_was_recorded_is_what_haiku_said():
    """
    Only what the revised causes say besides was read by whoever has revised them.
    """
    known = json.loads((RECORDED / "coordinator experience.json").read_text())
    entries = [
        entry
        for sort in ("plans", "meanings", "numbers")
        for entry in known[sort].values()
    ]
    assert entries and all(
        each["model"] == each["answer"]["said_by"] for each in entries
    )
    others = [each for each in entries if each["model"] != "claude-haiku-5-5"]
    assert {each["model"] for each in others} == {REVISED_BY}
    assert {each["answer"]["system"] for each in others} == {"causes"}
    revised = {each["answer"]["what"]["link"] for each in others}
    effects = {known["objects"][each]["answer"]["effect"] for each in revised}
    assert effects == {"object arrives", "object stands", "ground", "neighbours"}


def test_nothing_in_the_coordinator_names_a_thing_or_a_place():
    source = " ".join(
        each.read_text().lower()
        for each in Path(cram.__file__)
        .parents[1]
        .glob("*.py")
    )
    words = np.array(
        [
            "milk",
            "fridge",
            "carton",
            "countertop",
            "spill",
            "fragile",
            "frames'",
            "flanagan",
        ]
    )
    assert not [each for each in words if each in source.replace("minsky_frames", "")]


def test_what_the_systems_warn_of_is_added_to_the_plan(put_away):
    away = put_away()
    away.step.prepare()
    added = {each.name: away.step.decisions[each.name] for each in away.step.ways}
    assert [*added] == [
        "let_go_only_on_contact",
        "keep_upright",
        "keep_away_from_others",
    ] and all(each.value is True and each.rests_on for each in added.values())
    kinds = [
        type(each).__name__
        for each in transformations(
            away, Helpers.from_coordinator(coordinator=away.coordinator)
        )
    ]
    assert kinds == [
        "LetGoOnContact",
        "UprightInBetween",
        "UprightWhileTurning",
        "Upright",
        "Away",
        "OthersUpright",
        "LettingDown",
    ]
    decision = variable(Decision, away.coordinator.decisions)
    assert (
        added["keep_upright"]
        in entity(decision)
        .where(decision.is_added == True, decision.settled_by != By.NOBODY)
        .tolist()
    )  # noqa: E712


def test_a_number_that_the_plan_gives_itself_is_not_open(put_away):
    away = put_away(None)
    assert "distance_to_keep" in [each.name for each in away.step.numbers]
    away.by_the_plan = {"distance_to_keep": 0.02}
    assert "distance_to_keep" not in [
        number.name for way in open_ways(away) for number in way.numbers
    ]


def test_what_was_not_added_is_not_done(put_away):
    away = put_away()
    away.step.prepare()
    away.step.decisions["keep_upright"].is_added = False
    helper = next(
        each
        for each in transformations(
            away, Helpers.from_coordinator(coordinator=away.coordinator)
        )
        if type(each).__name__ == "Upright"
    )
    assert (
        not away.adds(way="keep_upright")
        and away.adds(way="let_go_only_on_contact")
        and not helper.is_applicable(plan_node=None)
    )


def test_what_stands_around_is_heard_of_too(kitchen, put_away):
    alone, among_others = put_away(None), put_away(None, around=[kitchen.milk])
    properties = alone.coordinator.expert_named(name="properties")
    found = properties.answer(topic="what stands around", step=among_others.step)
    assert found and all(
        each.original is not None
        and each.words.startswith("Beside it stand things that are")
        for each in found
    )
    assert not properties.answer(topic="what stands around", step=alone.step)


def test_what_is_decided_is_there_when_a_movement_is_tried_out_too(kitchen, put_away):
    """
    Coraplex first tries each movement in a copy of the world.

    Once that was without what was decided, and then the real one failed although the
    trial had worked.
    """
    from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
    from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
    from coraplex.plans.plan_transformation import PlanRewriting
    from cramph.context import StatechartContext

    away = put_away()
    away.step.prepare()
    for own in [], [PlanRewriting(transformations=[])]:
        extensions = [
            RobotAccess(robot=kitchen.robot),
            StatementGrounding(sampling_seed=0),
            *own,
        ]
        executor = KinematicallySimulatedPlanExecutor(
            context=StatechartContext.with_extensions(
                world=kitchen.world, extensions=extensions
            ),
            collision_avoidance=True,
        )
        away.join(executor=executor)
        (supplied,) = [
            each
            for each in executor.supplied_context_extensions
            if isinstance(each, PlanRewriting)
        ]
        for rewriting in (
            supplied,
            executor.context.require_extension(extension_type=PlanRewriting),
        ):
            assert [type(each).__name__ for each in rewriting.transformations][:6] == [
                "AsDecided",
                "LetGoOnContact",
                "UprightInBetween",
                "UprightWhileTurning",
                "Upright",
                "Away",
            ]
