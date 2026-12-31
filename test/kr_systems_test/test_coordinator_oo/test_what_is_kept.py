"""
What the five real systems and the coordinator keep of a step that is over, in CRAM's
apartment, and that it is used for the next one.

No model is asked, see ``test_with_the_kitchen.py``.
"""

import dataclasses
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kr_systems.coordinator_oo import By, Coordinator, Ended, Measured, Mistake

pytest.importorskip("coraplex")
pytest.importorskip("kr_systems.coordinator_sdt")
from kr_systems import coordinator_sdt  # noqa: E402
from kr_systems.coordinator_sdt import ShownVariable  # noqa: E402

RECORDED = Path(__file__).with_name("recorded")


@pytest.fixture(scope="module")
def kitchen():
    from . import small_scene

    return small_scene.make()


@pytest.fixture
def coordinator(kitchen, tmp_path):
    shutil.copytree(RECORDED, tmp_path, dirs_exist_ok=True)
    return Coordinator(
        experts=coordinator_sdt.all_five(kitchen.world, "kitchen", keep=tmp_path),
        memory=tmp_path / "coordinator.json",
    )


def putting_away(kitchen, coordinator, thing=None):
    thing = thing or kitchen.milk
    name = thing.root.name.name
    return coordinator_sdt.PuttingAway(
        coordinator=coordinator,
        context=kitchen.context,
        graspable=thing,
        arm=kitchen.arm,
        intention=f"Put the {name.replace('_', ' ')} away",
    )


def test_a_wrong_note_is_the_mistake_of_the_note_and_not_of_who_worked_with_it(
    kitchen, coordinator, monkeypatch
):
    felt = lambda *, step, source: [
        Measured(
            thing="milk",
            property_name="fill_level",
            value=0.2,
            how="when it began to run",
        )
    ]  # noqa: E731
    monkeypatch.setattr(coordinator.expert_named(name="flanagan"), "measured", felt)
    away = putting_away(kitchen, coordinator)
    assert (
        away.step.prepare() and away.reliable_number(property_name="fill_level") == 0.5
    )
    away.follower.ran = dict(away.numbers_decided) | {
        "goal_pose": away.step.decisions["goal_pose"].chosen.name
    }
    ending = away.finish(done=True)
    (wrong,) = [each for each in ending.was_wrong if "fill level" in each.what]
    assert wrong.origin == "a note about milk" and "properties" in wrong.passed_on_by
    assert ending.mistake is Mistake.A_FACT
    (check,) = coordinator.experience.checks
    assert (check.source, check.kind, check.agrees) == (
        "a note about a thing",
        "MilkCarton",
        False,
    )


def test_where_the_robot_put_something_says_nothing_about_what_is_usual(
    kitchen, coordinator, tmp_path
):
    frames, away = (
        coordinator.expert_named(name="frames"),
        putting_away(kitchen, coordinator),
    )
    name = next(
        frames.reader.name_of(each)
        for each in frames.reader.things()
        if each is kitchen.milk
    )
    kept = lambda: [
        each
        for each in json.loads((tmp_path / "frames.json").read_text())["evidence"]
        if each["individual"] == name and each["slot"] == "location"
    ]  # noqa: E731
    away.step.given.is_a_place = False  # as if something else was to be done with it
    for _ in range(3):  # they take in what they saw once they are asked the next time
        frames.answer(topic="what is usual", step=away.step)
    assert kept()  # somebody else has put it there
    coordinator._kept.note("own_doing", "milk", {"place": "the island"}, "the robot")
    frames.answer(topic="what is usual", step=away.step)
    assert not kept()


def test_where_something_stands_that_is_to_be_put_away_says_nothing_about_what_is_usual(
    kitchen, coordinator, tmp_path
):
    """
    Once two cartons that had stood on the island were enough for the frames to leave
    the second one out of the fridge.
    """
    frames, away = (
        coordinator.expert_named(name="frames"),
        putting_away(kitchen, coordinator),
    )
    for _ in range(3):
        frames.answer(topic="what is usual", step=away.step)
    assert not [
        each
        for each in json.loads((tmp_path / "frames.json").read_text())["evidence"]
        if each["slot"] == "location"
    ]


def test_the_frames_hold_what_came_out_against_the_frame_of_the_action(
    kitchen, coordinator
):
    away = putting_away(kitchen, coordinator)
    assert away.step.prepare()
    away.follower.ran = dict(away.numbers_decided) | {
        "goal_pose": away.step.decisions["goal_pose"].chosen.name
    }
    away.finish(done=True)  # the milk is still where it was, and nobody holds it
    (learned,) = [each.words for each in coordinator.lessons if each.system == "frames"]
    assert "the frame of Placing" in learned


def test_another_carton_needs_no_model(kitchen, coordinator):
    from ..scene import (
        BodySpecification,
        SeenProperties,
        SemanticAnnotationWithRootSpecification,
        T,
        Thing,
    )
    from semantic_digital_twin.semantic_annotations.semantic_annotations import (
        MilkCarton,
    )

    thing, world = Thing(MilkCarton, "oat_drink", 2.45, 2.4, 0.034, 0.19), kitchen.world
    root = BodySpecification.mesh(name=thing.name, filename=thing.mesh())
    SemanticAnnotationWithRootSpecification(
        name=thing.name, semantic_annotation_type=thing.kind, root_specification=root
    ).spawn(
        world=world,
        parent=None,
        parent_T_self=T.from_xyz_rpy(
            x=thing.x, y=thing.y, z=thing.top + thing.height / 2 + 0.001
        ),
    )
    body = world.get_body_by_name(name=thing.name)
    with world.modify_world():
        world.add_semantic_annotation(
            semantic_annotation=SeenProperties(root=body, fill_level=0.5)
        )
    annotation = next(
        each
        for each in world.semantic_annotations
        if type(each) is MilkCarton and each.root is body
    )
    away = putting_away(kitchen, coordinator, annotation)
    assert away.step.prepare(), [str(each) for each in away.step.decisions.values()]
    assert away.step.decisions["goal_pose"].chosen.name.startswith("Fridge")
    assert all(each.is_known for each in away.step.readings if each.said_by) and all(
        each.is_known
        for each in away.step.decisions.values()
        if each.settled_by is By.REASONING and each.number
    )


def scene(number, *relations):
    return SimpleNamespace(number=number, relations=relations)


@pytest.mark.parametrize(
    "told, is_kept", [(("Above",), False), (("Above", "Containment"), True)]
)
def test_a_scene_that_nobody_could_have_noticed_was_not_missed(
    coordinator, monkeypatch, told, is_kept
):
    """
    Where milk is cannot be seen in this simulation, so a scene in which only that is
    different can be there without anybody noticing.
    """
    images, remembered = coordinator.expert_named(name="image schemas"), []
    scenes = [scene(0), scene(1, "Above"), scene(2, "Above", "Containment")]
    run = dataclasses.make_dataclass("Run", ["seen", "missing", "source"])(
        [1, 2], [], ""
    )
    following = SimpleNamespace(
        event=SimpleNamespace(name="Pouring", scenes=scenes), glimpses=[1], unseen=[scenes[2]], summary=run, changes=[SimpleNamespace(schema=each, holds=True) for each in told]
    )  # fmt: skip
    monkeypatch.setattr(images.system, "remember", remembered.append)
    step = SimpleNamespace()
    images.followers[id(step)] = SimpleNamespace(following=following)
    learned = images.learn(
        step=step, ending=None, source=coordinator_sdt.simulation_without_forces()
    )
    assert bool(learned) is bool(remembered) is is_kept


def test_the_causes_keep_only_what_the_results_show(kitchen, coordinator, monkeypatch):
    causes, runs = coordinator.expert_named(name="causes"), []
    away = putting_away(kitchen, coordinator)
    assert away.step.prepare()
    monkeypatch.setattr(
        causes,
        "_model",
        lambda *, step: SimpleNamespace(runs=SimpleNamespace(add=runs.append)),
    )
    away.follower.ran = dict(away.numbers_decided) | {
        "goal_pose": away.step.decisions["goal_pose"].chosen.name
    }
    ending = away.finish(done=True)  # the milk is still where it was
    assert ending.ended is Ended.NOT_AS_WANTED
    stands = next(
        each.measure.what
        for each in away.step.expected
        if each.measure.what.relation == "stands on"
    )
    says = lambda is_so, value: ShownVariable(
        result=stands, is_so=is_so, variable="result", value=value
    )  # noqa: E731
    away.step.known_for["causes"] = (
        says(True, "stands"),
        says(False, "does not stand"),
    )
    runs.clear()
    causes.learn(step=away.step, ending=ending, source=away.source)
    assert [each.observed for each in runs] == [{"result": "does not stand"}]
    assert np.all([each.source == away.source.name for each in runs])
