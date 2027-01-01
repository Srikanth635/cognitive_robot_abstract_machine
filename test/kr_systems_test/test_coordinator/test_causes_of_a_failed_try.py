"""
After a try has failed, the causes say which of the decided numbers to change, and keep
the try with what was decided and what the digital twin has measured.
"""

import shutil
from types import SimpleNamespace

import pytest

from kr_systems.coordinator import By, Cause, Coordinator, Decision, Rather, Trouble, WentWrong

pytest.importorskip("coraplex")
pytest.importorskip("kr_systems.coordinator.cram")
from kr_systems.coordinator import cram  # noqa: E402
from kr_systems.coordinator.cram import ShownVariable  # noqa: E402
from kr_systems.coordinator.cram.action.why_it_failed import simulation_with_forces  # noqa: E402
from kr_systems.coordinator.cram.systems.physics import SpeedField  # noqa: E402

from .test_what_is_kept import RECORDED, putting_away  # noqa: E402

FAST = 0.4


@pytest.fixture(scope="module")
def kitchen():
    from . import small_scene

    return small_scene.make()


@pytest.fixture(scope="module")
def coordinator(kitchen, tmp_path_factory):
    folder = tmp_path_factory.mktemp("kept")
    shutil.copytree(RECORDED, folder, dirs_exist_ok=True)
    return Coordinator(
        experts=cram.all_five(kitchen.world, "kitchen", keep=folder),
        memory=folder / "coordinator.json",
    )


@pytest.fixture
def away(kitchen, coordinator, monkeypatch):
    """
    :return: Putting the milk away, which was lowered fast, and then lies on its side.
    """
    away = putting_away(kitchen, coordinator)
    step = away.step
    assert step.prepare()
    step.decisions[SpeedField.LOWER] = Decision(
        step=step, field=SpeedField.LOWER, number=FAST, settled_by=By.USUAL, because=""
    )
    (upright,) = [each for each in step.measures if each.kind == "posture"]
    monkeypatch.setattr(upright, "look", lambda step: SimpleNamespace(holds=False))
    step.known_for["causes"] = (
        ShownVariable(
            result=upright.what,
            is_so=False,
            variable="object ends up",
            value="tipped over",
        ),
    )
    return away


def test_the_number_behind_the_failure_is_blamed_with_the_way_to_go(away, coordinator):
    causes = coordinator.expert_named(name="causes")
    (cause,) = causes.explain_failure(
        step=away.step, source=simulation_with_forces(), causes=[]
    )
    assert cause.decision is away.step.decisions[SpeedField.LOWER]
    assert cause.rather is Rather.LOWER and "lowering speed is fast" in cause.because
    *_, run = causes._model(step=away.step).runs
    assert run.observed["lowering speed"] == "fast"
    assert run.observed["object ends up"] == "tipped over"
    assert run.observed["object shape"] == "narrow base", "measured by the twin"


def test_a_failed_try_has_the_number_decided_anew(away):
    step = away.step
    kept = step.learn_from_try(worked=False, source=simulation_with_forces())
    assert [each.number for each in kept] == [FAST]
    assert step.decisions[SpeedField.LOWER].number < FAST


def test_what_an_onlooker_has_found_about_a_number_counts_more(away):
    step = away.step
    seen = Cause(
        decision=step.decisions[SpeedField.LOWER],
        went_wrong=WentWrong(trouble=Trouble.NOT_CARRIED_OUT),
        rather=Rather.HIGHER,
        because="it did not move",
    )
    (kept,) = step.learn_from_try(
        worked=False, source=simulation_with_forces(), causes=[seen]
    )
    assert kept.rather is Rather.HIGHER
