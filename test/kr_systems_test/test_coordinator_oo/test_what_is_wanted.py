"""
How everything has to be afterwards follows from what happens to the thing, so that a
drawer that was opened well is not taken for a failure since its handle is not held.
"""

import pytest

pytest.importorskip("coraplex")
pytest.importorskip("kr_systems.coordinator_sdt")
from coraplex.robot_plans.actions.core.container import (  # noqa: E402
    CloseAction,
    OpenAction,
)
from coraplex.robot_plans.actions.core.pick_up import PickUpAction  # noqa: E402
from semantic_digital_twin.semantic_annotations.semantic_annotations import (  # noqa: E402
    Fridge,
)

from kr_systems.coordinator_oo import Coordinator, Measure  # noqa: E402
from kr_systems.coordinator_sdt import OneAction  # noqa: E402


@pytest.fixture(scope="module")
def kitchen():
    from . import small_scene

    return small_scene.make()


@pytest.fixture(scope="module")
def door(kitchen):
    (fridge,) = kitchen.world.get_semantic_annotations_by_type(
        semantic_annotation_type=Fridge
    )
    return fridge.doors[0]


def measures(*, kitchen, action, thing) -> dict[str, Measure]:
    """
    :return: What can be looked up after an action, by its name.
    """
    one = OneAction(
        action=action,
        things={"grasp_candidate": thing},
        coordinator=Coordinator(experts=[]),
        context=kitchen.context,
        arm=kitchen.arm,
        intention="Do it",
    )
    return {each.name: each for each in one.step.measures}


def named(found, words) -> Measure:
    (measure,) = (each for name, each in found.items() if words in name)
    return measure


@pytest.mark.parametrize("action", [OpenAction, CloseAction])
def test_a_handle_is_let_go_and_nobody_asks_for_its_height(kitchen, door, action):
    found = measures(kitchen=kitchen, action=action, thing=door.handle)
    assert named(found, "is held by the robot").wanted is False
    assert not [name for name in found if "higher than before" in name]


def test_whether_the_door_was_opened_is_looked_up(kitchen, door):
    joint = door.movable_joint
    before = joint.position
    found = measures(kitchen=kitchen, action=OpenAction, thing=door.handle)
    is_open = named(found, "further open")
    is_shut = named(found, "further shut")
    try:
        assert not is_open.look(None).holds and not is_shut.look(None).holds
        limits = joint.dof.limits
        far = max(
            (limits.lower.position, limits.upper.position),
            key=lambda each: abs(each - before),
        )
        joint.position = before + 0.6 * (far - before)
        seen = is_open.look(None)
        assert seen.holds and not is_shut.look(None).holds, seen.words
    finally:
        joint.position = before


def test_what_is_picked_up_is_held_and_higher(kitchen):
    found = measures(kitchen=kitchen, action=PickUpAction, thing=kitchen.milk)
    assert named(found, "is held by the robot").wanted is True
    assert named(found, "higher than before").wanted is True
    assert not [name for name in found if "further open" in name]
