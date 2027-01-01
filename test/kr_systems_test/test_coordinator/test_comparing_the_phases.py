"""
The coordinator hears from the Flanagan system how a movement went, compared with what
was predicted of it.
"""

from types import SimpleNamespace as Some

import pytest

pytest.importorskip("segmind")
pytest.importorskip("kr_systems.coordinator.cram")
from coraplex.robot_plans.actions.composite.transporting import (  # noqa: E402
    MoveAndPlaceAction,
    TransportAction,
)
from krrood.entity_query_language.factories import entity, variable  # noqa: E402
from semantic_digital_twin.semantic_annotations.semantic_annotations import (  # noqa: E402
    Mug,
)
from semantic_digital_twin.world_description.inertial_properties import (  # noqa: E402
    Inertial,
)

from kr_systems.coordinator.cram import FlanaganExpert  # noqa: E402
from kr_systems.coordinator.cram.systems.given import GivenWithStep  # noqa: E402
from kr_systems.knowledge_systems.sensorimotor import (  # noqa: E402
    GraspContact,
    HappenedAsPredicted,
    LiftOff,
    Observation,
    Outcome,
    SensorimotorEvent,
    SensorimotorSystem,
    SurfaceContact,
    compare,
)

from .test_holding import HANDLE, carried_out, on_a_floor, room, taking, vessel

# %% a robot that takes a mug


def test_the_movement_of_a_plan_is_compared_and_learned_from():
    scene, flanagan = (
        on_a_floor(room(Mug, vessel(), with_handle=True)),
        FlanaganExpert(),
    )
    one = taking(scene, HANDLE, experts=[flanagan])
    carried_out(scene, one)
    (picking_up,) = flanagan.followers[id(one.step)].compared
    event = variable(SensorimotorEvent, picking_up.events)
    came = entity(event).where(HappenedAsPredicted(event=event)).tolist()
    assert came == picking_up.events
    lifted = picking_up.event_of(LiftOff)
    assert lifted.observed.with_object.name.name == "table"
    one.finish(done=True)
    lessons = [
        each.words
        for each in one.coordinator.lessons
        if each.system == flanagan.name and each.is_learned
    ]
    remembered = [f"the {each}" for each in flanagan.system.memory.entries]
    assert lessons == remembered and remembered
    assert not flanagan.followers, "the step is over"


# %% what the coordinator makes of it


@pytest.fixture
def went(request):
    """
    A step in which a mug left the table, and was as heavy as the test says.
    """
    scene, flanagan = room(Mug, vessel()), FlanaganExpert()
    scene.thing.root.inertial = Inertial(mass=0.2)
    mug, hand = scene.thing.root, scene.robot.left_arm
    picking_up = flanagan.system.expect("PickingUp", object=mug, hand=hand)
    seen = [
        Observation(
            makes_contact=each is GraspContact,
            tracked_object=mug,
            with_object=hand.end_effector.tool_frame if each is GraspContact else "table",
            at=at,
            measured=None if each is GraspContact else {"weight": request.param},
        )
        for at, each in enumerate((GraspContact, LiftOff))
    ]
    compare(picking_up, seen, is_over=True)
    step = Some(given=Some(thing_name="thing", kind_of_thing="Mug"), values=[])
    flanagan.followers[id(step)] = Some(compared=[picking_up])
    return flanagan, step, picking_up


@pytest.mark.parametrize("went", [0.5], indirect=True)
def test_what_was_felt_is_passed_on(went):
    flanagan, step, _ = went
    (measured,) = flanagan.measured(step=step, source=None)
    assert (measured.property_name, measured.value) == ("weight", 0.5)


def test_nothing_is_said_of_a_step_that_nobody_followed():
    flanagan, step = FlanaganExpert(), Some()
    assert flanagan.measured(step=step, source=None) == []
    assert flanagan.look_back(step=step, source=None) == []
    assert flanagan.learn(step=step, ending=None, source=None) == []


@pytest.mark.parametrize("went", [0.2], indirect=True)
def test_a_contact_that_never_came_is_said_to_be_wrong(went):
    flanagan, step, picking_up = went
    compare(picking_up, [], is_over=True)
    wrong = {each.original for each in flanagan.look_back(step=step, source=None)}
    assert wrong == {*picking_up.problems}
    assert picking_up.event_of(LiftOff).outcome is Outcome.MISSING


@pytest.mark.parametrize(
    "action, taken_from", [(TransportAction, True), (MoveAndPlaceAction, False)]
)
def test_where_a_thing_is_taken_from_is_not_where_it_is_put(action, taken_from):
    given = GivenWithStep(
        designator=None,
        action=action,
        things={"graspable": Some(root=Some(name=Some(name="mug")))},
        open_field="goal_pose",
        is_a_place=True,
        told={},
        around=(),
        arm=None,
        source=None,
    )
    predicted = SensorimotorSystem().expect(action, **given.roles())
    (put_on,) = [
        each.with_object for each in predicted.events if isinstance(each, SurfaceContact)
    ]
    assert put_on == "what it is put on"
    lifted = predicted.event_of(LiftOff)
    assert (lifted is not None) is taken_from
    assert lifted is None or lifted.with_object == "what it stands on"
