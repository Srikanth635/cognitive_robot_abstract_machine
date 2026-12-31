"""
What made a try fail is found by what touched what, and by the numbers that stand in the
movement that did not get on.
"""

import dataclasses
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

pytest.importorskip("coraplex")
pytest.importorskip("kr_systems.coordinator.cram")
mujoco = pytest.importorskip("mujoco")
from coraplex.plans.failures import MotionMadeNoProgress  # noqa: E402

from kr_systems.coordinator import By, Decision, OpenNumber, Rather, Trouble  # noqa: E402
from kr_systems.coordinator.cram.action import why_it_failed as module  # noqa: E402
from kr_systems.coordinator.cram.action.why_it_failed import SeenTouch, WatchedTry  # noqa: E402

RELEASE, PLACING = "max_release_opening_velocity", "placing_cruise_linear_velocity"
CLEARANCE = "obstacle_clearance"

SCENE = """
<mujoco><worldbody>
  <geom name="ground" type="plane" size="3 3 0.1"/>
  <body name="shelf" pos="0 0 0.5"><geom type="box" size="0.3 0.3 0.02"/></body>
  <body name="side" pos="0.2 0 0.7"><geom type="box" size="0.02 0.3 0.2"/></body>
  <body name="milk" pos="0 0 0.63"><freejoint/>
    <geom type="box" size="0.03 0.03 0.1" mass="0.5"/></body>
  <body name="finger" pos="-0.5 0 0.62"><joint type="slide" axis="1 0 0" damping="5"/>
    <geom type="box" size="0.03 0.03 0.03" mass="0.5"/></body>
</worldbody></mujoco>
"""


@dataclass(eq=False)
class Node:
    """
    A node of a plan with a number in it.
    """

    parent_node: object = None
    max_joint_velocity: float | None = None
    cruise_linear_velocity: float | None = None


def named(name):
    """
    :return: Something with such a name.
    """
    return SimpleNamespace(name=SimpleNamespace(name=name))


@pytest.fixture
def one():
    """
    :return: Putting the milk down, with three numbers and a place decided.
    """
    numbers = {RELEASE: ("m/s", 0.1), PLACING: ("m/s", 0.1), CLEARANCE: ("m", 0.0)}
    fields = {
        name: OpenNumber(
            name=name, words="", low=0, high=1, usual=1, unit=unit, shown_by="force"
        )
        for name, (unit, _) in numbers.items()
    }
    decisions = {
        name: Decision(
            step=None, field=name, number=number, settled_by=By.REASONING, because=""
        )
        for name, (_, number) in numbers.items()
    }
    decisions["goal_pose"] = Decision(
        step=None,
        field="goal_pose",
        chosen=SimpleNamespace(name="shelf"),
        settled_by=By.EXPERT,
        because="",
    )
    robot = SimpleNamespace(bodies=[named("finger")])
    world = SimpleNamespace(
        semantic_annotations=[],
        get_semantic_annotations_by_type=lambda *, semantic_annotation_type: [],
    )
    milk = SimpleNamespace(root=named("milk"))
    return SimpleNamespace(
        thing=milk,
        things={"graspable": milk},
        arm=SimpleNamespace(_robot=robot),
        context=SimpleNamespace(world=world),
        open="goal_pose",
        follower=SimpleNamespace(node=Node()),
        numbers_decided={name: number for name, (_, number) in numbers.items()},
        step=SimpleNamespace(
            decisions=decisions,
            settings={},
            open_field=lambda *, name: fields[name],
        ),
    )


@pytest.fixture
def watch(one):
    """
    :return: Somebody who looks on in a small simulation, in which the finger can push
        the milk against the side.
    """
    model = mujoco.MjModel.from_xml_string(SCENE)
    data = mujoco.MjData(model)
    simulator = SimpleNamespace(_mj_model=model, _mj_data=data)
    return WatchedTry(one=one, simulation=SimpleNamespace(simulator=simulator))


def looks_on(watch, *, steps=1000, push=0.0):
    """
    Lets the simulation go on.
    """
    model, data = watch._model, watch._data
    for _ in range(steps):
        data.qfrc_applied[-1] = push
        mujoco.mj_step(model, data)
        watch.after_tick(executor=SimpleNamespace(statechart=SimpleNamespace(nodes=[])))


def stalled(*tasks):
    """
    :return: That a movement did not get on.
    """
    no_progress = SimpleNamespace(
        stalled_tasks=[*tasks],
        error_message=lambda: "it stopped",
        suggest_correction=lambda: "",
    )
    return MotionMadeNoProgress(no_progress=no_progress)


def touch(**more):
    """
    :return: That the milk touched the fridge.
    """
    about = {
        "moving": "milk",
        "other": "cabinet",
        "is_resting": False,
        "movement": "PathPlanningNavigateAction",
        "is_driving": True,
        "second": 2.0,
    }
    return SeenTouch(**about | more)


def test_landing_is_seen_as_resting_and_the_side_is_not(watch):
    looks_on(watch, steps=1)
    looks_on(watch, steps=500)
    (landed,) = watch.touches
    assert (landed.moving, landed.other, landed.is_resting) == ("milk", "shelf", True)
    looks_on(watch, steps=2000, push=6.0)
    pushed = [each for each in watch.touches if not each.is_resting]
    assert {(each.moving, each.other) for each in pushed} == {("milk", "side")}


def test_what_touched_before_counts_for_nothing(watch):
    model, data = watch._model, watch._data
    for _ in range(500):
        mujoco.mj_step(model, data)
    looks_on(watch, steps=200)
    assert watch.touches == []


def test_what_the_robot_still_leans_against_at_the_end_is_told(watch):
    model, data = watch._model, watch._data
    looks_on(watch, steps=1)
    looks_on(watch, steps=3000, push=30.0)
    assert not watch.leaning_at_the_end, "the finger only pushes the milk"
    side = model.body("side").id
    model.body_pos[side][0] = -0.35
    data.qpos[-1] = 0.0
    looks_on(watch, steps=800, push=30.0)
    (leaning,) = watch.leaning_at_the_end
    assert (leaning.moving, leaning.other) == ("finger", "side")
    looks_on(watch, steps=800, push=-30.0)
    assert watch.leaning_at_the_end == []


def test_a_hit_on_the_drive_asks_for_more_room(watch):
    watch.touches = [touch()]
    (cause,) = watch.causes(failure=stalled(Node()))
    assert cause.decision.field == CLEARANCE and cause.rather is Rather.HIGHER
    assert cause.went_wrong.trouble == Trouble.TOUCHED
    assert cause.went_wrong.moving == "graspable"
    assert cause.went_wrong.other == "something around"


def test_another_hit_speaks_against_the_place(watch):
    watch.touches = [touch(is_driving=False, movement="PlaceAction")]
    (cause,) = watch.causes()
    assert cause.decision.field == "goal_pose" and "milk touched" in cause.because


def test_fingers_that_do_not_begin_were_told_too_low_a_speed(watch, one):
    opening = Node(parent_node=one.follower.node, max_joint_velocity=0.1)
    task = Node(parent_node=opening)
    (cause,) = watch.causes(failure=stalled(task))
    assert cause.decision.field == RELEASE and cause.rather is Rather.HIGHER
    assert cause.went_wrong.trouble == Trouble.NOT_CARRIED_OUT
    lowering = Node(parent_node=one.follower.node, cruise_linear_velocity=0.1)
    (cause,) = watch.causes(failure=stalled(lowering))
    assert cause.decision.field == PLACING


def test_a_drive_that_was_over_is_not_blamed_for_the_fingers(watch, one):
    opening = Node(parent_node=one.follower.node, max_joint_velocity=0.1)
    watch.touches = [touch()]
    (cause,) = watch.causes(failure=stalled(opening))
    assert cause.decision.field == RELEASE
    (cause,) = watch.causes(failure=stalled(Node()))
    assert cause.decision.field == CLEARANCE


def test_a_turn_is_not_blamed_on_how_fast_it_moves_along(watch, one, monkeypatch):
    class Turn(Node):
        pass

    monkeypatch.setattr(module, "CartesianOrientation", Turn)
    lifting = Node(parent_node=one.follower.node, cruise_linear_velocity=0.1)
    (cause,) = watch.causes(failure=stalled(Turn(parent_node=lifting)))
    assert cause.decision.field == "goal_pose"
    (cause,) = watch.causes(failure=stalled(Node(parent_node=lifting)))
    assert cause.decision.field == PLACING


def test_a_number_that_is_not_the_decided_one_is_not_blamed(watch, one):
    opening = Node(parent_node=one.follower.node, max_joint_velocity=0.3)
    (cause,) = watch.causes(failure=stalled(opening))
    assert cause.decision.field == "goal_pose"
    assert cause.went_wrong.trouble == Trouble.NOT_AS_WANTED


def test_a_speed_that_is_as_high_as_usual_was_not_too_low(watch, one):
    one.step.decisions[RELEASE].number = one.numbers_decided[RELEASE] = 1.0
    opening = Node(parent_node=one.follower.node, max_joint_velocity=1.0)
    (cause,) = watch.causes(failure=stalled(opening))
    assert cause.decision.field == "goal_pose"


def test_the_words_say_what_happened():
    seen = dataclasses.replace(touch(), second=2.34)
    assert str(seen) == (
        "milk touched cabinet during PathPlanningNavigateAction, "
        "2.3 s after the beginning"
    )
