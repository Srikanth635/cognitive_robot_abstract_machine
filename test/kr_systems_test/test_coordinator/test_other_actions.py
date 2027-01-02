"""
Picking up, pouring and actions that no system knows, with other things in CRAM's
apartment.

No model is asked: these are the parts that need none.
"""

from dataclasses import dataclass

import pytest
from .. import trial_kitchen  # noqa: E402
from kr_systems import NOT_KNOWN, NotDescribed, Prepared
from kr_systems.finding_out_actions import TellsActions

pytest.importorskip("coraplex")
pytest.importorskip("kr_systems.coordinator.cram")
from coraplex.robot_plans.actions.composite.tool_based import (
    CuttingAction,
    PouringAction,
)  # noqa: E402
from coraplex.robot_plans.actions.core.pick_up import PickUpAction  # noqa: E402

from coraplex.robot_plans.actions.core.navigation import (  # noqa: E402
    PathPlanningNavigateAction,
)

from kr_systems.careful_execution.turn_upright_after_pouring import (  # noqa: E402
    TurnUprightAfterPouring,
)
from kr_systems.coordinator import By, Coordinator, Decision, Grade, Says  # noqa: E402
from kr_systems.coordinator.cram import (  # noqa: E402
    NumberName,
    OneAction,
    PuttingAway,
    all_five,
    described,
)
from kr_systems.coordinator.cram.action.ways import (  # noqa: E402
    Helpers,
    transformations,
)


@pytest.fixture(scope="module")
def kitchen():
    return trial_kitchen.make(
        "milk",
        "mug",
        "full_mug",
        "knife",
        "sponge",
        "bread",
        "plate",
        "theremin",
        unmeasured=("full_mug",),
    )


@pytest.fixture
def one(kitchen):
    def made(action, field, about, open=None, **more):
        coordinator = Coordinator(experts=all_five(kitchen.world, "kitchen"))
        common = dict(
            coordinator=coordinator,
            context=kitchen.context,
            arm=kitchen.arm,
            intention="Do it",
        )
        if action is None:
            return PuttingAway(graspable=kitchen.made[about], **common)
        return OneAction(
            action=action,
            things={field: kitchen.made[about]},
            open=open,
            **common,
            **more,
        )

    return made


def said(one, system, topic):
    return {
        each.option: each
        for each in one.coordinator.expert_named(name=system).answer(
            topic=topic, step=one.step
        )
    }


def pouring(one):
    return one(
        PouringAction,
        "source_container",
        "milk",
        "target_container",
        told={"substance": "Milk"},
    )


def test_what_was_poured_from_is_turned_upright_after_everything_else(one):
    pour = pouring(one)
    helpers = Helpers.from_coordinator(coordinator=pour.coordinator)
    (*_, last) = transformations(pour, helpers)
    assert isinstance(last, TurnUprightAfterPouring)


def test_picking_up_leaves_only_numbers_open(one):
    step = one(PickUpAction, "grasp_candidate", "milk").step
    names = {each.name for each in step.fields}
    assert {
        "lift_cruise_linear_velocity",
        "max_grasp_closing_velocity",
    } <= names and not step.options


def test_the_options_for_pouring_are_what_stands_there_free(one, kitchen):
    options = {each.name: each for each in pouring(one).step.options}
    assert {"Mug mug", "Mug full_mug", "Plate plate"} <= options.keys() and not any(
        "milk" in each for each in options
    )
    assert not any(each.thing.root is kitchen.fridge.root for each in options.values())
    assert options[
        "Mug mug"
    ].words  # what CRAM says that it is, for whoever does not know the word


def test_a_level_that_nobody_has_measured_rules_nothing_out(one):
    level = {
        fact.option: fact
        for fact in pouring(one).step.ground()
        if "full" in fact.words.replace("full_mug", "")
    }
    assert level["Mug mug"].holds is True and "0% full" in level["Mug mug"].words
    noted, unknown = level["Mug full_mug"], level["Plate plate"]
    assert (
        noted.holds is False and noted.grade is Grade.NOTED and not noted.rules_out
    ) and "is noted to be 100% full" in noted.words
    assert unknown.holds is NOT_KNOWN and unknown.grade is Grade.NOT_SEEN


def test_a_thing_at_hand_is_on_what_carries_it_or_in_a_hand(one, kitchen):
    options = {each.name: each for each in pouring(one).step.options}
    (fact, *_) = options["Mug mug"].look()
    assert fact.words == "Mug mug is at hand, on island_countertop"
    world, mug = kitchen.world, kitchen.made["mug"].root
    parent, arm = mug.parent_connection.parent, kitchen.robot.right_arm
    with world.modify_world():
        world.move_branch(branch_root=mug, new_parent=arm.end_effector.tool_frame)
    try:
        (fact, *_) = options["Mug mug"].look()
        assert fact.words.endswith(f"in {arm.end_effector.name.name}")
    finally:
        with world.modify_world():
            world.move_branch(branch_root=mug, new_parent=parent)


def test_two_systems_can_say_different_things_of_the_same_mug(one):
    pour = pouring(one)
    assert said(pour, "frames", "what is usual")["Mug full_mug"].says is Says.FOR
    against = said(pour, "properties", "what suits")
    assert (
        against["Mug full_mug"].says is Says.AGAINST
        and not against["Mug full_mug"].is_guess
        and "Mug mug" not in against
    )


def test_an_action_that_nobody_knows_is_still_a_step(one):
    cut = one(CuttingAction, "object_to_cut", "bread", "tool")
    assert {"CuttingKnife knife", "Sponge sponge"} <= {
        each.name for each in cut.step.options
    }
    with pytest.raises(Exception, match="No frame is known"):
        cut.coordinator.expert_named(name="frames").answer(
            topic="what is usual", step=cut.step
        )
    assert said(cut, "properties", "what suits")["Sponge sponge"].says is Says.AGAINST


def test_what_is_only_like_something_known_is_a_guess(one):
    guessed = said(one(None, None, "theremin"), "frames", "what is usual")
    known = said(one(None, None, "mug"), "frames", "what is usual")
    assert guessed and all(each.is_guess for each in guessed.values())
    assert not known[
        "Cabinet cabinet1"
    ].is_guess  # the frames name a shelf in it, and mean the cabinet


def test_the_frames_learn_from_a_step_with_ways_that_no_field_is_named_after(one):
    pick = one(PickUpAction, "grasp_candidate", "milk")
    with pick.coordinator.asking(Prepared(answers={})):
        pick.step.prepare()
        pick.finish(done=False)
    assert any(
        each.is_added is None and each.chosen is None
        for each in pick.step.decisions.values()
    )
    lessons = [
        str(each) for each in pick.coordinator.lessons if each.system == "frames"
    ]
    assert lessons and not any("because of" in each for each in lessons)


# %% the drive before it


def clearance_of(one):
    return next(
        (n for n in one.step.fields if n.name == NumberName.OBSTACLE_CLEARANCE), None
    )


def test_the_clearance_is_open_only_if_the_robot_drives_there(one):
    taking = PickUpAction, "grasp_candidate", "milk"
    number = clearance_of(one(*taking, drives_there=True))
    assert clearance_of(one(*taking)) is None
    assert (number.low, number.usual) == (0.0, 0.0)
    assert described(PathPlanningNavigateAction, number.name) in number.words


def test_a_clearance_of_the_plan_is_taken_as_it_is(one):
    told = {NumberName.OBSTACLE_CLEARANCE: 0.07}
    taking = one(
        PickUpAction, "grasp_candidate", "milk", drives_there=True, by_the_plan=told
    )
    assert clearance_of(taking) is None
    assert taking.obstacle_clearance == 0.07


def test_without_a_decision_coraplex_drives_as_before(one):
    taking = one(PickUpAction, "grasp_candidate", "milk", drives_there=True)
    assert taking.obstacle_clearance == PathPlanningNavigateAction.obstacle_clearance


@pytest.mark.parametrize(
    ("driven", "counts_as"), [(0.1, True), (0.05, None)], ids=["all", "no room"]
)
def test_less_clearance_for_want_of_room_is_no_mistake(one, driven, counts_as):
    name = NumberName.OBSTACLE_CLEARANCE
    taking = one(PickUpAction, "grasp_candidate", "milk", drives_there=True)
    decision = Decision(
        field=name, number=0.1, settled_by=By.REASONING, because="", step=taking.step
    )
    taking.step.decisions[name] = decision
    taking.follower.clearance = driven
    taking.step.reached(**taking.follower._numbers_of_drive())
    assert decision.reached_the_action is counts_as


# %% what nobody has described


@dataclass(eq=False, repr=False, kw_only=True)
class WeighInTheHandAction(PickUpAction):
    """
    Weigh the thing in the hand.
    """


class TakesEverythingForPlacing(TellsActions):
    """
    Understands every action as the same one.
    """

    def action_meant_by(self, *, words):
        return "Placing"


@pytest.mark.parametrize(
    "system, topic",
    [
        ("flanagan", "how it goes"),
        ("image schemas", "scenes"),
        ("causes", "what could go wrong"),
    ],
)
def test_of_an_action_that_is_like_none_a_system_says_why_it_says_nothing(
    one, system, topic
):
    with pytest.raises(NotDescribed):
        said(one(WeighInTheHandAction, "grasp_candidate", "milk"), system, topic)


@pytest.mark.parametrize(
    "system, topic",
    [
        ("flanagan", "how it goes"),
        ("image schemas", "scenes"),
        ("causes", "what could go wrong"),
    ],
)
def test_what_is_taken_over_from_a_similar_action_is_a_guess(one, system, topic):
    weigh = one(WeighInTheHandAction, "grasp_candidate", "milk")
    expert = weigh.coordinator.expert_named(name=system)
    expert.system.understands_words_by = TakesEverythingForPlacing()
    guessed = expert.answer(topic=topic, step=weigh.step)
    assert guessed and all(
        each.is_guess and "taken for 'Placing'" in each.words for each in guessed
    )


def test_a_can_that_nobody_has_described_weighs_what_cans_usually_do():
    kitchen = trial_kitchen.make("soup")
    pick = OneAction(
        action=PickUpAction,
        things={"grasp_candidate": kitchen.made["soup"]},
        coordinator=Coordinator(experts=all_five(kitchen.world, "kitchen")),
        context=kitchen.context,
        arm=kitchen.arm,
        intention="Do it",
    )
    properties = pick.coordinator.expert_named(name="properties")
    frames = pick.coordinator.expert_named(name="frames")
    values = {each.property_name: each for each in properties.values(step=pick.step)}
    usual = frames.system.find_out(thing="Can", property_name="weight")
    low, high = usual.source.least, usual.source.most
    assert values["weight"].value == pytest.approx((low + high) / 2)
    assert values["weight"].source == "properties"
