"""Actions of CRAM that do others one after the other, and the failures that were seen in our runs."""

import pytest

from kr_systems.knowledge_systems.causal import ACTIONS, JOINED, CausalError, CausalSystem, Known, Mishap, NoSuchModel


@pytest.mark.parametrize("name", [each for action in (*ACTIONS, *JOINED) for each in (action.name, action.also_called)])
def test_every_action_has_a_model_that_usually_goes_well(name):
    assert CausalSystem().model_of(name).what_if().is_success


def test_a_joined_action_knows_what_an_earlier_part_left_behind():
    model = CausalSystem().model_of("PickAndPlaceAction", object="carton", support="table", other_support="shelf")
    assert model.participants["picking up support"] == "table" and model.participants["placing support"] == "shelf"
    time = model.what_if(picking_up_grip_spot="far from the middle", placing_object_shape="narrow base")
    assert time.value_of("placing_object_ends_up") == "tipped over"
    causes = {fact.variable.name for cause in time.causes_of("placing_object_ends_up") for fact in cause.facts}
    assert "picking up grip spot" in causes


def test_what_was_done_before_reaches_over_a_step_in_between():
    model = CausalSystem().sequence("PickingUp", "Carrying", "Placing")
    assert model.what_if(picking_up_grip_spot="far from the middle").value_of("placing_object_in_hand") == "leaning"


def test_two_things_are_not_taken_for_one():
    with pytest.raises(NoSuchModel):
        CausalSystem().sequence(("PickingUp", {"object": "mug"}), ("Placing", {"object": "plate"}))


def test_nobody_takes_part_who_has_no_part():
    with pytest.raises(CausalError, match="goal"):
        CausalSystem().model_of("PickAndPlaceAction", goal="mug")


# %% the failures that were seen


@pytest.mark.parametrize(
    ("action", "failed", "remedy"),
    [
        ("Placing", {"room_around": "little", "distance_kept": "none", "neighbours": "knocked"}, {"distance kept": "some"}),
        ("PickingUp", {"grip_spot": "far from the middle", "object_in_hand": "leaning"}, {"grip spot": "near the middle"}),
        ("Pouring", {"turned_back": "no", "object_at_the_end": "tilted"}, {"turned back": "yes"}),
        ("Navigating", {"way": "narrow", "clearance": "ample", "robot_arrives": "no"}, None),
        ("Placing", {"place": "taken", "object_ends_up": "not there"}, None),
        ("PickingUp", {"room_for_hand": "too little", "lift_result": "stays"}, None),
    ],
)
def test_what_failed_in_our_runs_is_explained(action, failed, remedy):
    time = CausalSystem().model_of(action).explain(**failed)[0]
    assert time.failures
    assert [each.settings for each in time.remedies][:1] == ([] if remedy is None else [remedy])


@pytest.mark.parametrize("action", [each for each in ACTIONS if each.signs], ids=lambda each: each.name)
def test_what_anybody_can_see_go_wrong_fits_the_model(action):
    model = CausalSystem().model_of(action.name)
    assert model.signs == action.signs
    for mishap in Mishap:
        if mishap in model.signs:
            time = model.explain(**{name.replace(" ", "_"): value for name, value in model.signs[mishap].items()})[0]
            assert time.failures and any(each.known is Known.OBSERVED for each in time.facts)
