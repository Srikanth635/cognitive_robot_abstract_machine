"""What is really of use for an action, which is less than what can play a role in it."""

import dataclasses
import json

import pytest
from krrood.entity_query_language.factories import entity

from kr_systems.knowledge_systems.frames import (
    ActionInput,
    Beliefs,
    CouldBeUsedIn,
    FrameGenerator,
    Frames,
    KnowledgeBase,
    Look,
    Sighting,
    household,
)
from kr_systems.knowledge_systems.frames.frame_classes.actions import PickingUp
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item, Surface, Vessel
from kr_systems.knowledge_systems.frames.frame_classes.generated import GeneratedAction, Role
from kr_systems.knowledge_systems.frames.knowledge.checks import ActionChecker, role_kinds
from kr_systems.knowledge_systems.frames.knowledge.explaining import explain_action
from kr_systems.knowledge_systems.frames.knowledge.suitability import ANYTHING, suited_for

OPEN_TO_EVERYTHING = {
    ("Discarding", "target"), ("Storing", "target"), ("Wrapping", "target"), ("Pushing", "target"), ("Pulling", "target"),
    ("HandingOver", "target"), ("PlacingBeside", "target"), ("PlacingBeside", "neighbour"), ("PlacingOnto", "target"),
    ("PlacingOnto", "base"), ("PlacingInside", "target"), ("TakingOut", "target"), ("Making", "target"),
    ("Removing", "target"), ("Replacing", "target"), ("Assembling", "target"), ("Fixing", "target"),
    ("Attaching", "target"), ("Attaching", "base"), ("Packing", "target"), ("Inspecting", "target"),
    ("InspectingInLight", "target"), ("LookingInto", "target"), ("MovingFurniture", "destination"),
    ("Carrying", "target"), ("Carrying", "destination"),
}  # fmt: skip


@pytest.fixture(scope="module")
def frames():
    return Frames()


@pytest.fixture(scope="module")
def knowledge(frames):
    return frames.knowledge


def used_in(frames, action):
    thing = frames.things()
    return {str(each) for each in entity(thing).where(CouldBeUsedIn(thing=thing, action=action)).tolist()}


def test_nobody_fries_in_a_mug(frames):
    frying = used_in(frames, "Frying")
    assert {"Pan", "Pot", "Cooktop", "Egg"} <= frying
    assert not {"Mug", "Cup", "Glass", "Jug", "Bowl", "Vessel", "Oven", "Spoon"} & frying
    assert frames.frame("Mug").is_a("Vessel") and role_kinds(frames.kind("Frying"))["container"] is Vessel


def test_the_state_that_changes_says_what_can_be_treated_so(frames):
    cutting = used_in(frames, "Cutting")
    assert {"Apple", "Scissors", "CuttingKnife", "CuttingBoard"} <= cutting and not {"Mug", "Book", "Spoon"} & cutting
    assert used_in(frames, "Unloading") == {"Dishwasher", "WashingMachine", "TumbleDryer"}


def test_what_can_be_done_with_everything_says_nothing_about_a_thing(frames, knowledge):
    assert not used_in(frames, "PickingUp") and not used_in(frames, "Pushing")
    assert suited_for(knowledge, PickingUp) == {}


def test_every_role_of_the_library_says_what_is_of_use(knowledge):
    """By its families, by the state that it is about, or on purpose not at all."""
    silent = {
        (action.__name__, role)
        for action in knowledge.actions
        if issubclass(action, GeneratedAction)
        for role in role_kinds(action).keys() - suited_for(knowledge, action).keys() - {"robot"}
    }
    assert silent == OPEN_TO_EVERYTHING


def test_what_is_usual_and_every_family_suits(knowledge):
    for action in knowledge.actions:
        for role, suited in suited_for(knowledge, action).items():
            assert all(knowledge.is_kind_of(name, role_kinds(action)[role].__name__) for name in suited.families)
            usual = knowledge.slots(action)[role].typical if role in knowledge.slots(action) else None
            assert usual is None or suited.takes(knowledge, usual), (action.__name__, role, usual)


def test_a_role_shows_its_families(frames):
    roles = {role.name: role for role in frames.frame("Frying").roles}
    assert [str(family) for family in roles["container"].fits] == ["Pan", "Pot"]
    assert roles["target"].state == "cooked" and roles["target"].fits == ()
    assert roles["robot"].fits == () and not roles["robot"].suits(frames.frame("Mug"))
    assert "container: Vessel, of use is Pan or Pot, usually Pan" in explain_action(frames.knowledge, frames.kind("Frying"))


def test_of_what_is_hardly_known_nobody_can_tell(knowledge):
    container = suited_for(knowledge, knowledge.action("Frying"))["container"]
    assert container.rules_out(knowledge, "Mug") and not container.rules_out(knowledge, "Pan")
    assert not container.takes(knowledge, "Vessel") and not container.rules_out(knowledge, "Vessel")  # it may be a pan


def kitchen(**things):
    on_counter = [Sighting(name=name, category=kind) for name, kind in things.items()]
    return Beliefs(
        context="kitchen",
        surfaces={"counter_1": "Countertop", "cooktop_1": "Cooktop"},
        robot_at="counter_1",
        views={"counter_1": Look(things=on_counter), "cooktop_1": Look(things=[])},
    )


def ask(given, beliefs):
    return FrameGenerator(knowledge=KnowledgeBase(describer=household())).understand(given, beliefs).representation()


def test_a_mug_is_no_candidate_for_frying_but_a_pot_is():
    given = ActionInput(action="Frying", candidates={"container": ("mug_1", "pot_1")})
    shown = ask(given, kitchen(mug_1="Mug", pot_1="Pot", egg_1="Egg"))
    choice = next(choice for choice in shown.choices if choice.role == "container")
    fits = {candidate.entity: candidate for candidate in choice.candidates}
    assert fits["mug_1"].fit == "unlikely" and "usually Pan or Pot" in fits["mug_1"].because[0]
    assert fits["pot_1"].fit != "unlikely"


def test_what_somebody_asks_for_is_done_and_remarked_on():
    shown = ask("fry the egg in the mug", kitchen(mug_1="Mug", pan_1="Pan", egg_1="Egg"))
    frying = shown.frame(shown.goals[0])
    assert shown.frame(frying.slot("container").frame).kind == "Mug"
    assert any("Mug as the container of Frying is unusual" in remark for remark in shown.remarks)
    usual = ask("fry the egg in the pan", kitchen(pan_1="Pan", egg_1="Egg"))
    assert not any("unusual" in remark for remark in usual.remarks)


def with_role(description, **changes):
    roles = tuple(dataclasses.replace(r, **changes) if r.name == "container" else r for r in description.roles)
    return dataclasses.replace(description, name="Searing", origin="model", roles=roles)


def test_a_description_that_contradicts_itself_is_refused():
    knowledge = KnowledgeBase(describer=household())
    frying = knowledge.action_or_new("Frying").described_by
    assert ActionChecker(knowledge, with_role(frying)).check("Searing") == []
    for fits, problem in ((("Spoon",), "Spoon is not a Vessel"), (("Zork",), "there is no known Vessel among Zork"), (("Pot",), "Pan is what is usual")):
        assert any(problem in each for each in ActionChecker(knowledge, with_role(frying, fits=fits)).check("Searing"))


def test_what_was_saved_before_gets_it_from_the_library(tmp_path):
    knowledge, path = KnowledgeBase(describer=household()), tmp_path / "store.json"
    knowledge.action_or_new("Frying")
    knowledge.save(path)
    saved = json.loads(path.read_text())
    for role in saved["learned_actions"]["Frying"]["roles"]:
        role.pop("fits", None)
    path.write_text(json.dumps(saved))
    again = KnowledgeBase.load(path, household())
    assert suited_for(again, again.action("Frying"))["container"].families == ("Pan", "Pot")


def test_what_is_open_to_everything_is_what_it_was():
    assert Item in ANYTHING and Surface in ANYTHING and Vessel not in ANYTHING
    assert Role(name="target", kind="Item", prepositions=("",)).fits == ()
