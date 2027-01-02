"""The two frames of every action and event, before it and after it, and what is made of them."""

import copy
import json
import pathlib

import pytest

from kr_systems.knowledge_systems.frames import Beliefs, ExampleDescriber, FrameGenerator, KnowledgeBase
from kr_systems.knowledge_systems.frames.frame_classes.actions import ACTIONS, PickingUp, Placing
from kr_systems.knowledge_systems.frames.frame_classes.entities import Cup, DiningTable, Robot, Shelf
from kr_systems.knowledge_systems.frames.frame_classes.events import EVENTS
from kr_systems.knowledge_systems.frames.frame_classes.expectations import Verdict
from kr_systems.knowledge_systems.frames.frame_classes.expressions import evaluate
from kr_systems.knowledge_systems.frames.frame_classes.frame import Status
from kr_systems.knowledge_systems.frames.frame_classes.transitions import Aspect, Transition
from kr_systems.knowledge_systems.frames.knowledge.explaining import explain
from kr_systems.knowledge_systems.frames.knowledge.queries import find

MORNING = json.loads((pathlib.Path(__file__).parents[4] / "kr_systems" / "demos" / "frames" / "example_morning.json").read_text())
MORNING["people"] = []
JAM = "bring the jam jar to the shelf"


@pytest.fixture
def knowledge():
    return KnowledgeBase(describer=ExampleDescriber())


def everything_learned(knowledge):
    for name in ("Wiping", "Pouring", "Scooping", "Opening"):
        knowledge.action_or_new(name)
    knowledge.event_or_new("Leaking", "the carton leaked")
    return knowledge


def understand(knowledge, text=JAM, data=MORNING):
    return FrameGenerator(knowledge=knowledge).understand(text, Beliefs.from_data(copy.deepcopy(data)))


def test_both_frames_have_the_same_terminals(knowledge):
    everything_learned(knowledge)
    transitions = [knowledge.transition(action) for action in knowledge.actions if not action.is_general]
    transitions += [event.transition for event in knowledge.events.values()]
    assert len(transitions) == len(ACTIONS) + 4 + len(EVENTS) + 1
    for transition in transitions:
        before = [aspect.slot for aspect in transition.before.aspects]
        after = [aspect.slot for aspect in transition.after.aspects] + [p.slot for p in transition.after.possible]
        assert sorted(before) == sorted(after)
        assert transition.changes, transition.before.name


def test_changes_are_what_differs():
    before = Aspect.all({"target.clean": "False", "target.clear": "True", "tool.held": "True", "target.wet": None})
    after = Aspect.all({"target.clean": "True", "target.clear": "True", "target.wet": "True"})
    transition = Transition.of(["Wiping"], before, after)
    assert [str(effect) for effect in transition.changes] == [
        "target.clean: False becomes True",
        "target.wet: anything becomes True",
    ]
    assert transition.after.aspect("tool.held").holds == "True"  # what is not mentioned is shared


@pytest.mark.parametrize("action", [Placing, PickingUp])
def test_a_written_frame_before_meets_the_expectations(action):
    robot, cup = Robot(), Cup()
    cup.believe("location", DiningTable(), Status.OBSERVED)
    doing = (
        Placing(robot=robot, target=cup, destination=Shelf()) if action is Placing else action(robot=robot, target=cup)
    )
    for aspect in action.transition().before.aspects:
        role, slot = aspect.slot.split(".")
        if aspect.holds is not None:
            getattr(doing, role).observe(slot, evaluate(aspect.holds, doing))
    assert all(expectation.check(doing).verdict is Verdict.SATISFIED for expectation in action.written_expectations())
    for thing, slot, value in action.transition().carried_out_on(doing):
        thing.infer(slot, value)
    assert cup.held is (action is PickingUp) and robot.hand_empty is (action is Placing)


def test_the_frames_are_inherited(knowledge):
    everything_learned(knowledge)
    transition = knowledge.transition(knowledge.action("Pouring"))
    assert transition.after.lineage == ("AfterPouring", "AfterTransferring")
    assert transition.after.aspect("target.empty").holds == "False"
    assert transition.before.aspect("source.held").holds == "True"  # which is what Pouring expects


def test_a_representation_shows_both_frames(knowledge):
    placing = understand(knowledge).representation().frame("Placing")
    before, after = placing.starts_as, placing.ends_as
    assert (before.name, after.name) == ("BeforePlacing", "AfterPlacing")
    assert [slot.name for slot in before.slots] == [slot.name for slot in after.slots]
    assert (before.slot("target.held").value, after.slot("target.held").value) == (True, False)
    assert (before.slot("target.location").value, after.slot("target.location").value) == ("DiningTable", "Shelf")
    assert after.slot("destination.clear").status == "unknown"  # nobody can tell whether there is room for more


def test_an_event_shows_what_is_uncertain_afterwards(knowledge):
    (falling,) = understand(knowledge, "the cup fell off the table").representation().of_role("event")
    assert falling.starts_as.slot("target.location").value == "DiningTable"
    assert falling.ends_as.slot("target.location").value == "Floor"
    assert falling.ends_as.slot("target.broken").status == "default"


def test_what_makes_something_is_found_by_comparing_the_frames(knowledge):
    everything_learned(knowledge)
    assert find(knowledge, "actions that make Surface.clean true") == ["Wiping"]
    assert "Leaking" in find(knowledge, "events that make Surface.clean false")


def test_the_frames_can_be_looked_up(knowledge):
    text = explain(knowledge, "AfterFalling", "x")
    assert "target.location is destination" in text and "target.broken may be True" in text
    assert explain(knowledge, "AfterDancing", "x") == "There is no AfterDancing."


def test_both_frames_are_saved(knowledge, tmp_path):
    everything_learned(knowledge)
    path = tmp_path / "learned.json"
    knowledge.save(path)
    loaded = KnowledgeBase.load(path, ExampleDescriber())
    assert loaded.learned_actions == knowledge.learned_actions and loaded.learned_events == knowledge.learned_events


def test_what_was_picked_up_is_not_on_its_surface_any_more():
    assert PickingUp.transition().after.aspect("target.location").holds is None


@pytest.mark.parametrize(
    ("is_open", "verdict"), [(True, Verdict.SATISFIED), (False, Verdict.VIOLATED), (None, Verdict.UNKNOWN)]
)
@pytest.mark.parametrize("action", ["Pouring", "Scooping"])
def test_what_something_is_taken_out_of_has_to_be_open(knowledge, action, is_open, verdict):
    everything_learned(knowledge)
    source = Cup()
    if is_open is not None:
        source.observe("open", is_open)
    doing = knowledge.action(action)(
        robot=Robot(), substance=knowledge.kind("Substance")(), source=source, target=Cup()
    )
    (expected,) = [each for each in knowledge.expectations(type(doing)) if each.condition == "source.open == True"]
    assert expected.check(doing).verdict is verdict
    assert expected.otherwise.action == "Opening"
