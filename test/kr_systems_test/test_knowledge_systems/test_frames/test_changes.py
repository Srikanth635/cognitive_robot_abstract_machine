"""What an action or event changes, and that showing it changes nothing."""

import copy
import json
import pathlib

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    EventInput,
    ExampleDescriber,
    FrameGenerator,
    KnowledgeBase,
)

MORNING = json.loads((pathlib.Path(__file__).parents[4] / "kr_systems" / "demos" / "frames" / "example_morning.json").read_text())
MORNING["people"] = []
JAM = "bring the jam jar to the shelf"


def understand(text, data=MORNING):
    known = FrameGenerator(knowledge=KnowledgeBase(describer=ExampleDescriber()))
    return known.understand(text, Beliefs.from_data(copy.deepcopy(data)))


def test_an_action_starts_from_one_frame_and_leads_to_another():
    shown = understand(JAM).representation()
    placing = shown.frame("Placing")
    assert placing.starts_as.slot("target.held").value is True
    assert "JamJar.location: DiningTable becomes Shelf" in placing.changes
    assert shown.frame("JamJar").slot("location").frame == "DiningTable"  # nothing has been done
    json.dumps(shown.to_data())


def test_an_action_comes_with_those_that_usually_make_it_possible():
    shown = understand(JAM).representation()
    assert shown.goals == ("Placing",)
    usual = {node.id: [x.repair for x in node.expectations if x.repair] for node in shown.of_role("action")}
    assert usual["Placing"][0] == "PickingUp"  # it has to be in the hand first
    assert {name.partition(" #")[0] for name in usual} == {"Placing", "PickingUp", "Navigating"}


def test_the_same_action_is_shown_once():
    shown = understand("bring the jam jar to the shelf, then bring the cup to the shelf").representation()
    trips = [node.slot("target").frame for node in shown.of_role("action") if node.kind == "Navigating"]
    assert len(trips) == len(set(trips))


def test_an_event_links_two_frames_as_well():
    shown = understand("the cup fell off the table").representation()
    (falling,) = shown.of_role("event")
    assert falling.changes == ("Cup.location: DiningTable becomes Floor",)
    assert shown.frame("Cup").slot("location").frame == "Floor"


def test_what_is_gone_was_there_before():
    shown = understand(EventInput("somebody took the jam jar")).representation()
    (event,) = shown.of_role("event")
    assert event.starts_as.slot("target.present").value is True
    assert event.ends_as.slot("target.present").value is False


def test_frames_name_no_order_and_no_next_step():
    """What usually makes something possible is knowledge.  When to do what is up to whoever acts."""
    data = understand("set the table for 2 for breakfast").representation().to_data()
    assert not {"suggested_order", "worlds", "guesses", "to_check"} & set(data)
