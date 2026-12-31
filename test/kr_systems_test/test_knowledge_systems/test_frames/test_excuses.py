"""A cup without a handle is still a cup, and there is a reason why it has none."""

import pytest

from kr_systems.knowledge_systems.frames import Beliefs, FrameGenerator, KnowledgeBase, Lookalike
from kr_systems.knowledge_systems.frames.knowledge.excusing import Reason
from kr_systems.knowledge_systems.frames.knowledge.recognition import FrameMatcher, Viewpoint

CUP = {"width": 80.0, "height": 95.0, "has_handle": True}


@pytest.fixture
def matcher():
    return FrameMatcher(knowledge=KnowledgeBase(describer=Lookalike()))


def reasons(found):
    return {excuse.reason: excuse for excuse in found.reasons}


def seen(features, category=None, **state):
    thing = {"name": "thing_1", "category": category, "features": features, "state": state}
    return FrameGenerator(knowledge=KnowledgeBase(describer=Lookalike())).recognise(
        Beliefs.from_data(
            {"context": "home", "surfaces": {"shelf_1": "Shelf"}, "views": {"shelf_1": {"things": [thing]}}}
        )
    )


def test_a_handle_that_nearly_all_have_may_have_broken_off(matcher):
    found = matcher.recognise(CUP | {"form": "cylinder", "material": "ceramic", "has_handle": False}, None, "test")
    assert found.kind == "Cup" and found.excuse == "Cup, but without a handle"
    assert reasons(found)[Reason.BROKEN].implies == {"handle_broken": (True, 0.5)}


def test_a_crack_makes_that_likely():
    shown = str(seen(CUP | {"has_handle": False}, "Cup", cracked=True).representation())
    assert "thing_1 is still a Cup: its handle has most likely broken off, because it is cracked." in shown
    assert "handle_broken: true" in shown.replace("handle broken", "handle_broken")


def test_an_undamaged_cup_needs_no_excuse():
    assert "is still" not in str(seen(CUP, "Cup").representation())


def test_a_handle_may_be_on_the_far_side(matcher):
    found = matcher.recognise(CUP | {"has_handle": False}, None, "test", Viewpoint(seen_from="side"))
    assert found.kind == "Cup"
    assert Reason.HIDDEN in reasons(found) and Reason.BROKEN not in reasons(found)
    assert not reasons(found)[Reason.HIDDEN].implies


def test_all_of_it_too_small_is_a_toy(matcher):
    slots = matcher.knowledge.slots(matcher.knowledge.kind("Jug"), "test")
    real = {name: slots[name].typical for name in ("width", "height", "length")}
    small = {name: value * 0.3 for name, value in real.items()} | {"has_handle": True}
    found = matcher.recognise(small, None, "test")
    assert reasons(found)[Reason.TOY].implies == {"toy": (True, 0.7)}


def test_an_unusual_measure_is_a_variant(matcher):
    found = matcher.recognise(CUP | {"height": 128.0}, None, "test")
    assert found.kind == "Cup" and Reason.VARIANT in reasons(found)
