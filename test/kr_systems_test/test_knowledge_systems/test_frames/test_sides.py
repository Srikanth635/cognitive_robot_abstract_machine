"""What a thing looks like from each side, as frames that share their terminals."""

import dataclasses

import pytest

from kr_systems.knowledge_systems.frames import Beliefs, FrameGenerator, KnowledgeBase, Look, Lookalike, Sighting
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import ContractError
from kr_systems.knowledge_systems.frames.frame_classes.looks import OUTLINES
from kr_systems.knowledge_systems.frames.frame_classes.sides import (
    SIDE_VIEWS,
    FromAbove,
    FromTheSide,
    seen_in,
    tells,
    view_name,
)
from kr_systems.knowledge_systems.frames.frame_classes.values import Form
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Default, Description, Origin
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence
from kr_systems.knowledge_systems.frames.knowledge.explaining import explain
from kr_systems.knowledge_systems.frames.knowledge.recognition import Appearance, FrameMatcher, Viewpoint
from kr_systems.knowledge_systems.frames.knowledge.upkeep import Upkeep

HOME = "home"


@pytest.fixture
def knowledge():
    return KnowledgeBase(describer=Lookalike())


def recognise(knowledge, *things, visit="1"):
    beliefs = Beliefs(
        context=HOME,
        surfaces={"counter": "Countertop"},
        robot_at="counter",
        views={"counter": Look(things=list(things))},
        visit=visit,
    )
    return FrameGenerator(knowledge=knowledge).recognise(beliefs)


# The frames --------------------------------------------------------------------------------------------------


def test_each_side_of_each_kind_is_a_frame_that_inherits_like_the_kind(knowledge):
    view = knowledge.viewing.view("Cup", "above")
    assert view.__name__ == "CupFromAbove" and view.kind_seen == "Cup"
    names = [kind.__name__ for kind in view.lineage()]
    assert names[:4] == ["CupFromAbove", "VesselFromAbove", "ItemFromAbove", "FromAbove"]
    assert issubclass(view, FromAbove) and not issubclass(view, FromTheSide)
    assert knowledge.frame_class("CupFromAbove") is view


def test_the_outline_is_its_own_and_everything_else_is_shared(knowledge):
    of_kind = knowledge.slots(knowledge.kind("Cup"), HOME)
    above, side = (knowledge.looks("Cup", seen_from, HOME) for seen_from in ("above", "side"))
    assert (above["outline"].typical, side["outline"].typical) == ("circle", "rectangle")
    assert above["width"] is side["width"] and above["width"] == of_kind["width"]
    assert "height" not in above and "height" in side and "outline" not in knowledge.looks("Cup", None, HOME)


def test_what_is_learned_of_the_kind_is_known_from_every_side(knowledge):
    for number in range(8):
        knowledge.record(Evidence(kind="Cup", slot="width", value=99.0, context=HOME, individual=f"cup_{number}"))
    widths = {knowledge.looks("Cup", side, HOME)["width"].typical for side in SIDE_VIEWS}
    assert len(widths) == 1 and widths.pop() > 90


def test_a_new_kind_has_them_at_once(knowledge):
    form = {"form": Default(value="ball", confidence=0.9)}
    knowledge.learn_kind(
        Description(name="Orange", parent="Item", summary="A fruit.", defaults=form, origin=Origin.MODEL)
    )
    assert {knowledge.looks("Orange", side)["outline"].typical for side in SIDE_VIEWS} == {"circle"}


def test_every_side_knows_every_form():
    assert all(set(OUTLINES[form]) == set(SIDE_VIEWS) for form in Form)
    assert seen_in(view_name("JamJar", "side")) == ("JamJar", "side") and seen_in("JamJar") is None


def test_what_a_side_hides_says_nothing():
    assert not tells("height", 95.0, "above") and tells("height", 95.0, "side")
    assert not tells("has_handle", False, "side") and tells("has_handle", True, "side")
    assert tells("has_handle", False, None)


# Going round -------------------------------------------------------------------------------------------------


def test_going_to_another_side_keeps_what_is_shared_and_expects_the_rest(knowledge):
    turn = knowledge.viewing.turn("Cup", {"width": 82.0, "has_handle": True}, "side", HOME)
    assert turn.kept == {"width": 82.0, "has_handle": True}
    assert turn.expected["outline"].typical == "rectangle" and turn.expected["height"].typical == 95.0
    assert "width" not in turn.expected and str(turn).startswith("from the side: outline rectangle")


def test_it_is_known_from_where_two_kinds_look_different(knowledge):
    plate, bowl = knowledge.viewing.side_to_tell("Plate", "Bowl", ["above"], HOME)
    assert plate.side == "side"
    assert (plate.expected["outline"].typical, bowl.expected["outline"].typical) == ("line", "half circle")
    assert knowledge.viewing.side_to_tell("Plate", "Bowl", ["above", "side"], HOME) is None


# Recognising -------------------------------------------------------------------------------------------------


def test_two_sides_together_tell_more_than_each(knowledge):
    """A circle of 20 cm from above can be a small plate or a large bowl."""
    matcher = FrameMatcher(knowledge=knowledge)
    above, view = {"outline": "circle", "width": 195.0}, Viewpoint(seen_from="above")
    assert matcher.recognise(above, None, HOME, view).kind == "Bowl"
    assert matcher.rivals("Bowl", Appearance(features=above, context=HOME, view=view)) == ["Plate"]
    others = {"side": {"outline": "line", "height": 25.0}}
    both = matcher.recognise(above, None, HOME, Viewpoint(seen_from="above", others=others))
    assert both.kind == "Plate" and both.excuse is None


def test_a_handle_seen_from_above_is_not_doubted_from_the_side(knowledge):
    matcher = FrameMatcher(knowledge=knowledge)
    side = {"width": 82.0, "height": 95.0, "has_handle": False, "outline": "rectangle", "material": "ceramic"}
    hidden = matcher.recognise(side, None, HOME, Viewpoint(seen_from="side"))
    assert hidden.kind == "Cup" and any("far side" in reason.sentence for reason in hidden.reasons)
    others = {"above": {"has_handle": True, "outline": "circle"}}
    seen = matcher.recognise(side, None, HOME, Viewpoint(seen_from="side", others=others))
    assert seen.kind == "Cup" and not seen.reasons


def test_a_second_look_from_another_side_is_added_to_the_first(knowledge):
    from_above = Sighting(name="it", features={"width": 195.0, "outline": "circle"}, seen_from="above")
    understanding = recognise(knowledge, from_above)
    mind = understanding._mind
    assert mind.perception.recognised["it"].kind == "Bowl"
    later = Sighting(name="it", features={"height": 25.0, "outline": "line"}, seen_from="side")
    mind.perception._take_in(mind.world.name_of("counter"), Look(things=[later]))
    assert set(mind.perception.sides["it"]) == {"above", "side"}
    assert mind.perception.recognised["it"].kind == "Plate"


def test_one_can_be_told_which_side_would_tell(knowledge):
    it = Sighting(name="it", features={"width": 195.0, "outline": "circle"}, seen_from="above")
    asked = [q for q in recognise(knowledge, it).representation().questions if q.startswith("Is it a")]
    assert asked and asked[0].startswith("Is it a Bowl or a Plate? Seen from the side, a Bowl has outline half circle")
    it = dataclasses.replace(it, seen_from=None)  # nobody knows from where that was
    assert not any(q.startswith("Is it") for q in recognise(knowledge, it).representation().questions)


# In the picture, and learning --------------------------------------------------------------------------------

CUP = Sighting(
    name="cup_1",
    category="Cup",
    features={"width": 82.0, "outline": "circle", "has_handle": True},
    seen_from="above",
)


def test_the_picture_has_a_frame_for_the_side_that_was_seen(knowledge):
    shown = recognise(knowledge, CUP).network()
    thing = next(node for node in shown.frames if node.role == "thing" and node.seen_as)
    view = shown.frame(thing.seen_as[0])
    assert (view.kind, view.role) == ("CupFromAbove", "side view") and view.slot("thing").frame == thing.id
    assert view.slot("outline").value == "circle" and view.slot("width") == thing.slot("width")
    assert any("from the side: outline rectangle" in line and "height" in line for line in view.elsewhere)


def test_what_is_seen_from_a_side_shifts_that_frame_and_is_saved(knowledge, tmp_path):
    for visit in range(5):
        odd = dataclasses.replace(CUP, name=f"cup_{visit}", features=CUP.features | {"outline": "rectangle"})
        recognise(knowledge, odd, visit=str(visit))._mind.learn()
    assert knowledge.looks("Cup", "above", HOME)["outline"].typical == "rectangle"
    assert knowledge.looks("Cup", "side", HOME)["outline"].confidence == pytest.approx(
        KnowledgeBase(describer=Lookalike()).looks("Cup", "side", HOME)["outline"].confidence
    )
    assert not Upkeep(knowledge=knowledge).problems()
    knowledge.save(tmp_path / "learned.json")
    loaded = KnowledgeBase.load(tmp_path / "learned.json", Lookalike())
    assert loaded.looks("Cup", "above", HOME)["outline"].typical == "rectangle"


def test_it_can_be_explained(knowledge):
    said = explain(knowledge, "CupFromAbove", HOME)
    assert "CupFromAbove < VesselFromAbove" in said and "cannot be told: height" in said
    assert "from the side: outline rectangle" in said


def test_a_thing_can_be_reported_from_two_sides_at_once(knowledge):
    both = dataclasses.replace(CUP, also_seen={"side": {"height": 101.0, "outline": "rectangle"}})
    assert both.visible_features()["height"] == 101.0
    shown = recognise(knowledge, both).network()
    thing = next(node for node in shown.frames if node.role == "thing" and node.seen_as)
    assert len(thing.seen_as) == 2 and thing.slot("height").value == 101.0
    with pytest.raises(ContractError, match="above or side"):
        dataclasses.replace(CUP, also_seen={"behind": {}})
