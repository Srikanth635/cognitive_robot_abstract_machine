"""What things look like is a most probable default that observation replaces, and it helps to tell what they are."""

import pytest

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    FrameGenerator,
    KnowledgeBase,
    Look,
    Lookalike,
    Sighting,
)
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import ContractError
from kr_systems.knowledge_systems.frames.frame_classes.looks import OUTLINES, Cue
from kr_systems.knowledge_systems.frames.frame_classes.sides import SIDES
from kr_systems.knowledge_systems.frames.frame_classes.values import Form
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence
from kr_systems.knowledge_systems.frames.knowledge.queries import QueryError, find
from kr_systems.knowledge_systems.frames.knowledge.recognition import FrameMatcher, Viewpoint


def matcher():
    return FrameMatcher(knowledge=KnowledgeBase(describer=Lookalike()))


def room(*things, context="home", **surface):
    return Beliefs(
        context=context,
        surfaces={"counter": "Countertop", "table": "DiningTable"},
        robot_at="counter",
        views={"counter": Look(things=list(things), surface_state=surface)},
    )


def shown(generator, *things, text="bring the cup to the table", **surface):
    return generator.understand(text, room(*things, **surface)).representation()


# Defaults that observation replaces ----------------------------------------------------


def test_looks_are_defaults_until_something_is_seen():
    generator = FrameGenerator(knowledge=KnowledgeBase(describer=Lookalike()))
    before = shown(generator).frame("Cup")
    assert (before.slot("material").value, before.slot("material").status) == ("ceramic", "default")
    assert dict(before.slot("material").others) == {"plastic": 0.1, "steel": 0.05}
    cup = Sighting(name="cup_1", category="Cup", features={"material": "plastic", "colour": "green"})
    after = shown(generator, cup).frame("Cup")
    assert (after.slot("material").value, after.slot("material").status) == ("plastic", "observed")
    assert after.slot("colour").value == "green" and after.slot("finish").status == "default"
    assert "shape: [form: cylinder" in str(shown(generator, cup))


def test_what_is_seen_often_becomes_the_default():
    knowledge = KnowledgeBase(describer=Lookalike())
    for number in range(6):
        knowledge.record(Evidence(kind="Cup", slot="material", value="plastic", context="home", individual=f"{number}"))
    here, elsewhere = (knowledge.slots(knowledge.kind("Cup"), where)["material"] for where in ("home", "holiday flat"))
    assert here.typical == "plastic" and dict(here.alternatives)["ceramic"] > 0
    assert elsewhere.typical == "ceramic"


# From one side -------------------------------------------------------------------------


def test_every_form_has_an_outline_from_every_side():
    assert all(set(OUTLINES[form]) == set(SIDES) for form in Form)


@pytest.mark.parametrize("side, kind", [("above", "Plate"), ("side", "Plate")])
def test_an_outline_means_something_else_from_every_side(side, kind):
    features = {"width": 250.0, "outline": OUTLINES["disc"][side], "colour": "white"}
    assert matcher().recognise(features, None, "home", Viewpoint(seen_from=side)).kind == kind


def test_a_handle_may_be_on_the_far_side():
    features = {"width": 80.0, "height": 95.0, "has_handle": False, "material": "ceramic"}
    assert matcher().recognise(features, None, "home").excuse
    from_the_side = matcher().recognise(features, None, "home", Viewpoint(seen_from="side"))
    assert (from_the_side.kind, from_the_side.excuse) == ("Cup", None)


def test_what_cannot_be_told_from_a_side_is_not_believed():
    cup = Sighting(name="cup_1", category="Cup", features={"height": 20.0, "width": 81.0}, seen_from="above")
    frame = shown(FrameGenerator(knowledge=KnowledgeBase(describer=Lookalike())), cup).frame("Cup")
    assert (frame.slot("height").value, frame.slot("width").value) == (95.0, 81.0)
    with pytest.raises(ContractError, match="above or side"):
        Sighting(name="cup_1", seen_from="behind")


def test_colours_and_materials_tell_things_of_the_same_size_apart():
    sizes = {"width": 72.0, "height": 105.0}
    assert matcher().recognise(sizes | {"finish": "transparent", "material": "glass"}, None, "home").kind == "Glass"
    assert matcher().recognise(sizes | {"finish": "shiny", "material": "ceramic"}, None, "home").kind == "Cup"


def test_what_one_looks_for_decides_between_two_that_fit():
    features = {"width": 75.0, "height": 108.0}
    found = {
        wanted: matcher().recognise(features, None, "home", Viewpoint(wanted=frozenset({wanted}))).kind
        for wanted in ("Cup", "Glass")
    }
    assert found == {"Cup": "Cup", "Glass": "Glass"}


# Signs of what cannot be seen ----------------------------------------------------------


def test_something_that_steams_is_most_likely_hot():
    cup = Sighting(name="cup_1", category="Cup", state={"steaming": True})
    representation = shown(FrameGenerator(knowledge=KnowledgeBase(describer=Lookalike())), cup)
    hot = representation.frame("Cup").slot("hot")
    assert (hot.value, hot.status, hot.confidence) == (True, "default", 0.95)
    assert any("most likely hot, because it is steaming" in remark for remark in representation.remarks)


def test_what_is_measured_counts_more_than_a_sign():
    cup = Sighting(name="cup_1", category="Cup", state={"steaming": True, "hot": False})
    representation = shown(FrameGenerator(knowledge=KnowledgeBase(describer=Lookalike())), cup)
    assert "hot" not in [slot.name for slot in representation.frame("Cup").slots if slot.value is True]


def test_new_signs_can_be_learned_and_are_saved(tmp_path):
    knowledge = KnowledgeBase(describer=Lookalike())
    knowledge.learn_cue(Cue(sign="smoking", kind="Item", slot="burning", value=True, how_likely=0.9, because="fire"))
    knowledge.save(tmp_path / "store.json")
    again = KnowledgeBase.load(tmp_path / "store.json", Lookalike())
    cup = Sighting(name="cup_1", category="Cup", state={"smoking": True})
    assert shown(FrameGenerator(knowledge=again), cup).frame("Cup").slot("burning").value is True


def test_questions_about_what_nobody_knows_are_refused():
    knowledge = KnowledgeBase(describer=Lookalike())
    for question in ("things that are Magic", "facts that are true"):
        with pytest.raises(QueryError):
            find(knowledge, question)
