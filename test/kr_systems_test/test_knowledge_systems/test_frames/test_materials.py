"""What may happen in an event: what a thing is made of tells more than what it is called."""

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    EventInput,
    FrameGenerator,
    KnowledgeBase,
    Look,
    Lookalike,
    Sighting,
)


def maker():
    return FrameGenerator(knowledge=KnowledgeBase(describer=Lookalike()))


def kitchen(material=None, **surface):
    features = {"width": 80.0, "height": 95.0, "has_handle": True} | ({"material": material} if material else {})
    cup = Sighting(name="cup_1", category="Cup", features=features)
    return Beliefs(
        context="home",
        room="Kitchen",
        surfaces={"counter": "Countertop", "Floor": "Floor"},
        robot_at="counter",
        views={"counter": Look(things=[cup]), "Floor": Look(surface_state=surface)},
    )


def chance_that_it_broke(generator, beliefs):
    shown = generator.understand(EventInput("the cup fell on the floor"), beliefs).representation()
    [check] = [check for check in shown.may_be if check.slot == "broken"]
    return check.likelihood


def test_a_plastic_cup_and_a_glass_cup_are_expected_to_behave_differently():
    chances = {m: chance_that_it_broke(maker(), kitchen(m)) for m in (None, "glass", "ceramic", "plastic")}
    assert chances == {None: 0.5, "glass": 0.85, "ceramic": 0.7, "plastic": 0.05}


def test_something_soft_to_land_on_helps():
    soft = maker().understand(EventInput("the cup fell on the floor"), kitchen("glass", hard=False)).representation()
    assert "broken" not in [check.slot for check in soft.may_be]
