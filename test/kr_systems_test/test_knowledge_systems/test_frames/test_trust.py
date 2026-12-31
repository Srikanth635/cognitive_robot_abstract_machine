"""What a language model says is checked before anything rests on it, and how far it can be relied on is kept."""

import pytest
from .planted import FACTS, USABLE, Planted, believed, is_used, read_facts

from kr_systems.knowledge_systems.frames import KnowledgeBase, Lookalike, ModelDescriber
from kr_systems.knowledge_systems.frames.frame_classes.background import Trait
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item, Vessel
from kr_systems.knowledge_systems.frames.knowledge.base import Default, Description, Origin
from kr_systems.knowledge_systems.frames.knowledge.checks import check_kinds, check_traits
from kr_systems.knowledge_systems.frames.knowledge.conflicts import DisputedFact
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence
from kr_systems.knowledge_systems.frames.knowledge.examining import AgreesWithItself
from kr_systems.knowledge_systems.frames.knowledge.queries import find
from kr_systems.knowledge_systems.frames.knowledge.trust import Trust
from kr_systems.knowledge_systems.frames.language.contracts import LanguageModel


class Doubter(LanguageModel):
    """Answers the questions that check what was said before."""

    name = "model-1"

    def __init__(self, openly=None, most=None, times=None, rare=None):
        self.openly, self.most, self.times, self.rare = openly, most, times, rare or {}
        self.asked = []

    def answer(self, prompt, schema):
        request = prompt.sections["request"]
        self.asked.append(request)
        if "each of these statements" in request:
            return {slot: {"usual": "", "of_100": 95} | self.rare.get(slot, {}) for slot in schema["properties"]}
        if "Between which" in request:
            return {"least": self.most / 2, "most": self.most * 2}
        if "How many times" in request:
            return {"answer": self.times}
        return {"answer": self.openly}


def mug(origin=Origin.MODEL, because="", **values):
    defaults = {name: Default(value=value, confidence=0.95, because=because) for name, value in values.items()}
    return Description(name="Mug", parent="Vessel", summary="A big cup.", origin=origin, defaults=defaults)


def learned(description, model=None):
    describer = ModelDescriber(model=model, examines=True) if model else Lookalike()
    knowledge = KnowledgeBase(describer=describer)
    knowledge.learn_kind(description)
    return knowledge, knowledge.slots(knowledge.kind(description.name))


def test_a_plausible_fact_is_used_but_not_believed_as_firmly_as_the_model_does():
    knowledge, slots = learned(mug(width=85.0))
    assert slots["width"].typical == 85.0 and slots["width"].confidence == 0.6
    assert knowledge.trust(knowledge.kind("Mug"), "width") is Trust.PLAUSIBLE
    assert learned(mug(Origin.HANDWRITTEN, width=85.0))[1]["width"].confidence == 0.95


def test_what_is_far_from_its_relatives_is_not_used_without_a_reason():
    knowledge, slots = learned(mug(weight=8.0))
    assert knowledge.trust(knowledge.kind("Mug"), "weight") is Trust.PROPOSED
    assert slots["weight"].typical == 0.3  # that of its parent
    assert "its relatives have" in knowledge.claim("Mug", "weight").objection
    assert learned(mug(because="it is made of paper", weight=0.01))[1]["weight"].typical == 0.01


def test_what_can_do_harm_is_asked_for_three_times():
    model = Doubter(openly=0.35, most=0.4, times=1.2)
    knowledge, slots = learned(mug(weight=0.36), model)
    assert len(model.asked) == 4 and "0.36" not in " ".join(model.asked)
    assert slots["weight"].typical == 0.36
    assert knowledge.claim("Mug", "weight").passed == (
        "possible", "like its relatives", "like its material", "like its form", "in proportion",
        "the same when asked again", "not refuted",
    )  # fmt: skip
    assert knowledge.claim("Mug", "weight").by == "model-1"


def test_whoever_sticks_to_something_odd_may_be_right():
    knowledge, slots = learned(mug(weight=8.0), Doubter(openly=8.0, most=8.0, times=30.0))
    assert slots["weight"].typical == 8.0


def test_what_changes_when_asked_again_is_disputed_and_a_person_is_asked():
    knowledge, slots = learned(mug(weight=0.9), Doubter(openly=0.35, most=0.3, times=1.0))
    assert slots["weight"].typical == 0.3
    [question] = knowledge.conflicts
    assert isinstance(question, DisputedFact) and "asked again it was 0.35 kg" in question.question
    knowledge.settle(question, 0.4)
    assert knowledge.slots(knowledge.kind("Mug"))["weight"].typical == 0.4
    assert knowledge.trust(knowledge.kind("Mug"), "weight") is Trust.CONFIRMED and not knowledge.conflicts


def test_a_second_opinion_can_refute():
    rare = {"has_handle": {"usual": "with a handle", "of_100": 5}}
    knowledge, slots = learned(mug(has_handle=False, width=85.0), Doubter(rare=rare))
    assert slots["has_handle"].typical is None and slots["width"].typical == 85.0
    assert find(knowledge, "facts that are disputed") == ["Mug.has_handle"]
    assert find(knowledge, "facts by model-1") == ["Mug.has_handle", "Mug.width"]


def test_what_is_usual_need_not_be_so_for_most():
    rare = {name: {"of_100": 40} for name in ("has_handle", "width")}
    knowledge, slots = learned(mug(has_handle=False, width=85.0), Doubter(rare=rare))
    assert slots["width"].typical == 85.0  # three of ten are enough for a size, but not for a yes or no
    assert slots["has_handle"].typical is None
    assert "holds for 40 of 100" in knowledge.claim("Mug", "has_handle").objection


@pytest.mark.parametrize("seen, trust", [(86.0, Trust.CONFIRMED), (140.0, Trust.DISPUTED)])
def test_the_world_has_the_last_word(seen, trust):
    knowledge, _ = learned(mug(width=85.0))
    for number in range(3):
        knowledge.record(Evidence(kind="Mug", slot="width", value=seen, individual=f"mug {number}"))
    assert knowledge.trust(knowledge.kind("Mug"), "width") is trust


def test_nobody_doubts_what_a_person_wrote():
    knowledge = KnowledgeBase(describer=Lookalike())
    assert knowledge.trust(knowledge.kind("Cup"), "width") is None and not knowledge.claims


@pytest.mark.parametrize(
    "values, complaint",
    [
        ({"width": 9000.0}, "width cannot be 9000 mm"),
        ({"width": 80.0, "height": 90.0, "weight": 28.0}, "solid metal"),
        ({"width": 500.0, "height": 500.0, "weight": 0.001}, "more than"),
    ],
)
def test_what_is_impossible_goes_back_to_the_model(values, complaint):
    knowledge = KnowledgeBase(describer=Lookalike())
    assert complaint in " ".join(check_kinds(knowledge, (mug(**values),), "Mug", Item))


def test_a_width_is_how_wide_something_really_is():
    """And not how thick the rim is that a hand would take.  A model that says so is asked again."""
    knowledge = KnowledgeBase(describer=Lookalike())
    for name in ("Bowl", "Plate", "Jug", "Cup"):
        slots = knowledge.slots(knowledge.kind(name))
        assert slots["width"].typical >= 0.6 * slots["length"].typical
    besides = {"form": "bowl", "length": 160.0}
    claim = believed(Planted(kind="Dish", parent="Vessel", besides=besides, slot="width", value=10.0, is_true=False))
    assert claim.trust not in USABLE


def test_background_is_checked_too():
    assert "cannot be 9000 °C" in check_traits([Trait(name="heat", value=9000.0, confidence=1, unit="°C")], ())[0]
    knowledge = KnowledgeBase(describer=Lookalike())
    knowledge.learn_background("Cup", [Trait(name="fragile", value=True, confidence=0.9)], "model")
    assert knowledge.slots(knowledge.kind("Cup"))["fragile"].confidence == 0.6
    knowledge.learn_background("Cup", [Trait(name="fragile", value=True, confidence=0.9)], "handwritten")
    assert knowledge.slots(knowledge.kind("Cup"))["fragile"].confidence == 0.9


def test_claims_are_saved_and_follow_a_merged_frame(tmp_path):
    knowledge, _ = learned(mug(weight=8.0))
    knowledge.save(tmp_path / "store.json")
    again = KnowledgeBase.load(tmp_path / "store.json", Lookalike())
    assert again.claims == knowledge.claims
    assert again.trust(again.kind("Mug"), "weight") is Trust.PROPOSED
    again.merge("Mug", "Cup")
    assert issubclass(again.kind("Cup"), Vessel) and again.trust(again.kind("Cup"), "weight") is None


def test_planted_facts_are_mostly_caught():
    usable = {fact: believed(fact).trust in USABLE for fact in read_facts()}
    assert sum(fact.is_true for fact in usable) == 50 and len(usable) == 99
    assert sum(not used for fact, used in usable.items() if not fact.is_true) >= 37
    assert sum(not used for fact, used in usable.items() if fact.is_true) <= 2


def test_a_library_makes_the_checks_stricter():
    """Every fourth of the facts that nothing was adjusted for.  All of them are in ``planted.py``."""
    facts = list(read_facts(FACTS.with_name("planted_facts_second.json")))[::4]
    claims = {fact: believed(fact, has_library=True) for fact in facts}
    false = [fact for fact in facts if not fact.is_true]
    caught = [fact for fact in false if not is_used(claims[fact])]
    noticed = [fact for fact in false if is_used(claims[fact]) and claims[fact] and claims[fact].doubt]
    assert len(caught) >= 0.7 * len(false) and len(caught) + len(noticed) >= 0.8 * len(false)
    assert sum(not is_used(claims[fact]) for fact in facts if fact.is_true) <= 1


def test_a_model_that_spells_a_name_in_another_way_says_the_same():
    alike = AgreesWithItself(())._is_alike
    assert alike(None, "Floor", "floor") and alike(None, "SprayBottle", "spray bottle")
    assert not alike(None, "Floor", "door")
