"""What is attached to the frames: if needed, if unknown, if added, and if it does not fit.  No model is asked here, but a stand-in for one."""

import json

import pytest
from krrood.entity_query_language.factories import entity, variable

from kr_systems import Step
from kr_systems.knowledge_systems.frames import (
    NOT_KNOWN,
    Beliefs,
    FrameGenerator,
    Frames,
    KnowledgeBase,
    LanguageModel,
    Look,
    ModelDescriber,
    NoSuchName,
    Sighting,
    household,
    learn_library,
)
from kr_systems.knowledge_systems.frames.frame_classes.attached import Source, Trigger, attached_to
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item, Person, Vessel
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import DescriberError
from kr_systems.knowledge_systems.frames.frame_classes.values import DOES_NOT_APPLY, Mass, plain
from kr_systems.knowledge_systems.frames.knowledge.base import Origin
from kr_systems.knowledge_systems.frames.knowledge.completeness import Filling
from kr_systems.knowledge_systems.frames.knowledge.conflicts import DisputedFact
from kr_systems.knowledge_systems.frames.knowledge.trust import Trust
from kr_systems.knowledge_systems.frames.writing.slot_questions import ValueContract, ValueQuestion

SAMOVAR = {
    "parent": "Vessel",
    "why_here": "It heats water like a kettle, and stands on the table like a jug.",
    "between": None,
    "summary": "A metal urn in which water for tea is heated and kept hot.",
    "defaults": [],
    "serves": ["boiling water"],
    "parts": [],
    "traits": [],
}


IN_STEPS = {
    "FamilyContract__Samovar": {name: SAMOVAR[name] for name in ("parent", "why_here", "between", "summary")}
    | {"like": "Kettle", "difference": "is larger and has a tap"},
    "BuildContract__Samovar": {"usual": {slot: None for slot in ("location", "width", "height", "weight", "material", "length", "capacity")}},
    "ShapeContract__Samovar": {
        "usual": {
            "has_handle": {"value": True, "confidence": 0.8, "because": "", "others": []},
            "form": None,
            "open_at": {"value": "top", "confidence": 0.8, "because": "", "others": []},
        },
        "parts": [],
    },
}
"""The same, for whoever asks in short questions."""


def value(said, least=None, most=None, sure=0.7, others=None):
    ends = {} if least is None else {"least": least, "most": most}
    more = {} if others is None else {"others": others}
    return {"value": said, "confidence": sure, "because": "", **ends, **more}


class StandIn(LanguageModel):
    """Says what a test has written down for it, and remembers what it was asked."""

    name = "a stand-in"

    def __init__(self, **answers):
        self.answers = {title.replace("__", ": "): answer for title, answer in answers.items()}
        self.asked, self.prompts, self.schemas = [], {}, {}

    def answer(self, prompt, schema):
        if prompt.voice == 1:  # and not again only to see whether the answer stays the same
            self.asked.append(prompt.title)
        self.prompts[prompt.title], self.schemas[prompt.title] = prompt, schema
        for title, answer in self.answers.items():
            if title.replace(".", "_") == prompt.title.replace(".", "_"):
                return answer
        raise DescriberError(f"No answer to {prompt.title}.")


@pytest.fixture
def samovar():
    return StandIn(
        KindContract__Samovar=SAMOVAR,
        **IN_STEPS,
        ValueContract__Samovar_weight=value(4.0, 2.0, 7.0),
        ValueContract__Samovar_location=value("Countertop", others=[{"value": "Shelf", "confidence": 0.2}]),
        RolesContract__Samovar={
            "uses": [{"role": "Boiling.container", "confidence": 0.9, "because": "it heats water"}]
        },
    )


@pytest.fixture
def knowledge():
    knowledge = KnowledgeBase(describer=household())
    learn_library(knowledge)
    return knowledge


@pytest.fixture
def frames(knowledge):
    return Frames(knowledge)


# They are part of the frames -------------------------------------------------------------------------------


def test_what_is_attached_to_the_general_frame_holds_for_all_below_it(frames):
    assert {each.trigger for each in frames.frame("Cup").attached} == set(Trigger)
    assert {each.trigger for each in frames.frame("Pouring").attached} == {Trigger.IF_NEEDED, Trigger.IF_UNKNOWN}
    assert "if needed" in str(frames.frame("Cup").attached[0])


def test_the_cheapest_source_comes_first(frames):
    for frame in frames.stored:
        for each in frame.attached:
            assert list(each.sources) == [source for source in Source if source in each.sources]


def test_a_frame_can_have_something_of_its_own_instead(knowledge):
    assert attached_to(Person)[Trigger.IF_NEEDED].sources == (Source.KNOWN,)
    knowledge.describer = household(ModelDescriber(model=(model := StandIn())))
    assert knowledge.procedures.if_needed("Person", "weight") is None
    assert knowledge.procedures.if_added("Person") == () and not model.asked


# The switch ------------------------------------------------------------------------------------------------


def test_a_plain_query_asks_nobody(knowledge, samovar):
    knowledge.describer = household(ModelDescriber(model=samovar))
    frames = Frames(knowledge)
    with pytest.raises(NoSuchName):
        frames.frame("Samovar")
    thing = variable(Vessel, frames.stored)
    entity(thing).where(thing.weight < 0.1, thing.belongs_in("Fridge")).tolist()
    assert not samovar.asked


def test_what_was_asked_when_finding_out_is_recalled_the_next_time(frames, samovar):
    with frames.asking(samovar):
        asked = frames.find_out(thing="samovar", property_name="weight")
    again = frames.find_out(thing="Samovar", property_name="weight")
    assert (asked.value, asked.step, again.value, again.step) == (4.0, Step.ASKED, 4.0, Step.RECALLED)
    assert again.is_hypothesis


def test_what_does_a_samovar_usually_weigh(frames, samovar):
    with frames.asking(samovar) as asked:
        weight = frames.frame("Samovar").weight
    assert isinstance(weight, Mass) and (weight, weight.low, weight.high, weight.unit) == (4.0, 2.0, 7.0, "kg")
    assert "if unknown, Samovar: a new frame, Samovar < Vessel < Item < Entity (from a stand-in)" in str(asked)
    assert "if needed, Samovar.weight" in str(asked)


def test_a_query_asks_for_a_new_thing_in_short_questions(frames, samovar):
    with frames.asking(samovar):
        frames.frame("Samovar")
    assert "FamilyContract: Samovar" in samovar.asked and "KindContract: Samovar" not in samovar.asked


def test_what_was_found_is_kept_and_the_switch_is_off_again(frames, samovar):
    with frames.asking(samovar):
        assert frames.frame("samovar").weight == 4.0
    count = len(samovar.asked)
    assert frames.frame("Samovar").weight == 4.0 and Frames(frames.knowledge).frame("Samovar").weight == 4.0
    assert frames.frame("Samovar").capacity is NOT_KNOWN and frames.catalogue.asking is None
    assert len(samovar.asked) == count
    with frames.asking(samovar):
        assert frames.frame("Samovar").weight == 4.0
    assert len(samovar.asked) == count


def test_the_switch_is_off_after_an_error(frames, samovar):
    before = frames.knowledge.describer
    with pytest.raises(ZeroDivisionError), frames.asking(samovar):
        _ = 1 / 0
    assert frames.catalogue.asking is None and frames.knowledge.describer is before


def test_a_query_goes_on_with_what_was_found(frames, samovar):
    with frames.asking(samovar):
        frames.frame("Samovar")
        thing = variable(Vessel, frames.stored)
        heavy = entity(thing).where(thing == "Samovar", thing.weight > 3, thing.belongs_in("Countertop"))
        assert heavy.tolist() == [frames.frame("Samovar")]


def test_not_more_is_looked_for_than_allowed(frames):
    with frames.asking(model := StandIn(), most=3) as asked:
        thing = frames.things()
        entity(thing).where(thing.capacity != None, thing.capacity > 100).tolist()
    assert len(model.asked) <= 3 and asked.left_open and "not looked for any more" in str(asked)


def test_a_slip_in_the_spelling_or_another_word_makes_no_new_frame(frames, samovar):
    with frames.asking(samovar):
        assert frames.frame("Refrigerator") == "Fridge" and frames.frame("Refridgerator") == "Fridge"
        assert frames.frame("TunaCan") == "Can"
    assert not samovar.asked


def test_nobody_to_ask_is_no_error_but_a_name_without_a_frame_is(frames):
    with frames.asking() as asked:
        assert frames.frame("Fridge").capacity is NOT_KNOWN or frames.frame("Fridge").capacity
        with pytest.raises(NoSuchName):
            frames.frame("Zugzwang")
    assert "nobody can describe it" in str(asked)


def test_it_shows_why_a_model_gave_no_answer(frames):
    with frames.asking(StandIn()) as asked, pytest.raises(NoSuchName):
        frames.frame("Zugzwang")
    assert "I went on without an answer. No answer to FamilyContract: Zugzwang" in str(asked)


# If needed -------------------------------------------------------------------------------------------------


def lacking(knowledge, slot):
    """Something that has the slot, and nothing in it."""
    return next(
        kind.__name__
        for kind in knowledge.kinds
        if issubclass(kind, Item) and slot in (slots := knowledge.slots(kind)) and slots[slot].typical is None
    )


def test_the_question_is_made_from_the_slot(knowledge):
    def ask(frame, name):
        slot = knowledge.slots(knowledge.kind(frame)).get(name) or knowledge.slot_like(name, knowledge.kind(frame))
        question = ValueQuestion(knowledge=knowledge, frame=frame, slot=slot)
        schema = ValueContract().schema(question)
        return ValueContract().request(question), schema["properties"], schema["required"]

    request, answer, needed = ask("Cup", "weight")
    assert request == "What is the usual weight of a Cup, in kg?" and answer["value"]["anyOf"][0] == {"type": "number"}
    assert {"least", "most"} <= set(needed) and "kg" in answer["least"]["description"]
    request, answer, _ = ask("Cup", "material")
    assert {"ceramic", "glass", "steel"} <= set(answer["value"]["anyOf"][0]["enum"]) and "least" not in answer
    request, answer, _ = ask("Cup", "location")
    assert request == "Where do people usually keep a Cup?" and "Shelf" in answer["value"]["anyOf"][0]["enum"]
    request, answer, _ = ask("Cup", "has_handle")
    assert request == "Does this usually hold for a Cup: has handle?" and answer["value"]["anyOf"][0] == {
        "type": "boolean"
    }
    request, answer, _ = ask("Cup", "open_at")
    assert set(answer["value"]["anyOf"][0]["enum"]) >= {"top", "none"}


def test_what_is_known_is_never_asked_for(knowledge):
    knowledge.describer = household(
        ModelDescriber(model=(model := StandIn(ValueContract__Cup_weight=value(9.0, 8.0, 10.0))))
    )
    assert knowledge.procedures.if_needed("Cup", "weight").typical == 0.3 and not model.asked


def test_the_library_comes_before_the_model(knowledge):
    fresh = KnowledgeBase(describer=household(ModelDescriber(model=(model := StandIn()))))
    assert fresh.procedures.if_needed("Knife", "location").typical == "CutleryTray"
    assert fresh.procedures.if_unknown("Kettle").__name__ == "Kettle"
    assert fresh.procedures.if_unknown("Sweeping").__name__ == "Sweeping" and not model.asked


def test_what_was_found_is_the_word_of_a_model_and_provisional(frames, samovar):
    with frames.asking(samovar):
        _ = frames.frame("Samovar").weight
    knowledge = frames.knowledge
    claim = knowledge.claim("Samovar", "weight")
    assert claim.by == "a stand-in" and claim.trust is Trust.PLAUSIBLE
    assert knowledge.origin(knowledge.kind("Samovar")) is Origin.MODEL and knowledge.is_provisional("Samovar")
    slot = knowledge.slots(knowledge.kind("Samovar"))["weight"]
    assert slot.origin == "model" and slot.confidence <= knowledge.settings.trusting.at_most


def test_what_is_impossible_is_not_taken_over(frames, samovar):
    samovar.answers["ValueContract: Samovar_weight"] = value(-4.0, -7.0, -2.0)
    with frames.asking(samovar) as asked:
        assert frames.frame("Samovar").weight == frames.frame("Vessel").weight  # no better than before
    assert "Samovar.weight: nobody knows" in str(asked)
    samovar.answers["ValueContract: Samovar_weight"] = value("heavy")
    with frames.asking(samovar):
        assert frames.frame("Samovar").weight == frames.frame("Vessel").weight


def test_what_a_person_says_takes_its_place(frames, samovar):
    with frames.asking(samovar):
        _ = frames.frame("Samovar").weight
    frames.knowledge.settle(
        DisputedFact(kind="Samovar", slot="weight", context="", unit="kg", said=4.0, objection=""), 6.0
    )
    with frames.asking(samovar):
        frames.catalogue.asking.if_unknown("Samovar")
    assert Frames(frames.knowledge).frame("Samovar").weight == 6.0


def test_a_frame_gets_a_slot_that_only_others_had(knowledge):
    model = StandIn(ValueContract__Vase_keep_upright=value(True))
    assert "keep_upright" not in knowledge.slots(knowledge.kind("Vase"))
    frames = Frames(knowledge)
    assert frames.frame("Vase").keep_upright is NOT_KNOWN
    with frames.asking(model):
        assert frames.frame("Vase").keep_upright is True
    assert frames.frame("Vase").has_slot("keep_upright")
    assert knowledge.slots(knowledge.kind("Vase"))["keep_upright"].is_background


def test_what_is_so_at_the_moment_is_not_guessed(frames):
    with frames.asking(model := StandIn()):
        assert frames.frame("Cup").clean is NOT_KNOWN or frames.frame("Cup").clean is not None
        assert frames.frame("Cup").peeled is DOES_NOT_APPLY
    assert not any("clean" in title or "peeled" in title for title in model.asked)


def test_a_name_that_no_frame_has_is_still_an_error(frames, samovar):
    with frames.asking(samovar), pytest.raises(NoSuchName):
        _ = frames.frame("Cup").wieght
    assert not samovar.asked


# A property that no frame has -------------------------------------------------------------------------------


def attribute(holds, has_it, unit=None, verdict="a property of its own", same_as=None):
    return {"verdict": verdict, "same_as": same_as, "has_it": has_it, "holds": holds, "unit": unit}


@pytest.mark.parametrize(
    "name, described, said, expected",
    [
        ("insulated", attribute("true or not", "Vessel"), value(False), False),
        ("wall_thickness", attribute("a number", "Vessel", "cm"), value(4.0, 2.0, 6.0), 4.0),
        ("glaze", attribute("a word", "Vessel"), value("celadon", others=[]), "celadon"),
    ],
)
def test_a_new_property_of_any_type_is_described_and_then_filled(frames, tmp_path, name, described, said, expected):
    model = StandIn()
    model.answers = {f"AttributeContract: Cup.{name}": described, f"ValueContract: Cup.{name}": said}
    with pytest.raises(NoSuchName):
        getattr(frames.frame("Cup"), name)
    with frames.asking(model) as asked:
        found = getattr(frames.frame("Cup"), name)
    assert found == expected and type(plain(found)) is type(expected)
    assert model.asked == [f"AttributeContract: Cup.{name}", f"ValueContract: Cup.{name}"]
    assert "a new slot of Vessel" in str(asked)
    assert getattr(frames.frame("Cup"), name) == expected
    assert frames.frame("Mug").has_slot(name) and frames.frame("Bowl").has_slot(name)
    assert not frames.frame("Spoon").has_slot(name)
    assert frames.knowledge.claim("Cup", name).by == "a stand-in"
    frames.knowledge.save(tmp_path / "known.json")
    again = Frames(KnowledgeBase.load(tmp_path / "known.json", household()))
    assert getattr(again.frame("Cup"), name) == expected


def test_a_length_is_kept_in_the_unit_that_conditions_reckon_with(knowledge):
    model = StandIn(AttributeContract__Cup_wall_thickness=attribute("a number", "Vessel", "cm"))
    knowledge.describer = household(ModelDescriber(model=model))
    assert knowledge.procedures.if_no_frame_has("wall_thickness", "Cup").slot.unit == "mm"


def test_an_action_gets_a_new_property_as_well(frames):
    model = StandIn(
        AttributeContract__Pouring_noise_level=attribute("a word", "Action"),
        ValueContract__Pouring_noise_level=value("low", others=[]),
    )
    with frames.asking(model):
        assert frames.frame("Pouring").noise_level == "low"
    assert frames.frame("Cutting").has_slot("noise_level") and not frames.frame("Cup").has_slot("noise_level")


def test_a_query_over_all_things_goes_on_with_a_new_property(frames):
    model = StandIn(ValueContract__Cup_insulated=value(True), ValueContract__Glass_insulated=value(False))
    first = next(frame.name for frame in frames.stored if frame.is_a("Vessel"))
    model.answers[f"AttributeContract: {first}.insulated"] = attribute("true or not", "Vessel")
    with frames.asking(model, most=60):
        thing = variable(Vessel, frames.stored)
        found = entity(thing).where(thing.insulated == True).tolist()  # noqa: E712
    assert "Cup" in found and "Mug" in found and "Glass" not in found
    assert sum(title.startswith("AttributeContract") for title in model.asked) == 1


def test_another_word_for_a_slot_is_said_and_makes_no_slot(frames):
    same = attribute("a number", "Cup", verdict="another word for a slot", same_as="weight")
    model = StandIn(AttributeContract__Cup_heaviness=same)
    with frames.asking(model), pytest.raises(NoSuchName, match="That is weight"):
        _ = frames.frame("Cup").heaviness
    assert "heaviness" not in frames.catalogue.slots


def test_what_is_no_property_stays_an_error_and_is_asked_once(frames):
    model = StandIn(AttributeContract__Cup_zugzwang=attribute("a word", "Cup", verdict="nothing"))
    with frames.asking(model):
        for name in ("Cup", "Cup", "Vase"):
            with pytest.raises(NoSuchName):
                _ = frames.frame(name).zugzwang
    assert model.asked == ["AttributeContract: Cup.zugzwang"]


@pytest.mark.parametrize(
    "answer",
    [
        attribute("true or not", "Spaceship"),
        attribute("a number", "Vessel", "N"),
        attribute("a colour", "Vessel"),
        attribute("a number", "Vessel", verdict="another word for a slot"),
    ],
)
def test_a_bad_answer_makes_no_slot(frames, answer):
    with frames.asking(StandIn(AttributeContract__Cup_grip=answer)), pytest.raises(NoSuchName):
        _ = frames.frame("Cup").grip
    assert "grip" not in frames.knowledge.slots(frames.knowledge.kind("Cup"))


def test_nobody_is_asked_what_a_person_is_like(frames):
    with frames.asking(model := StandIn()), pytest.raises(NoSuchName):
        _ = frames.frame("Person").grumpiness
    assert not model.asked


# If unknown and if added -----------------------------------------------------------------------------------


def test_a_new_thing_is_linked_to_what_there_is(frames, samovar):
    with frames.asking(samovar) as asked:
        frames.frame("Samovar")
    made = frames.frame("Samovar")
    assert made.belongs_in("Countertop") and made.is_a("Vessel") and made.summary.startswith("A metal urn")
    assert frames.frame("Boiling").involves("Samovar", role="container")
    action = frames.actions()
    assert "Boiling" in entity(action).where(action.involves(made)).tolist()
    assert "Samovar as the container of Boiling" in str(asked)


def test_only_roles_that_it_can_play_are_offered(frames, samovar):
    with frames.asking(samovar):
        frames.frame("Samovar")
    schema = samovar.schemas["RolesContract: Samovar"]
    roles = schema["properties"]["uses"]["items"]["properties"]["role"]["enum"]
    assert "Boiling.container" in roles and not any(role.endswith(".robot") for role in roles)
    assert not any("substance" in role for role in roles)


def test_a_thing_that_no_action_takes_is_not_asked_about(knowledge):
    model = StandIn()
    assert ModelDescriber(model=model).tell_uses(knowledge, "Closure") == () and not model.asked


def test_what_was_described_in_a_hurry_is_linked_when_there_is_time(knowledge, samovar):
    knowledge.describer = household(ModelDescriber(model=samovar))
    knowledge.kind_or_new("Samovar", Item)
    assert not knowledge.learned_uses
    assert "Samovar: what it is used for in actions" in Filling(knowledge=knowledge).fill("Samovar")
    assert [use.action for use in knowledge.learned_uses] == ["Boiling"]


def test_a_thing_is_linked_while_an_instruction_is_worked_on(knowledge, samovar):
    knowledge.describer = household(ModelDescriber(model=samovar))
    FrameGenerator(knowledge=knowledge).understand("pick up the samovar")
    assert [(use.thing, use.action) for use in knowledge.learned_uses] == [("Samovar", "Boiling")]
    count = samovar.asked.count("RolesContract: Samovar")
    FrameGenerator(knowledge=knowledge).understand("pick up the samovar")
    assert count == samovar.asked.count("RolesContract: Samovar") == 1


def test_a_new_purpose_can_be_named(knowledge, samovar):
    samovar.answers["KindContract: Samovar"] = SAMOVAR | {"serves": ["Keeping  tea hot"]}
    knowledge.describer = household(ModelDescriber(model=samovar))
    assert knowledge.purposes(knowledge.procedures.if_unknown("Samovar")) == ("keeping tea hot",)


def test_links_are_saved(frames, samovar, tmp_path):
    with frames.asking(samovar):
        frames.frame("Samovar")
    for path in (tmp_path / "known.json", tmp_path / "known.db"):
        frames.knowledge.save(path)
        again = KnowledgeBase.load(path, household())
        assert again.learned_uses == frames.knowledge.learned_uses != []
        assert Frames(again).frame("Boiling").involves("Samovar")
    data = json.loads((tmp_path / "known.json").read_text())
    del data["learned_uses"]  # as it was before there were any
    (tmp_path / "old.json").write_text(json.dumps(data))
    assert KnowledgeBase.load(tmp_path / "old.json", household()).learned_uses == []


def test_links_go_along_if_the_frame_is_merged(frames, samovar):
    with frames.asking(samovar):
        frames.frame("Samovar")
    frames.knowledge.merge("Samovar", "Kettle")
    assert [use.thing for use in frames.knowledge.learned_uses] == ["Kettle"]


def test_an_action_gets_a_frame_as_well():
    knowledge = KnowledgeBase(describer=household(ModelDescriber(model=(model := StandIn()))))
    assert knowledge.procedures.if_unknown("Juggling") is None
    assert any(title.startswith("ActionContract") for title in model.asked)
    assert not any(title.startswith("KindContract") for title in model.asked)


# If it does not fit ----------------------------------------------------------------------------------------


MISFIT = {
    "verdict": "another kind of thing",
    "instead": "Bucket",
    "lacks": None,
    "holds": None,
    "unit": None,
    "because": "it is far too large",
}
LACKS = MISFIT | {"verdict": "the frame lacks a slot", "instead": None, "lacks": "insulated", "because": "double walls"}


def test_what_fits_is_no_misfit(knowledge):
    assert knowledge.procedures.if_it_does_not_fit("Cup", {"weight": 0.31, "has_handle": True}) is None


def test_the_frame_itself_says_what_to_try_first(knowledge):
    knowledge.describer = household(ModelDescriber(model=(model := StandIn())))
    assert knowledge.procedures.if_it_does_not_fit("Cup", {"has_handle": False}).instead == "Glass" and not model.asked


def test_a_model_names_another_frame_and_is_asked_once(knowledge):
    knowledge.describer = household(ModelDescriber(model=(model := StandIn(MisfitContract__Vase=MISFIT))))
    for _ in range(2):
        found = knowledge.procedures.if_it_does_not_fit("Vase", {"weight": 9.0})
        assert (found.instead, found.lacks) == ("Bucket", None)
    assert model.asked == ["MisfitContract: Vase"]


def test_an_answer_that_explains_nothing_is_refused(knowledge):
    model = StandIn(MisfitContract__Vase=MISFIT | {"instead": "Cup"})
    knowledge.describer = household(ModelDescriber(model=model))
    assert knowledge.procedures.if_it_does_not_fit("Vase", {"weight": 9.0}) is None
    assert len(model.asked) > 1 and not knowledge.learned_advice


def test_a_frame_that_said_too_little_gets_a_slot(knowledge):
    answer = LACKS | {"holds": "true or not"}
    knowledge.describer = household(ModelDescriber(model=StandIn(MisfitContract__Cup=answer)))
    before = knowledge.slots(knowledge.kind("Cup"))
    assert knowledge.procedures.if_it_does_not_fit("Cup", {"weight": 1.2}).lacks == "insulated"
    after = knowledge.slots(knowledge.kind("Cup"))
    assert after["insulated"].typical is None and after["weight"] == before["weight"]


def test_what_was_seen_and_has_no_slot_gets_the_one_that_others_have(knowledge):
    found = knowledge.procedures.if_it_does_not_fit("Vase", {"keep_upright": True})
    assert found.lacks == "keep_upright" and "keep_upright" in knowledge.slots(knowledge.kind("Vase"))


@pytest.mark.parametrize("holds, unit, kind", [("a number", "mm", float), ("a word", None, str), ("true or not", None, bool)])
def test_the_slot_that_was_lacking_can_hold_anything(knowledge, holds, unit, kind):
    answer = LACKS | {"lacks": "wall", "holds": holds, "unit": unit}
    knowledge.describer = household(ModelDescriber(model=StandIn(MisfitContract__Cup=answer)))
    assert knowledge.procedures.if_it_does_not_fit("Cup", {"weight": 1.2}).lacks == "wall"
    cup = knowledge.kind("Cup")
    assert knowledge.slots(cup)["wall"].unit == unit and knowledge.value_type(cup, "wall") is kind


def seen(knowledge, times=1, name="cup_1", **features):
    """What is said about a cup that looks like that."""
    generator = FrameGenerator(knowledge=knowledge)
    for _ in range(times):
        views = {"table": Look(things=[Sighting(name=name, category="Cup", features=features)])}
        beliefs = Beliefs(context="kitchen", surfaces={"table": "Table"}, robot_at="table", views=views)
        shown = generator.understand("pick up the cup", beliefs).representation()
        assert not shown.problem
    generator.learn()
    return " ".join(shown.remarks)


def test_a_property_that_is_seen_for_the_first_time_gets_a_slot(knowledge):
    model = StandIn(AttributeContract__Cup_stiffness=attribute("a number", "Item", "N/m"))
    knowledge.describer = household(ModelDescriber(model=model))
    assert "stiffness" not in seen(knowledge, times=2, stiffness=3.0)
    assert knowledge.slots(knowledge.kind("Cup"))["stiffness"].typical == 3.0
    assert model.schemas["AttributeContract: Cup.stiffness"]["properties"]["holds"]["enum"] == ["a number"]
    assert model.asked.count("AttributeContract: Cup.stiffness") == 1


def test_what_nobody_can_place_is_said(knowledge):
    assert "stiffness 3. No frame has a slot for that, so I ignore it." in seen(knowledge, stiffness=3.0)
    assert "stiffness" not in knowledge.slots(knowledge.kind("Cup"))
    knowledge.describer = household(ModelDescriber(model=(model := StandIn())))
    assert "Is that weight?" in seen(knowledge, wieght=0.3) and not any("wieght" in title for title in model.asked)


def test_a_cup_of_nine_kilos_makes_the_system_wonder(knowledge):
    knowledge.describer = household(ModelDescriber(model=(model := StandIn(MisfitContract__Cup=MISFIT))))
    before = knowledge.slots(knowledge.kind("Cup"))["weight"]
    said = seen(knowledge, times=2, weight=9.0)
    assert "cup_1 is an unusual Cup: its weight is 9 kg" in said and "It may be a Bucket instead" in said
    assert model.asked.count("MisfitContract: Cup") == 1
    assert knowledge.slots(knowledge.kind("Cup"))["weight"] == before


def test_one_odd_thing_does_not_change_what_is_usual_but_several_do(knowledge):
    before = knowledge.slots(knowledge.kind("Cup"))["weight"].typical
    assert "is an unusual Cup" in seen(knowledge, weight=9.0)
    assert knowledge.slots(knowledge.kind("Cup"))["weight"].typical == before
    seen(knowledge, times=3, weight=9.0)  # it is still the same cup
    assert knowledge.slots(knowledge.kind("Cup"), "kitchen")["weight"].typical == before
    seen(knowledge, name="cup_2", weight=9.0)
    assert knowledge.slots(knowledge.kind("Cup"), "kitchen")["weight"].typical > before


def test_what_is_only_a_little_heavier_makes_nobody_wonder(knowledge):
    knowledge.describer = household(ModelDescriber(model=(model := StandIn())))
    assert "unusual" not in seen(knowledge, weight=0.8) and "MisfitContract: Cup" not in model.asked


def test_a_ceramic_paper_cup_makes_the_system_ask():
    model = StandIn(MisfitContract__PaperCup=MISFIT | {"instead": "Cup", "because": "cups are of ceramic"})
    knowledge = KnowledgeBase(describer=household(ModelDescriber(model=model)))
    things = [Sighting(name="cup_1", category="PaperCup", features={"material": "ceramic"})]
    views = {"table": Look(things=things)}
    beliefs = Beliefs(context="kitchen", surfaces={"table": "Table"}, robot_at="table", views=views)
    shown = FrameGenerator(knowledge=knowledge).understand("pick up the cup", beliefs).representation()
    assert "MisfitContract: PaperCup" in model.asked
    assert any("cannot be a PaperCup" in remark and "take it for a Cup" in remark for remark in shown.remarks)
