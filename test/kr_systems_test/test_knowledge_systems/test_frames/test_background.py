"""
What frames keep although nothing uses it yet, and what can be made of it later: conditions, questions, substitutes.
Also motions with more numbers, rooms and signs that a describer has to supply, the settings, and the log of calls.
"""

import dataclasses
import json

import pytest

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    Describer,
    EventInput,
    ExampleDescriber,
    FrameGenerator,
    Journal,
    KnowledgeBase,
    LanguageModel,
    Lookalike,
    ModelDescriber,
    Settings,
)
from kr_systems.knowledge_systems.frames.frame_classes.background import COMMON_SENSE, Trait
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import (
    DescriberError,
    FileError,
    UnknownFrameError,
    UnreachableError,
    UnreadableError,
)
from kr_systems.knowledge_systems.frames.frame_classes.expectations import Verdict
from kr_systems.knowledge_systems.frames.frame_classes.generated import ActionDescription, GeneratedExpectation, NewSlot
from kr_systems.knowledge_systems.frames.frame_classes.records import pack, unpack
from kr_systems.knowledge_systems.frames.frame_classes.scenes import SceneDescription, Storage, UsualSurface
from kr_systems.knowledge_systems.frames.knowledge.base import Default, Description, Origin
from kr_systems.knowledge_systems.frames.knowledge.checks import (
    check_actions,
    check_background,
    check_kinds,
    check_scene,
    check_traits,
    role_kinds,
)
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence, Source
from kr_systems.knowledge_systems.frames.knowledge.explaining import explain
from kr_systems.knowledge_systems.frames.knowledge.imagination import Imagination
from kr_systems.knowledge_systems.frames.knowledge.queries import find
from kr_systems.knowledge_systems.frames.knowledge.upkeep import Upkeep
from kr_systems.knowledge_systems.frames.language.models import summary
from kr_systems.knowledge_systems.frames.writing import questions

POUR = "pour the milk into the bowl"


def knowledge_with(*traits, of="Cup", describer=None):
    knowledge = KnowledgeBase(describer=describer or ExampleDescriber())
    knowledge.learn_background(of, traits, "handwritten")
    return knowledge


def trait(name, value, confidence=0.8, unit=None):
    return Trait(name=name, value=value, confidence=confidence, unit=unit)


def beliefs(**more):
    surfaces = {"table": "DiningTable", "sink": "Sink", "shelf": "Shelf"}
    return Beliefs.from_data({"context": "home", "robot_at": "table", "surfaces": surfaces, "views": {}} | more)


# Keeping it ----------------------------------------------------------------------------


def test_special_cases_inherit_background_and_can_differ():
    knowledge = knowledge_with(trait("material", "ceramic"), trait("fragile", True), of="Vessel")
    knowledge.learn_background("Glass", [trait("material", "glass")], "model")
    cup, glass = (knowledge.slots(knowledge.kind(name)) for name in ("Cup", "Glass"))
    assert (cup["material"].typical, glass["material"].typical) == ("ceramic", "glass")
    assert glass["fragile"].typical is True
    assert "Glass class, model: glass (0.80)" in explain(knowledge, "Glass", "home")


def test_background_is_shown_apart():
    knowledge = knowledge_with(trait("material", "ceramic"))
    text = explain(knowledge, "Cup", "home")
    assert (
        text.index("weight = ") < text.index("background, which nothing has to use") < text.index("material = ceramic")
    )
    assert text.count("material = ") == 1


def test_background_can_be_observed_and_corrected_like_everything_else():
    knowledge = knowledge_with(trait("fragile", True, 0.6))
    knowledge.record(Evidence(kind="Cup", slot="fragile", value=False, source=Source.PERSON, context=None))
    assert knowledge.slots(knowledge.kind("Cup"))["fragile"].typical is False


def test_an_event_a_room_and_a_situation_have_background_too():
    knowledge = knowledge_with(trait("noisy", True), of="Breaking")
    knowledge.learn_background("Kitchen", [trait("water_nearby", True)], "handwritten")
    maker = FrameGenerator(knowledge=knowledge)
    room = beliefs(room="Kitchen", views={"table": {"things": [{"name": "cup_1", "category": "Cup"}]}})
    shown = maker.understand(EventInput("the cup broke"), room).representation()
    assert shown.frame("Breaking").slot("noisy").use == "background"
    assert shown.of_role("scene")[0].slot("water_nearby").value is True
    assert not Upkeep(knowledge=knowledge).problems()


@pytest.mark.parametrize(
    "wrong, complaint",
    [
        ([trait("Fragile", True)], "snake_case"),
        ([trait("fragile", True), trait("fragile", False)], "given twice"),
        ([trait("fragile", True, 1.5)], "between 0 and 1"),
        ([trait("material", " ")], "needs a value"),
        ([trait("kind", "x")], "has something of that name"),
    ],
)
def test_what_is_wrong_with_background_is_said(wrong, complaint):
    assert any(complaint in problem for problem in check_traits(wrong, ()))


@pytest.mark.parametrize(
    "said, is_fine",
    [
        (trait("empty", "rarely"), False),
        (trait("capacity", 1.0, unit="l"), False),
        (trait("empty", False), False),  # or every carafe would be taken for full
        (trait("keeps_cool", True), True),
        (trait("usual_content", "water"), True),
        (trait("broken", "rarely"), False),
    ],
)
def test_background_cannot_mean_something_else_than_a_slot_that_an_event_needs(said, is_fine):
    """What an event or an action asks of a vessel is a matter of the moment, and not of what such vessels are like."""
    knowledge = KnowledgeBase(describer=ExampleDescriber())
    carafe = Description(name="Carafe", parent="Jug", summary="A tall vessel.", origin=Origin.MODEL, traits=(said,))
    assert "empty" not in knowledge.slots(knowledge.kind("Vessel"))
    assert (check_kinds(knowledge, (carafe,), "Carafe", Item) == []) is is_fine
    assert (check_background(knowledge, "Vessel", (said,)) == []) is is_fine


def test_litres_are_not_taken_for_millilitres():
    """A real model gave the capacity of a carafe in litres, and the other frames have millilitres."""
    said = Trait(name="capacity", value=1, confidence=0.6, unit="l", least=0.5, most=1.5)
    assert said == Trait(name="capacity", value=1000.0, confidence=0.6, unit="ml", least=500.0, most=1500.0)
    assert Trait(name="mass", value=250.0, confidence=0.6, unit="g").value == 0.25
    assert Trait(name="lasts", value=3.0, confidence=0.6, unit="days").unit == "days"


def test_an_action_has_to_be_in_the_same_units():
    pouring = ExampleDescriber().describe_action(KnowledgeBase(describer=ExampleDescriber()), "Pouring", None, None)
    general = pouring[0]
    amount = dataclasses.replace(general.parameters[0], name="amount", typical=0.2, unit="l", least=None, most=None)
    slots = (*general.new_slots, NewSlot(kind="Vessel", name="rest", yes_or_no=False, unit="l"))
    wrong = dataclasses.replace(general, parameters=(amount,), new_slots=slots)
    problems = " ".join(check_actions(KnowledgeBase(describer=ExampleDescriber()), (wrong,), wrong.name))
    assert "amount must be in ml, and not in l." in problems
    assert "New slot rest must be in ml, and not in l." in problems


def test_background_cannot_take_the_place_of_a_slot_that_is_used():
    knowledge = KnowledgeBase(describer=ExampleDescriber())
    assert "weight" in check_background(knowledge, "Cup", (trait("weight", 0.3),))[0]
    knowledge.learn_background("Cup", [trait("fragile", True)], "model")
    assert "another type" in check_background(knowledge, "Cup", (trait("fragile", "very"),))[0]
    chain = ExampleDescriber().describe(knowledge, "Fork", Item)
    assert check_kinds(knowledge, chain, "Fork", Item) == []


# Asking for more -------------------------------------------------------------------------


def test_a_handwritten_frame_can_be_enriched():
    maker = FrameGenerator(knowledge=KnowledgeBase(describer=ExampleDescriber()))
    before = maker.knowledge.slots(maker.knowledge.kind("Cup"))
    assert maker.enrich("Glass") == [], "that it breaks follows from what it is made of, and is not said here"
    assert "water_nearby" in maker.enrich("Kitchen") and maker.enrich("Kitchen") == []  # it is all known now
    after = maker.knowledge.slots(maker.knowledge.kind("Cup"))
    assert {name: after[name] for name in before} == before
    with pytest.raises(UnknownFrameError):
        maker.enrich("Unicorn")


# Using it for decisions --------------------------------------------------------------------


NOTHING = {name: () for name in ("roles", "parameters", "new_slots", "expectations", "steps", "before", "after")}


def pouring_hot(knowledge, condition="target.heat_resistant == True"):
    """A special case of pouring that reads background."""
    knowledge.action_or_new("Pouring")
    expectation = GeneratedExpectation(condition=condition, sentence="the target can take the heat")
    return ActionDescription(
        **NOTHING | {"expectations": (expectation,)},
        name="PouringHot",
        summary="Pouring something hot.",
        parent="Pouring",
    )


def test_a_condition_can_read_background():
    knowledge = knowledge_with(trait("heat_resistant", True), of="Cup")
    knowledge.learn_background("Glass", [trait("heat_resistant", False)], "handwritten")
    description = pouring_hot(knowledge)
    assert check_actions(knowledge, (description,)) == []  # Vessels in general have no such slot, but some do
    knowledge.learn_action(description)
    action = knowledge.action("PouringHot")
    imagination = Imagination(knowledge=knowledge, context="home")
    verdicts = {}
    for kind in ("Cup", "Glass", "Bowl"):
        roles = {"robot": "Robot", "substance": "Milk", "source": "Jug", "target": kind}
        made = imagination.make(
            action, **{r: imagination.the(name, role_kinds(action)[r]) for r, name in roles.items()}
        )
        hot = next(x for x in knowledge.expectations(action) if "heat" in str(x))
        verdicts[kind] = hot.check(made).verdict
    assert verdicts == {"Cup": Verdict.SATISFIED, "Glass": Verdict.VIOLATED, "Bowl": Verdict.UNKNOWN}
    assert "heat_resistant = true, read by PouringHot" in explain(knowledge, "Cup", "home")


def test_words_can_be_compared_but_are_no_values_by_themselves():
    knowledge = knowledge_with(trait("material", "ceramic"))
    assert check_actions(knowledge, (pouring_hot(knowledge, "target.material == 'ceramic'"),)) == []
    assert check_actions(knowledge, (pouring_hot(knowledge, "'ceramic'"),))
    assert check_actions(knowledge, (pouring_hot(knowledge, "target.smell == 'sweet'"),))


def test_questions_can_be_about_background():
    knowledge = KnowledgeBase(describer=ExampleDescriber())
    for name, takes_heat in (("Cup", True), ("Glass", False), ("Bowl", True)):
        knowledge.learn_background(name, [trait("heat_resistant", takes_heat)], "handwritten")
    assert find(knowledge, "Vessel where heat_resistant == True") == ["Cup", "Bowl"]
    assert find(knowledge, "Vessel where material == 'glass'") == ["Glass", "Jug"]


def test_a_substitute_that_agrees_on_background_comes_first():
    knowledge = KnowledgeBase(describer=Lookalike())
    for name, height in (("Mug", 95.0), ("Beaker", 80.0)):
        defaults = {"width": Default(value=80.0, confidence=0.6), "height": Default(value=height, confidence=0.6)}
        knowledge.learn_kind(
            Description(
                name=name,
                parent="Vessel",
                summary="",
                origin=Origin.HANDWRITTEN,
                defaults=defaults,
                serves=("drinking",),
            )
        )
    first, second, *_ = knowledge.substitutes("Cup")
    assert (first, second) == ("Mug", "Beaker")
    for name, value in (("Cup", True), (first, False), (second, True)):
        knowledge.learn_background(name, [trait("heat_resistant", value), trait("unbreakable", value)], "handwritten")
    assert knowledge.substitutes("Cup")[0] == second


def test_a_model_is_told_the_background_and_asked_for_it():
    knowledge = knowledge_with(trait("fragile", True))
    knowledge.learn_background("PickingUp", [trait("may_slip", True)], "handwritten")
    question = questions.ActionQuestion(knowledge=knowledge, name="Wiping", goal=None, instruction=None)
    prompt = questions.ActionContract().prompt(question)
    assert "; fragile = true (0.80)." in str(prompt) and "Background: may_slip" in str(prompt)
    describing = [
        c for c in vars(questions).values() if isinstance(c, type) and COMMON_SENSE in getattr(c, "rules", ())
    ]
    assert len(describing) == 9


# More numbers for motions -------------------------------------------------------------------


# Rooms -------------------------------------------------------------------------------------

LAUNDRY = {"washer": "WashingMachine", "board": "IroningBoard"}


@pytest.mark.parametrize("said", [{}, {"room": "LaundryRoom"}])
def test_an_unknown_sort_of_room_is_described_and_kept(said, tmp_path):
    maker = FrameGenerator(knowledge=KnowledgeBase(describer=ExampleDescriber()))
    room = beliefs(surfaces=LAUNDRY, robot_at="washer", **said)
    scene = maker.understand("bring the cup to the washing machine", room).representation().of_role("scene")[0]
    assert scene.kind == "LaundryRoom" and scene.slot("damp").value is True
    maker.knowledge.save(tmp_path / "learned.json")
    again = FrameGenerator(knowledge=KnowledgeBase.load(tmp_path / "learned.json", Lookalike()))
    shown = again.understand("bring the cup to the washing machine", beliefs(surfaces=LAUNDRY, robot_at="washer"))
    assert shown.representation().of_role("scene")[0].kind == "LaundryRoom"
    assert "LaundryRoom" in again.find("rooms") and not Upkeep(knowledge=again.knowledge).problems()


def test_nobody_is_asked_about_a_room_that_is_known_or_only_imagined():
    class Asked(Lookalike):
        rooms = 0

        def describe_scene(self, knowledge, name, surfaces):
            self.rooms += 1

    describer = Asked()
    FrameGenerator(knowledge=KnowledgeBase(describer=describer)).understand("bring the cup to the table", beliefs())
    assert describer.rooms == 0
    maker = FrameGenerator(knowledge=KnowledgeBase(describer=describer))
    shown = maker.understand("bring the cup to the washing machine", beliefs(surfaces=LAUNDRY, robot_at="washer"))
    assert describer.rooms == 1
    assert any("do not recognise this sort of room" in remark for remark in shown.representation().remarks)


def test_a_room_can_be_named_in_ordinary_words():
    maker = FrameGenerator(knowledge=KnowledgeBase(describer=Lookalike()))
    shown = maker.understand("bring the cup to the table", beliefs(room="living room")).representation()
    assert shown.of_role("scene")[0].kind == "LivingRoom"


def test_a_value_of_the_wrong_sort_is_ignored_and_said():
    odd = {"name": "cup_1", "category": "Cup", "state": {"weight": False, "used": True}}
    maker = FrameGenerator(knowledge=KnowledgeBase(describer=Lookalike()))
    shown = maker.recognise(beliefs(room="Kitchen", views={"table": {"things": [odd]}})).representation()
    assert "cup_1 is reported with weight false, which cannot be, so I ignore that." in shown.remarks


def test_what_is_wrong_with_a_room_is_said():
    knowledge = KnowledgeBase(describer=Lookalike())

    def problems(name="Garage", surfaces=(("WashingMachine", 0.9),), storage=(), asked=None, here=("WashingMachine",)):
        described = SceneDescription(
            name=name,
            summary="",
            surfaces=tuple(UsualSurface(kind=k, confidence=c) for k, c in surfaces),
            storage=tuple(Storage(kind=k, surface=s) for k, s in storage),
        )
        return " ".join(check_scene(knowledge, described, asked, here))

    assert problems() == ""
    assert "must be called Shed" in problems(asked="Shed")
    assert "exists already" in problems(name="Kitchen") and "exists already" in problems(name="Cup")
    assert "at least one" in problems(surfaces=())
    assert "not a surface" in problems(surfaces=(("Cup", 0.9), ("WashingMachine", 0.9)))
    assert "between 0 and 1" in problems(surfaces=(("WashingMachine", 9.0),))
    assert "not among the usual" in problems(storage=(("Cup", "Shelf"),))
    assert "have to be among" in problems(here=("Pond",))


# Signs --------------------------------------------------------------------------------------


def burning(knowledge):
    towel = {"name": "thing_1", "category": "Cup", "state": {"burning": True}}
    maker = FrameGenerator(knowledge=knowledge)
    maker.recognise(beliefs(room="Kitchen", views={"table": {"things": [towel]}})).representation()
    return maker


def test_signs_come_from_the_frames():
    knowledge = KnowledgeBase(describer=Lookalike())
    assert knowledge.signs() == ("used", "broken")
    burning(knowledge)
    assert knowledge.signs() == ("used", "broken")  # nobody knows what to make of it


def test_a_new_property_can_turn_out_to_be_a_sign():
    knowledge = KnowledgeBase(describer=ExampleDescriber())
    maker = burning(knowledge)
    assert knowledge.signs() == ("used", "broken", "burning")
    clues = [clue.sentence for clue in maker._mind.onlooker._survey.clues]
    assert "thing_1 is burning" in clues
    assert knowledge.new_slot("burning").kind == "Item"


# Settings ----------------------------------------------------------------------------------


def test_settings_come_from_a_file_that_gives_only_the_differences(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"stories": {"times": 5}, "recognising": {"normal": {"weight": 1}}}))
    settings = Settings.load(path)
    assert settings.stories.times == 5 and settings.recognising.normal == {"weight": 1.0}
    assert settings.learning == Settings().learning
    assert unpack(Settings, json.loads(json.dumps(pack(Settings())))) == Settings()


@pytest.mark.parametrize(
    "data, complaint",
    [
        ([], "object"),
        ({"stories": 3}, "no group"),
        ({"flying": {}}, "no group"),
        ({"stories": {"wings": 2}}, "is no setting"),
        ({"stories": {"times": "many"}}, "has to be a number"),
        ({"stories": {"times": 2.5}}, "whole number"),
        ({"recognising": {"normal": 3}}, "object with numbers"),
    ],
)
def test_a_wrong_setting_is_refused(tmp_path, data, complaint):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(data))
    with pytest.raises(FileError, match=complaint):
        Settings.load(path)


def test_settings_change_what_is_done():
    def confidence(**learning):
        settings = unpack(Settings, pack(Settings()) | {"learning": pack(Settings().learning) | learning})
        knowledge = KnowledgeBase(describer=Lookalike(), settings=settings)
        knowledge.record(Evidence(kind="Cup", slot="width", value=140.0, context="home"))
        return knowledge.slots(knowledge.kind("Cup"), "home")["width"].typical

    assert confidence(prior_weight=100.0) < confidence() < confidence(prior_weight=0.1)


# The log of calls ----------------------------------------------------------------------------


class Canned(LanguageModel):
    def __init__(self, *answers):
        self.answers = list(answers)

    def answer(self, prompt, schema):
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def test_every_call_is_written_down(tmp_path):
    good = {"traits": [pack(trait("fragile", True)), pack(trait("stackable", True))]}
    path = tmp_path / "logs" / "calls.jsonl"
    model = Journal(path=path, model=Canned(UnreadableError("no JSON"), {"traits": 3}, good, UnreachableError("gone")))
    describer = ModelDescriber(model=model)
    knowledge = KnowledgeBase(describer=describer)
    assert knowledge.enrich("Cup") == ["stackable"], "what follows from the material is left out"
    assert knowledge.slots(knowledge.kind("Cup"))["stackable"].origin == "model"
    with pytest.raises(DescriberError):
        describer.describe_background(knowledge, "Glass")
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(line["attempt"], bool(line["problems"])) for line in lines] == [
        (1, True),
        (2, True),
        (3, False),
        (1, True),
    ]
    assert lines[2]["subject"] == "what else is known of Cup" and lines[2]["answer"] == good
    assert "4 calls to the model (background 4), 2 of them asked again, 3 answers" in summary(path)


def test_a_log_that_cannot_be_written_or_read_is_said(tmp_path):
    with pytest.raises(FileError, match="cannot be written"):
        Journal(path=tmp_path, model=Canned())
    (tmp_path / "log").write_text("nonsense")
    with pytest.raises(FileError, match="damaged"):
        summary(tmp_path / "log")


def test_a_describer_need_not_know_about_any_of_this():
    class Silent(Describer):
        def describe(self, knowledge, name, parent, looks=None):
            return ()

    knowledge = KnowledgeBase(describer=Silent())
    assert knowledge.enrich("Cup") == [] and knowledge.new_scene("Garage", ()) is None


def test_one_slot_of_an_action_or_a_room_can_be_explained():
    knowledge = KnowledgeBase(describer=ExampleDescriber())
    knowledge.action_or_new("Pouring")
    knowledge.enrich("Kitchen")
    assert "amount = 200 ml\n    Transferring class, handwritten" in explain(knowledge, "Pouring.amount", "home")
    assert "water_nearby = true" in explain(knowledge, "Kitchen.water_nearby", "home")
    assert explain(knowledge, "Pouring.nothing", "home") == "There is no Pouring.nothing."


@pytest.mark.parametrize("unit", ["N", "Nm", "deg", "deg/s", "mm/s"])
def test_forces_angles_and_speeds_are_no_part_of_a_frame(unit):
    """How a body moves is up to whoever does it.  A frame has what is typical: sizes, weights, amounts and times."""
    knowledge = KnowledgeBase(describer=ExampleDescriber())
    assert "leave it out" in check_background(knowledge, "Cup", (trait("something", 5.0, unit=unit),))[0]
    general, _ = ExampleDescriber().describe_action(knowledge, "Pouring", None, None)
    amount = dataclasses.replace(general.parameters[0], unit=unit)
    wrong = dataclasses.replace(general, parameters=(amount,))
    assert "leave it out" in " ".join(check_actions(knowledge, (wrong,), wrong.name))


def test_the_written_frames_keep_to_that_as_well():
    from kr_systems.knowledge_systems.frames.frame_classes.units import OF_MOVING

    knowledge = KnowledgeBase(describer=ExampleDescriber())
    for name in ExampleDescriber().written_actions:
        knowledge.action_or_new(name)
    for name in ExampleDescriber().kind_names:
        knowledge.kind_or_new(name, Item)
    frames = [*knowledge.kinds, *(knowledge.action(name) for name in knowledge.learned_actions)]
    assert not {slot.unit for frame in frames for slot in knowledge.slots(frame).values()} & set(OF_MOVING)
