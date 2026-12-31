"""Frames inside frames: things with parts of their own, such as the cap of a carton."""

import dataclasses
import json

import pytest

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    ExampleDescriber,
    FrameGenerator,
    InstructionInput,
    KnowledgeBase,
    Lookalike,
    WorldInput,
)
from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item
from kr_systems.knowledge_systems.frames.frame_classes.frame import Status
from kr_systems.knowledge_systems.frames.frame_classes.generated import GeneratedExpectation, RepairBy, Role
from kr_systems.knowledge_systems.frames.frame_classes.parts import Closure, PartOf, ScrewCap
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot
from kr_systems.knowledge_systems.frames.knowledge.base import Description, Origin
from kr_systems.knowledge_systems.frames.knowledge.checks import check_actions, check_kinds
from kr_systems.knowledge_systems.frames.knowledge.explaining import explain
from kr_systems.knowledge_systems.frames.knowledge.imagination import Imagination
from kr_systems.knowledge_systems.frames.language.contracts import LanguageModel
from kr_systems.knowledge_systems.frames.writing.describers import ModelDescriber

EXAMPLES = ExampleDescriber()


def knowing(describer=None):
    return KnowledgeBase(describer=describer or ExampleDescriber())


def carton(**more):
    features = {"width": 70, "height": 200, "has_handle": False}
    return {"name": "carton_1", "category": "MilkCarton", "features": features} | more


def table_with(*things):
    surfaces = {"table_1": "DiningTable", "sink_1": "Sink"}
    data = {"context": "flat 7", "surfaces": surfaces, "robot_at": "table_1", "views": {"table_1": {"things": things}}}
    return Beliefs.from_data(data)


def imagined(knowledge, kind="JamJar"):
    return Imagination(knowledge=knowledge, context="flat 7").thing(Designator(kind=kind), Item)


# The frames ----------------------------------------------------------------------------


def test_a_part_is_a_frame_in_a_slot_of_the_whole():
    knowledge = knowing()
    jar = imagined(knowledge)
    assert type(jar.cap) is ScrewCap and jar.cap.whole is jar
    assert str(jar.cap.designator) == "ScrewCap (of JamJar)"
    assert knowledge.parts(type(jar)) == {"cap": ScrewCap}  # inherited from Jar
    assert "cap = ScrewCap" in explain(knowledge, "JamJar", "flat 7")


def test_every_whole_has_a_part_of_its_own():
    imagination = Imagination(knowledge=knowing(), context="flat 7")
    one, other = (imagination.thing(Designator(kind="JamJar", tag=tag), Item) for tag in "12")
    assert one.cap is not other.cap


def test_a_shared_slot_is_the_same_in_both():
    knowledge = knowing()
    knowledge.action_or_new("Opening")
    jar = imagined(knowledge)
    jar.observe("open", False)
    assert jar.cap.open is False and jar.cap.beliefs["open"].status is Status.OBSERVED
    jar.cap.infer("open", True)
    assert jar.open is True and jar.beliefs["open"].status is Status.INFERRED


def test_what_is_seen_of_the_whole_reaches_the_part_although_only_the_part_has_the_slot():
    jar = {"name": "jam_1", "category": "JamJar", "features": {"width": 68, "height": 90}, "state": {"open": True}}
    plate = {"name": "plate_1", "category": "Plate", "state": {"used": True}}
    world = table_with(jar, plate)
    shown = FrameGenerator(knowledge=knowing()).understand(WorldInput(), world).representation().to_data()
    (cap,) = (frame for frame in shown["frames"] if frame["kind"] == "ScrewCap")
    (is_open,) = (slot for slot in cap["slots"] if slot["name"] == "open")
    assert is_open["value"] is True and is_open["status"] == "observed"


# Opening acts on the cap ---------------------------------------------------------------


def test_that_caps_are_shut_is_expected_of_other_things_as_well():
    known = FrameGenerator(knowledge=knowing())
    for _ in range(2):
        known.understand(InstructionInput("open the milk carton"), table_with(carton(state={"open": False})))
        known.learn()
    assert knowledge_of_open(known.knowledge, "ScrewCap") is False
    assert knowledge_of_open(known.knowledge, "JamJar") is False
    assert "that of its cap, a ScrewCap" in explain(known.knowledge, "JamJar", "flat 7")


def knowledge_of_open(knowledge, kind):
    return knowledge.slots(knowledge.kind_or_new(kind, Item), "flat 7")["open"].typical


# In and out ----------------------------------------------------------------------------


def test_a_part_is_shown_as_a_frame():
    beliefs = table_with(carton(state={"open": False}))
    shown = FrameGenerator(knowledge=knowing()).understand(InstructionInput("open the milk carton"), beliefs)
    picture = shown.representation()
    whole = picture.frame("MilkCarton")
    cap = picture.frame(whole.slot("cap").frame)
    assert (cap.role, cap.lineage) == ("part", ("ScrewCap", "Closure", "Part", "Entity"))
    assert cap.slot("open").value is False and cap.slot("open").status == "observed"
    opening = next(node for node in picture.frames if node.kind == "Opening")
    assert opening.slot("cap").frame == cap.id
    assert opening.changes == ("MilkCarton.open: false becomes true",)  # said once, not twice
    json.dumps(picture.to_data())


def test_a_supposed_part_turns_out_to_be_something_known():
    knowledge = knowing(Lookalike())
    knowledge.learn_action(EXAMPLES._actions[[a.name for a in EXAMPLES._actions].index("Opening")])
    knowledge.learn_kind(Description(name="Flask", parent="Vessel", summary="?", origin=Origin.BORROWED))
    imagination = Imagination(knowledge=knowledge, context="flat 7")
    flask = imagination.thing(Designator(kind="Flask"), Item)
    opening = imagination.make(knowledge.action("Opening"), robot=imagination.the("Robot", Item), target=flask)
    assert type(opening.cap) is Closure
    knowledge.learn_slot(
        knowledge.kind("Flask"), Slot(name="stopper", typical="ScrewCap", confidence=0.9, is_part=True)
    )
    imagination.recognise()
    assert opening.cap is flask.stopper and type(opening.cap) is ScrewCap


# Checks and questions ------------------------------------------------------------------


@pytest.mark.parametrize(
    "part, problem",
    [
        (PartOf(name="weight", kind="ScrewCap", confidence=0.5), "cannot be the name of a part"),
        (PartOf(name="cap", kind="Cup", confidence=0.5), "Cup is no kind of Part"),
        (PartOf(name="cap", kind="ScrewCap", confidence=5), "between 0 and 1"),
        (PartOf(name="cap", kind="screw cap", confidence=0.5), "not a CamelCase name"),
    ],
)
def test_wrong_parts_are_noticed(part, problem):
    bottle = Description(name="Flask", parent="Vessel", summary="", origin=Origin.MODEL, parts=(part,))
    assert problem in " ".join(check_kinds(knowing(), (bottle,), "Flask", Item))


@pytest.mark.parametrize(
    "change, problem",
    [
        ({"part_of": None}, "part_of has to say of what"),
        ({"part_of": "lid"}, "no other role lid"),
        ({"kind": "Cup"}, "no kind of Part"),
        ({"prepositions": ("by",)}, "no prepositions"),
    ],
)
def test_wrong_part_roles_are_noticed(change, problem):
    opening = next(action for action in EXAMPLES._actions if action.name == "Opening")
    target, cap = opening.roles
    assert cap == Role(name="cap", kind="Closure", prepositions=(), part_of="target")
    wrong = dataclasses.replace(opening, roles=(target, dataclasses.replace(cap, **change)))
    assert problem in " ".join(check_actions(knowing(), (wrong,)))


@pytest.mark.parametrize("target, is_right", [("cap", False), ("target", True)])
@pytest.mark.parametrize("is_known", [False, True])
def test_it_is_the_whole_that_is_opened_and_not_its_cap(target, is_right, is_known):
    """A real model had the cap opened, so nothing brought the robot to the carton."""
    knowledge = knowing()
    if is_known:
        knowledge.action_or_new("Opening")
    opening = next(action for action in EXAMPLES._actions if action.name == "Opening")
    first = GeneratedExpectation(
        condition="cap.open == True", sentence="it is open", otherwise=RepairBy(action="Opening", target=target)
    )
    sniffing = dataclasses.replace(opening, name="Sniffing", expectations=(first,), before=(), after=())
    problems = check_actions(knowledge, (sniffing,))
    assert problems == [] if is_right else "so target and not cap" in " ".join(problems)


def test_what_is_shared_is_said_of_the_whole():
    opening = next(action for action in EXAMPLES._actions if action.name == "Opening")
    aspect = dataclasses.replace(opening.after[0], slot="cap.open")
    wrong = dataclasses.replace(opening, before=(aspect,), after=(aspect,))
    assert "cap.open is the same as target.open" in " ".join(check_actions(knowing(), (wrong,)))


class Canned(LanguageModel):
    """Knows a bottle with a crown cap, which is a new sort of part."""

    def __init__(self):
        self.prompts = []

    def answer(self, prompt, schema):
        self.prompts.append(str(prompt))
        nothing = {"serves": [], "defaults": [], "parts": [], "traits": [], "between": None}
        if "new kind CrownCap" in str(prompt):
            return nothing | {"parent": "Closure", "summary": "A metal cap with teeth."}
        parts = [{"name": "cap", "kind": "CrownCap", "confidence": 0.95}]
        return nothing | {"parent": "Vessel", "summary": "A bottle of beer.", "parts": parts}


def test_a_model_can_describe_a_kind_with_a_new_sort_of_part():
    model = Canned()
    knowledge = knowing(ModelDescriber(model=model))
    bottle = knowledge.kind_or_new("BeerBottle", Item)
    assert [k.__name__ for k in knowledge.parts(bottle)["cap"].lineage()][:2] == ["CrownCap", "Closure"]
    assert "ScrewCap" in model.prompts[0] and knowledge.origin(knowledge.kind("CrownCap")) is Origin.MODEL
