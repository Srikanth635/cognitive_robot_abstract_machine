"""Everything in view as one system of frames, from the believed world alone, wherever that comes from."""

import dataclasses
import json
import random

import pytest
from .test_stability import Babbling, Dead

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    Component,
    ExampleDescriber,
    FrameGenerator,
    Frames,
    KnowledgeBase,
    Look,
    Lookalike,
    ModelDescriber,
    Sighting,
    Someone,
    household,
)
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import ContractError

CARTON = Sighting(
    name="carton_3",
    category="MilkCarton",
    features={"width": 70, "height": 195, "has_handle": False},
    state={"open": False, "empty": False},
)
CUPS = [Sighting(name=f"cup_{n}", category="Cup", features={"width": 80 + n, "height": 95}) for n in (1, 2)]
ROOM = Beliefs(
    context="flat 7",
    room="Kitchen",
    surfaces={"worktop": "Countertop", "table": "DiningTable", "shelf_left": "Shelf", "shelf_right": "Shelf"},
    robot_at="worktop",
    views={
        "worktop": Look(things=[CARTON, Sighting(name="bowl_1", category="Bowl", state={"empty": True})]),
        "shelf_left": Look(things=CUPS),
        "table": Look(things=[Sighting(name="spoon_1", category="Spoon")], surface_state={"clean": False}),
    },
    people=[Someone(name="person 1", at="table")],
)


def network(beliefs=ROOM, text=None, knowledge=None, describer=None):
    knowledge = knowledge or KnowledgeBase(describer=describer or ExampleDescriber())
    generator = FrameGenerator(knowledge=knowledge)
    return (generator.understand(text, beliefs) if text else generator.recognise(beliefs)).network()


def of(picture, entity):
    return next(node for node in picture.frames if node.grounding and node.grounding.entity == entity)


def data(picture):
    return json.dumps(picture.to_data(), sort_keys=True)


# What is in it ---------------------------------------------------------------------------


def test_every_individual_has_a_frame_of_its_own():
    picture = network()
    for name in ("carton_3", "bowl_1", "cup_1", "cup_2", "spoon_1", "worktop", "table", "shelf_left", "shelf_right"):
        assert of(picture, name)
    one, other = of(picture, "cup_1"), of(picture, "cup_2")
    assert (one.kind, other.kind) == ("Cup", "Cup") and one.id != other.id
    assert (one.slot("width").value, other.slot("width").value) == (81, 82)
    assert picture.of_role("person") and picture.of_role("robot")


def test_a_frame_has_what_was_seen_and_what_is_usual():
    carton = of(network(), "carton_3")
    assert (carton.slot("height").value, carton.slot("height").status) == (195, "observed")
    assert (carton.slot("empty").value, carton.slot("empty").status) == (False, "observed")
    weight, material = carton.slot("weight"), carton.slot("material")
    assert weight.status == "default" and 0 < weight.confidence < 1
    assert material.status == "default" and material.others  # what else it might be
    assert {slot.aspect for slot in carton.slots} >= {"shape", "appearance"}
    assert carton.lineage == ("MilkCarton", "Carton", "StorageVessel", "Vessel", "Item", "Entity")
    assert carton.to_find_out == ()


def test_all_frames_hang_together():
    picture = network()
    links = {(link.start, link.relation, link.end) for link in picture.links}
    ids = {node.id for node in picture.frames}
    assert all(start in ids and end in ids for start, _, end in links)
    assert ids <= {end for _, _, end in links} | {start for start, _, _ in links}
    carton, cap = of(picture, "carton_3"), picture.of_role("part")[0]
    assert ("Kitchen", "carton_3", carton.id) in links and (carton.id, "location", "Countertop") in links
    assert (carton.id, "cap", cap.id) in links and cap.kind == "ScrewCap"


def test_a_possible_action_is_a_frame_as_well():
    picture = network(text="set the table for 2 for breakfast")
    placing = picture.frame("any Placing")
    assert placing.role == "possible action" and placing.lineage == ("Placing", "Action")
    assert (placing.slot("target").value, placing.slot("target").status) == ("Item", "open") and placing.changes
    assert {x.verdict for x in placing.expectations} == {"open"}
    assert ("any Placing", "takes", "any PickingUp") in {(x.start, x.relation, x.end) for x in picture.links}


def test_an_instruction_adds_to_it_and_nothing_is_shown_twice():
    picture = network(text="pour the milk into the bowl")
    entities = [node.grounding.entity for node in picture.frames if node.grounding and node.grounding.entity]
    assert len(entities) == len(set(entities)) and {"carton_3", "bowl_1", "cup_1", "cup_2"} <= set(entities)
    assert picture.of_role("action") and picture.goals
    alone = FrameGenerator(knowledge=KnowledgeBase(describer=ExampleDescriber()))
    plain = alone.understand("pour the milk into the bowl", ROOM).representation()
    assert plain.goals == picture.goals and len(plain.frames) < len(picture.frames)


def test_looking_changes_nothing():
    generator = FrameGenerator(knowledge=KnowledgeBase(describer=ExampleDescriber()))
    understanding = generator.recognise(ROOM)
    assert data(understanding.network()) == data(understanding.network()) or understanding.network().new
    before = data(understanding.network())
    understanding.representation()
    assert data(understanding.network()) == before


# Frames for what nobody has described yet ------------------------------------------------


def test_a_thing_that_nobody_knows_gets_a_frame_too():
    seen = Sighting(name="thing_9", category="Zester", features={"width": 30, "height": 20})
    room = dataclasses.replace(ROOM, views={"worktop": Look(things=[seen, dataclasses.replace(seen, name="thing_10")])})
    picture = network(room, describer=Lookalike())
    zester = of(picture, "thing_9")
    assert zester.kind == "Zester" and zester.is_provisional and "Item" in zester.lineage
    assert zester.slot("width").value == 30


@pytest.mark.parametrize("model", [Dead(), Babbling(random.Random(3))])
def test_without_a_usable_answer_there_is_still_a_network(model):
    picture = network(describer=ModelDescriber(model=model))
    assert of(picture, "carton_3").slot("height").value == 195 and of(picture, "cup_2")


# Any world will do -----------------------------------------------------------------------


def test_the_order_in_which_things_are_listed_makes_no_difference():
    turned = dataclasses.replace(
        ROOM,
        surfaces=dict(reversed(ROOM.surfaces.items())),
        views={at: dataclasses.replace(v, things=v.things[::-1]) for at, v in reversed(ROOM.views.items())},
    )

    def frames(picture):
        sorted_slots = (
            dataclasses.replace(node, slots=tuple(sorted(node.slots, key=lambda s: s.name))) for node in picture.frames
        )
        return {node.id: node for node in sorted_slots}

    assert frames(network(turned)) == frames(network())


@pytest.mark.parametrize("spelling", ["MilkCarton", "milk_carton", "milk carton", "Milk-Carton", "MILK_CARTON"])
def test_a_name_may_be_spelled_in_any_way(spelling):
    carton = dataclasses.replace(CARTON, category=spelling)
    room = dataclasses.replace(ROOM, views={**ROOM.views, "worktop": Look(things=[carton])})
    assert of(network(room), "carton_3").kind == "MilkCarton"
    assert dataclasses.replace(ROOM, surfaces={"w": "work_top", "s": "WorkTop"}).surfaces == {
        "w": "WorkTop",
        "s": "WorkTop",
    }


# Without an instruction ------------------------------------------------------------------

FURNISHED = dataclasses.replace(
    ROOM,
    components={
        "cabinet": Component(kind="Cabinet"),
        "door": Component(kind="Door", part_of="cabinet", state={"open": True}),
        "knob": Component(kind="Handle", part_of="door"),
        "wall": Component(kind="Wall"),
    },
    inside={"shelf_left": "cabinet"},
)


def everything(beliefs=FURNISHED, knowledge=None):
    knowledge = knowledge or KnowledgeBase(describer=household())
    return FrameGenerator(knowledge=knowledge).recognise(beliefs).representation()


def test_without_an_instruction_everything_has_its_frame():
    picture = everything()
    names = {node.grounding.entity for node in picture.frames if node.grounding}
    assert names >= {"carton_3", "bowl_1", "cup_1", "cup_2", "spoon_1", *ROOM.surfaces, *FURNISHED.components}
    assert picture.problem is None and not picture.loose_ends()


def test_parts_and_wholes_refer_to_each_other():
    picture = everything()
    cabinet, door, knob = (of(picture, name) for name in ("cabinet", "door", "knob"))
    assert door.slot("part_of").frame == cabinet.id == of(picture, "shelf_left").slot("part_of").frame
    assert (cabinet.slot("door").frame, cabinet.slot("shelf").frame) == (door.id, of(picture, "shelf_left").id)
    assert door.slot("handle").frame == knob.id and knob.role == "part"
    assert (door.slot("open").value, door.slot("open").status) == (True, "observed")
    assert not {slot.name for slot in knob.slots} & {"location", "held", "clear"}


def test_a_frame_says_what_such_things_are_used_for():
    cup = of(everything(knowledge=Frames().knowledge), "cup_1")
    assert "drinking" in cup.good_for
    uses = {(use.action, use.role): use.confidence for use in cup.used_in}
    assert uses["Brewing", "container"] > 0 and uses["Pouring", "target"] is None
    assert not {action for action, _ in uses} & {"PickingUp", "Placing"}  # that can be done with everything


def test_an_answer_and_a_query_agree_on_what_is_used():
    frames = Frames()
    answer = frames.in_answer(FrameGenerator(knowledge=frames.knowledge).recognise(FURNISHED).representation())
    actions = [each for each in frames.stored if each.sort == "action" and not each.is_general]
    for shown in answer.stored:
        if shown.node.role in ("thing", "surface", "part") and shown.known:
            uses = shown.node.used_in
            assert {use.action for use in uses} == {str(a) for a in actions if shown.could_be_used_in(a)}
            assert {u.action for u in uses if u.confidence is not None} == {
                str(a) for a in actions if shown.is_used_in(a)
            }


def test_a_robot_is_only_shown_if_there_is_one():
    empty = dataclasses.replace(FURNISHED, robot_at=None)
    assert not everything(empty).of_role("robot")
    (robot,) = everything(dataclasses.replace(empty, robot="pr2")).of_role("robot")
    assert robot.grounding.entity == "pr2" and robot.slot("location").status == "unknown"


def test_a_component_has_to_belong_to_something_that_is_there():
    with pytest.raises(ContractError):
        dataclasses.replace(ROOM, components={"door": Component(kind="Door", part_of="nothing")})
    with pytest.raises(ContractError):
        dataclasses.replace(ROOM, components={"table": Component(kind="Table")})
