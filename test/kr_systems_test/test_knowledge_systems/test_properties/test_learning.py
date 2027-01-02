"""What nobody has laid down is asked of a model, last of all, and what it says is checked.  All answers here are made up."""

import copy
import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from kr_systems import Trust, Unreadable
from krrood.entity_query_language.factories import entity, set_of, variable
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations import semantic_annotations as twin
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Color, Scale

from kr_systems.knowledge_systems.properties import (
    NOT_KNOWN,
    CanHarm,
    Claude,
    IsA,
    Mug,
    NoAnswer,
    NobodyThere,
    NoSuchName,
    Origin,
    PickingUp,
    Prepared,
    PropertyError,
    Thing,
    Vessel,
)
from kr_systems.knowledge_systems.properties.learning import AboutThing, ThingContract, thing_from
from kr_systems.knowledge_systems.properties.materials import materials
from kr_systems.knowledge_systems.properties.models import Question
from kr_systems.knowledge_systems.properties.property import Usual
from kr_systems.knowledge_systems.properties.digital_twin import Properties, SeenProperties


def number(name, typical, low, high, sure=0.8):
    return {"name": name, "typical": typical, "low": low, "high": high, "sure": sure}


def yes(name, value=True, sure=0.9):
    return {"name": name, "value": value, "sure": sure}


def words(**shares):
    return [{"word": word.replace("_", " "), "share": share} for word, share in shares.items()]


def thing(sort, quantities, truths=(), **lists):
    empty = {"colours": [], "materials": [], "forms": [], "openings": []}
    return {"found": "thing", "sort": sort, "quantities": quantities, "truths": list(truths), **empty, **lists}


NO_THING = {**thing("Item", []), "found": "no such thing"}
VASE = thing(
    "Vessel",
    [number("length", 120, 80, 180), number("width", 120, 80, 180), number("height", 260, 150, 400), number("empty_weight", 0.8, 0.3, 2),
     number("capacity", 1500, 500, 3000), number("opening_width", 70, 30, 120)],
    [yes("has_handle", False, 0.95), yes("flat_top", False)],
    colours=words(white=0.4, blue=0.15), materials=words(ceramic=0.5, glass=0.45), forms=words(cylinder=0.8), openings=words(top=1.0),
)  # fmt: skip
WHISK = thing(
    "Item",
    [number("length", 110, 90, 130), number("width", 70, 60, 80), number("height", 35, 20, 45), number("weight", 0.01, 0.005, 0.02)],
    [yes("flat_top", False), yes("flat_bottom"), yes("hollow", False)],
    colours=words(yellow=0.7), materials=words(silicone=0.9), forms=words(box=0.95),
)  # fmt: skip
SILICONE = {
    "found": "material", "quantities": [number("density", 0.03, 0.015, 0.1)], "colours": [], "finishes": words(matt=0.9),
    "truths": [yes("transparent", False), yes("hard", False), yes("brittle", False), yes("deformable"), yes("conductive", False),
               yes("absorbent")],
}  # fmt: skip
BAMBOO = {**SILICONE, "quantities": [number("density", 0.7, 0.5, 0.9)], "truths": [yes("brittle", False), yes("hard")]}


def changed(answer, **sizes):
    answer = copy.deepcopy(answer)
    for each in answer["quantities"]:
        if each["name"] in sizes:
            each["typical"], each["low"], each["high"] = sizes[each["name"]]
    return answer


def prepared(**more):
    return Prepared(
        answers={
            "thing SaltContainer": VASE,
            "thing Whisk": WHISK,
            "material silicone": SILICONE,
            "material bamboo": BAMBOO,
            **more,
        }
    )


def subjects(model):
    return [each.subject for each in model.asked]


@pytest.fixture
def world():
    world = World.create_with_root_body(root_body_name="root")
    for kind, name in (
        (twin.Mug, "mug"),
        (twin.SaltContainer, "vase_1"),
        (twin.SaltContainer, "vase_2"),
        (twin.Whisk, "whisk"),
    ):
        kind.create_with_new_body_in_world(name=name, world=world, scale=Scale(x=0.1, y=0.1, z=0.3))
    return world


@pytest.fixture
def at(world):
    return {str(each.name.name): each for each in world.semantic_annotations}


def add(world, annotation):
    with world.modify_world():
        world.add_semantic_annotation(semantic_annotation=annotation)


def test_only_what_can_be_seen_or_measured_is_asked_and_the_rest_follows():
    properties, model = Properties(), prepared()
    with properties.asking(model) as asked:
        vase = properties.of("salt container")
    assert subjects(model) == ["thing SaltContainer"] and asked.learned == ["SaltContainer"]
    assert not {"fragile", "graspable", "brittle"} & set(json.dumps(model.asked[0].form).split('"'))
    assert vase.details("width").origin == Origin.SUGGESTED and "prepared answers" in vase.why("width")
    assert vase.details("fragile").origin == Origin.DERIVED and vase.fragile is True and vase.fillable is True
    assert vase.details("fragile").said_by == "prepared answers", "it rests on what the model said"
    assert vase.tippable is True and vase.details("height").confidence == pytest.approx(Usual(confidence=0.8, said_by="prepared answers").reliance)
    assert properties.of("Mug").details("fragile").said_by is None


def test_nobody_is_asked_outside_of_it_or_about_what_is_known():
    properties, model = Properties(), prepared()
    with pytest.raises(NoSuchName):
        properties.of("SaltContainer")
    with properties.asking(model):
        for name in ("Mug", "milk carton", "Vessel", twin.DiningTable, twin.WineBottle, twin.Cup):
            properties.of(name)
        with pytest.raises(NoSuchName, match="Bottle"):
            properties.of("Botttle")
    assert not model.asked


def test_a_model_is_never_quite_sure():
    properties = Properties()
    with properties.asking(prepared()):
        assert properties.of("SaltContainer").details("has_handle").confidence == pytest.approx(Usual(confidence=0.9, said_by="prepared answers").reliance)


def test_a_material_that_nobody_knows_is_asked_about_as_well():
    properties, model = Properties(), prepared()
    with properties.asking(model):
        sponge = properties.of("Whisk")
    assert subjects(model) == ["thing Whisk", "material silicone"]
    assert sponge.crushable is True and sponge.absorbent is True and sponge.fragile is False
    assert sponge.details("crushable").said_by == "prepared answers"
    material = properties.materials()
    assert "silicone" in entity(material.word).tolist()
    assert Mug(name="mug", material="silicone").brittle is NOT_KNOWN, "it is only known to those properties"


def test_the_world_comes_first(world, at):
    for shape in at["vase_2"].root.visual.shapes:
        shape.color = Color.from_red_green_blue(red=0.8, green=0.1, blue=0.1)
    add(world, SeenProperties(name=PrefixedName(name="seen"), root=at["vase_2"].root, material="steel"))
    properties, model = Properties(), prepared()
    with properties.asking(model):
        first, second = properties.of(at["vase_1"]), properties.of(at["vase_2"])
    assert subjects(model) == ["thing SaltContainer"], "once for all of them"
    assert second.colour == "red" and second.fragile is False and first.colour == "white" and first.fragile is True
    assert first.height == 300 and first.details("height").origin == Origin.WORLD
    assert first.details("height").said_by is None and first.details("weight").said_by == "prepared answers"


def test_a_known_thing_of_an_unknown_material(world, at):
    add(world, SeenProperties(name=PrefixedName(name="seen"), root=at["mug"].root, material="bamboo"))
    properties, model = Properties(), prepared()
    assert properties.of(at["mug"]).fragile is NOT_KNOWN
    with properties.asking(model):
        mug = properties.of(at["mug"])
    assert subjects(model) == ["material bamboo"]
    assert mug.fragile is False and mug.details("fragile").said_by == "prepared answers"


def test_what_all_things_of_a_sort_are_like_is_a_guess_if_a_model_said_the_sort(world, at):
    properties = Properties()
    with properties.asking(prepared()):
        whisk = properties.of(at["whisk"])
    assert whisk.details("movable").trust is Trust.GUESSED and whisk.details("movable").said_by is None
    assert whisk.details("graspable").trust is Trust.GUESSED
    assert properties.of("Mug").details("movable").trust is Trust.WRITTEN


def test_in_queries(world, at):
    properties, model = Properties(), prepared()
    vase = variable(twin.SaltContainer, world.semantic_annotations)
    query = entity(vase).where(properties.of(vase).fragile == True)
    assert query.tolist() == [], "nothing is known of vases yet"
    with properties.asking(model):
        assert set(query.tolist()) == {at["vase_1"], at["vase_2"]}
    assert len(query.tolist()) == 2 and len(model.asked) == 1, "it is known from now on"

    vessel, anything = variable(Vessel, properties.stored), variable(Thing, properties.stored)
    assert "SaltContainer" in {each.name for each in entity(vessel).tolist()}
    assert [each.name for each in entity(anything).where(IsA(thing=anything, kind="SaltContainer")).tolist()] == [
        "SaltContainer"
    ]
    kind = variable(properties.kind("SaltContainer"), properties.stored)
    assert len(entity(kind).where(CanHarm(action=PickingUp, thing=kind)).tolist()) == 1
    assert set_of(vessel, anything).where(vessel.weight != None, anything.weight != None, vessel.weight < anything.weight).tolist()


def test_a_whole_world_at_once(world, at):
    properties, model = Properties(), prepared()
    assert {each.name for each in properties.in_world(world).stored if isinstance(each, Thing)} == {
        "mug",
        "vase_1",
        "vase_2",
        "whisk",
    }, "the whisk is no more than an item yet"
    with properties.asking(model):
        here = properties.in_world(world)
    assert {each.name for each in here.stored if isinstance(each, Thing)} == {"mug", "vase_1", "vase_2", "whisk"}
    assert subjects(model) == ["thing SaltContainer", "thing Whisk", "material silicone"]


def test_what_is_no_thing_is_not_asked_about(world, at):
    add(world, SeenProperties(name=PrefixedName(name="seen"), root=at["mug"].root, colour="white"))
    properties, model = Properties(), prepared()
    with properties.asking(model):
        for kind in (twin.Handle, twin.Door, twin.Human, twin.UnknownObject, twin.Room, SeenProperties):
            assert properties.of(kind) is NOT_KNOWN
    assert not model.asked


def test_what_the_world_calls_it_limits_what_it_can_be():
    properties, model = Properties(), prepared()
    with properties.asking(model) as asked:
        properties.of(twin.SaltContainer)
        properties.of(twin.Whisk)
    sorts = [each.form["properties"]["sort"]["enum"] for each in model.asked if each.subject.startswith("thing")]
    assert sorts == [["Vessel"], ["Item", "Vessel"]] and "for mixing" in model.asked[1].text and len(asked.calls) == 3


WRONG = [
    (changed(VASE, capacity=(9000, 8000, 10000)), "capacity"),
    (changed(VASE, empty_weight=(80, 30, 90)), "empty_weight"),
    (changed(VASE, empty_weight=(0.001, 0.0008, 0.002)), "empty_weight"),
    (changed(VASE, width=(200, 150, 250)), "width"),
    (changed(VASE, height=(260, 300, 400)), "height"),
    (changed(VASE, height=(0.26, 0.15, 0.4), length=(0.12, 0.08, 0.18)), "length"),
    (changed(VASE, opening_width=(300, 200, 400)), "opening_width"),
    ({**VASE, "colours": words(white=0.9, blue=0.9)}, "colour"),
    ({**VASE, "colours": words(clear=0.9), "materials": words(steel=0.9)}, "colour"),
    ({**VASE, "materials": words(**{"Some Kind Of 1": 0.9})}, "material"),
    ({**VASE, "truths": [yes("has_handle", sure=0.1)]}, "has_handle"),
    ({**VASE, "truths": [yes("flat_top"), yes("flat_top", False)]}, "flat_top"),
]


@pytest.mark.parametrize(("answer", "name"), WRONG, ids=[f"{number}-{name}" for number, (_, name) in enumerate(WRONG)])
def test_what_cannot_be_right_is_asked_again_and_then_left_out(answer, name):
    better, model = Properties(), prepared(**{"thing SaltContainer": [answer, VASE]})
    with better.asking(model) as asked:
        assert better.of("SaltContainer").details(name).is_known
    assert len(model.asked) == 2 and "cannot be right" in model.asked[1].text and not asked.problems
    worse, model = Properties(), prepared(**{"thing SaltContainer": answer})
    with worse.asking(model) as asked:
        vase = worse.of("SaltContainer")
    assert len(model.asked) == 2 and asked.problems["thing SaltContainer"]
    assert vase.details(name).origin != Origin.SUGGESTED
    assert vase.is_a("Vessel") and vase.layer("physical"), "the rest is kept"


def test_a_material_that_contradicts_itself():
    answer = {**SILICONE, "truths": [yes("brittle"), yes("deformable"), yes("absorbent")]}
    properties = Properties()
    with properties.asking(prepared(**{"material silicone": answer})):
        sponge = properties.of("Whisk")
    assert sponge.brittle is NOT_KNOWN and sponge.fragile is NOT_KNOWN and sponge.absorbent is True


def test_every_question_has_a_place_of_its_own_and_can_be_left_open():
    """This is the form that is asked for.  Files from before have lists, and can still be read."""
    asked_for = ThingContract().question(AboutThing(name="Vase")).form["properties"]["truths"]
    assert set(asked_for["required"]) == {
        "has_handle", "hollow", "flat_top", "flat_bottom", "transparent", "edible", "sharp",
    }  # fmt: skip
    truths = {name: {"answer": "neither", "sure": 0.5} for name in asked_for["required"]}
    truths |= {"has_handle": {"answer": "no", "sure": 0.8}, "flat_bottom": {"answer": "yes", "sure": 0.9}}
    properties = Properties()
    with properties.asking(prepared(**{"thing SaltContainer": {**VASE, "truths": truths}})) as asked:
        vase = properties.of("SaltContainer")
    assert not asked.problems and vase.has_handle is False and vase.details("flat_bottom").said_by
    assert vase.details("flat_top").said_by is None, "nothing was said of it"


def test_what_was_learned_is_kept(tmp_path):
    path = tmp_path / "learned" / "file.json"
    properties = Properties(learned=path)
    with properties.asking(prepared(**{"thing Xyzzy": NO_THING})):
        properties.of("SaltContainer")
        properties.of("Whisk")
        with pytest.raises(NoSuchName, match="no such thing"):
            properties.of("xyzzy")
    again, nobody = Properties(learned=path), Prepared(answers={})
    assert again.of("SaltContainer").fragile is True and again.of("Whisk").crushable is True
    assert again.of("SaltContainer").details("weight").said_by == "prepared answers"
    with again.asking(nobody), pytest.raises(NoSuchName, match="no such thing"):
        again.of("xyzzy")
    assert not nobody.asked, "not even about what is no thing"
    again.forget("salt container")
    for each in (again, Properties(learned=path)):
        with pytest.raises(NoSuchName):
            each.of("SaltContainer")
        assert each.of("Whisk").crushable is True
    with pytest.raises(NoSuchName):
        again.forget("Mug")
    path.write_text("{")
    with pytest.raises(PropertyError, match="damaged"):
        Properties(learned=path)


def test_answers_from_before_the_names_got_shorter():
    before = {"hard": "hard", "brittle": "brittle", "deformable": "gives_way", "absorbent": "soaks_up_water"}
    answer = {**SILICONE, "truths": [yes(name, name in ("deformable", "absorbent")) for name in before]}
    answer["truths"] = [{**each, "name": before[each["name"]]} for each in answer["truths"]]
    properties = Properties()
    with properties.asking(prepared(**{"material silicone": answer})):
        sponge = properties.of("Whisk")
    assert sponge.deformable is True and sponge.absorbent is True and sponge.crushable is True


def test_what_was_learned_without_the_digital_twin_gives_way_to_what_that_says():
    properties, cupboard = Properties(), {**VASE, "sort": "Furniture"}
    with properties.asking(Prepared(answers={"thing SaltContainer": cupboard})):
        assert properties.of("salt container").graspable is False
    assert properties.of(twin.SaltContainer).kind == "Vessel", "a container there is no furniture"
    model = prepared()
    with properties.asking(model):
        assert properties.of(twin.SaltContainer).fillable is True
    assert subjects(model) == ["thing SaltContainer"], "it was asked again, knowing that"
    assert properties.of("salt container").fillable is True and properties.of(twin.SaltContainer).kind == "SaltContainer"


def test_what_another_program_has_learned_meanwhile_is_not_asked_again(tmp_path):
    one, other, nobody = Properties(learned=tmp_path / "file"), Properties(learned=tmp_path / "file"), Prepared(answers={})
    with one.asking(prepared()):
        one.of("SaltContainer")
    with other.asking(prepared()):
        other.of("Whisk")  # that reads the file again
    with other.asking(nobody):
        assert other.of("SaltContainer").fragile is True
    assert not nobody.asked


def test_two_who_learn_into_the_same_file(tmp_path):
    one, other = Properties(learned=tmp_path / "file"), Properties(learned=tmp_path / "file")
    with one.asking(prepared()), other.asking(prepared()):
        one.of("SaltContainer")
        other.of("Whisk")
    both = Properties(learned=tmp_path / "file")
    assert both.of("SaltContainer").fragile is True and both.of("Whisk").crushable is True


def test_no_more_questions_than_allowed(world, at):
    properties, model = Properties(), prepared()
    with properties.asking(model, most=1) as asked:
        here = properties.in_world(world)
    assert len(model.asked) == 1 and "No more than 1" in asked.problems["thing Whisk"]
    assert {each.name for each in here.stored if isinstance(each, Thing)} == {"mug", "vase_1", "vase_2", "whisk"}


@pytest.mark.parametrize(
    "answer", [{}, [1], {"found": "thing"}, {**VASE, "quantities": [{"name": "height"}]}, {**VASE, "sort": "Mug"}]
)
def test_an_answer_in_another_form(at, answer):
    properties = Properties()
    model = Prepared(
        answers={"thing SaltContainer": [answer]} if isinstance(answer, list) else {"thing SaltContainer": answer}
    )
    with properties.asking(model) as asked:
        vase = properties.of(at["vase_1"])
        properties.of(at["vase_2"])
    assert vase.kind == "Vessel" and asked.problems["thing SaltContainer"] and len(model.asked) == 2


# Claude, without the network -----------------------------------------------------------------------


class Client:
    """Stands for the client of the SDK."""

    def __init__(self, reply):
        self.reply, self.asked = reply, []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.asked.append(request)
        if isinstance(self.reply, Exception):
            raise self.reply
        text, stop = self.reply
        content = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)]
        return SimpleNamespace(
            content=content, stop_reason=stop, usage=SimpleNamespace(input_tokens=5, output_tokens=7)
        )


QUESTION = Question(subject="thing SaltContainer", system="s", text="t", form={"type": "object"})
REQUEST = httpx2.Request("POST", "https://api.anthropic.com")


def refused(status):
    return anthropic.APIStatusError("no", response=httpx2.Response(status, request=REQUEST), body=None)


def test_what_is_sent_to_claude():
    client = Client((json.dumps(VASE), "end_turn"))
    answer, usage = Claude(client=client).answer(QUESTION)
    assert answer == VASE and (usage.read, usage.written) == (5, 7)
    assert client.asked[0]["model"] == "claude-haiku-5-5" and "fallbacks" not in client.asked[0]
    Claude(client=client, model="claude-sonnet-5-6").answer(QUESTION)
    assert client.asked[1]["fallbacks"] == "default"


@pytest.mark.parametrize(
    ("reply", "error"),
    [(("{", "end_turn"), Unreadable), (("", "refusal"), NoAnswer), (("{}", "max_tokens"), NoAnswer), (refused(400), NoAnswer),
     (refused(401), NobodyThere), (refused(529), NobodyThere), (anthropic.APIConnectionError(request=REQUEST), NobodyThere)],
)  # fmt: skip
def test_when_claude_does_not_answer(reply, error):
    with pytest.raises(NoAnswer) as raised:
        Claude(client=Client(reply)).answer(QUESTION)
    assert type(raised.value) is error


def test_when_nobody_is_there_the_usual_goes_on(world, at):
    client, properties = Client(refused(401)), Properties()
    with properties.asking(Claude(client=client)) as asked:
        here = properties.in_world(world)
    assert len(client.asked) == 1 and "401" in asked.problems["thing Whisk"]
    assert {each.kind for each in here.stored if isinstance(each, Thing)} == {"Mug", "Vessel", "Item"}


def test_files_from_before_the_sizes_were_renamed_can_still_be_read():
    before = [number("width", 200, 150, 250), number("depth", 70, 60, 80), number("weight", 0.1, 0.05, 0.2)]
    vessel, _ = thing_from("OldBox", {**VASE, "sort": "Vessel", "quantities": before}, "somebody", materials())
    assert (vessel.usual("length").value, vessel.usual("width").value) == (200, 70)
    assert vessel.usual("empty_weight").value == 0.1 and vessel.usual("weight").value is None
    alone, _ = thing_from("OldBox", {**VASE, "quantities": before[:1]}, "somebody", materials())
    assert alone.usual("width").value is alone.usual("length").value is None, "it could be either side"
