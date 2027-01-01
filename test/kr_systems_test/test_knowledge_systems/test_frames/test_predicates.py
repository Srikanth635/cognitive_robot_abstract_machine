"""Every slot of a frame can be asked for in the same form as CRAM's own predicates, side by side with them and with those of the property system."""

import importlib
import os
import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest
import semantic_digital_twin.reasoning
import semantic_digital_twin.robots
import semantic_digital_twin.semantic_annotations
from krrood.entity_query_language import factories, predicate
from krrood.entity_query_language.factories import and_, entity, not_, or_, set_of, variable
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.semantic_annotations import semantic_annotations as twin
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.world_description.geometry import Color
from .small_worlds import world_with

import kr_systems
from kr_systems.knowledge_systems.frames import digital_twin
from kr_systems.knowledge_systems.frames import IsA, KnownAction, KnownFrame, NoSuchName
from kr_systems.knowledge_systems.frames.asking import predicates
from kr_systems.knowledge_systems.frames.asking.in_use import _in_use
from kr_systems.knowledge_systems.frames.digital_twin import (
    BelongsIn,
    Causes,
    ChanceOf,
    CouldBeUsedIn,
    Frames,
    HouseholdState,
    IsAKindOf,
    IsSingleUse,
    LeavesSurfaceWet,
    LocationOf,
    OriginOf,
    SlotValueOf,
    ToolOf,
    WashingCareOf,
    frames_in_use,
    use_frames,
)


@pytest.fixture(scope="module")
def frames():
    return Frames()


@pytest.fixture(autouse=True)
def these_are_used(frames):
    use_frames(frames)
    yield
    use_frames(None)


@pytest.fixture(scope="module")
def world():
    mug = (0.09, 0.08, 0.1)
    return world_with(
        (twin.Table, "table", 0.0, 0.70, (1.2, 0.8, 0.04)), (twin.Mug, "mug", 0.0, 0.77, mug),
        (twin.Apple, "apple", 0.3, 0.755, (0.07, 0.07, 0.07)), (twin.Mug, "mug on the floor", 3.0, 0.05, mug),
    )  # fmt: skip


@pytest.fixture
def item(world):
    return variable(HasRootBody, world.semantic_annotations)


@pytest.fixture
def table(world):
    return variable(twin.Table, world.semantic_annotations)


ALONE = """
import sys
sys.modules["kr_systems.knowledge_systems.properties"] = None  # as if they were not installed
from krrood.entity_query_language.factories import entity, variable
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.semantic_annotations import Mug
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale
from kr_systems.knowledge_systems.frames.digital_twin import HouseholdState, frames_in_use

world = World.create_with_root_body(root_body_name="root")
for name in ("steel", "plain"):
    Mug.create_with_new_body_in_world(name=name, world=world, scale=Scale(x=0.09, y=0.08, z=0.1))
steel = next(each for each in world.semantic_annotations if each.name.name == "steel")
with world.modify_world():
    world.add_semantic_annotation(semantic_annotation=HouseholdState(name=PrefixedName(name="seen"), root=steel.root, material="steel"))
frames, mug = frames_in_use(), variable(Mug, world.semantic_annotations)
for material in ("steel", "ceramic"):
    names = [each.name.name for each in entity(mug).where(frames.frame(mug).material == material).tolist()]
    assert names == [{"steel": "steel", "ceramic": "plain"}[material]], names
    print(material)
"""
"""The frames in a Python of their own."""


def found(variable_, *conditions):
    return {each.name.name for each in entity(variable_).where(*conditions).tolist()}


def test_next_to_a_predicate_of_cram(item, table, frames):
    on_it = SupportedBy(supported=item.root, supporting=table.root)
    assert found(item, on_it, frames.frame(item).material == "ceramic") == {"mug"}
    assert found(item, on_it, frames.frame(item).weight < 0.5) == {"mug", "apple"}
    assert found(item, on_it, not_(BelongsIn(thing=item, place=table))) == {"mug", "apple"}
    assert found(item, or_(IsAKindOf(frame=item, kind="Fruit"), and_(not_(on_it), frames.frame(item).has_handle == True))) == {
        "apple",
        "mug on the floor",
    }


def test_the_other_predicates_take_what_is_in_a_world_too(item, frames):
    action = variable(KnownAction, frames.stored)
    pairs = set_of(action, item).where(CouldBeUsedIn(thing=item, action=action), IsA(frame=action, kind="Pouring"))
    assert {"mug", "mug on the floor"} == {pair[item].name.name for pair in pairs.tolist()}
    emptied = Causes(frame=action, state="empty", value=False, of=item)
    assert "Pouring" in {each.name for each in entity(action).where(emptied).tolist()}


def test_the_same_as_the_other_form_for_every_slot_and_frame(frames):
    for name, each in predicates.PREDICATES.items():
        for frame in frames.stored:
            usual, asked = frame.usual(name).value, each(**{each.about: frame})
            said = asked.said if issubclass(each, predicates.YesOrNo) else asked()
            assert said is usual or said == usual, f"{frame}.{name}"


def test_the_same_in_a_query(item, frames):
    for this_form, other_form in (
        (SlotValueOf(frame=item, slot="material") != None, frames.frame(item).material != None),  # noqa: E711
        (SlotValueOf(frame=item, slot="has_handle") == True, frames.frame(item).has_handle == True),  # noqa: E712
        (SlotValueOf(frame=item, slot="has_handle") == None, frames.frame(item).has_handle == None),  # noqa: E711
        (SlotValueOf(frame=item, slot="material") == "ceramic", frames.frame(item).material == "ceramic"),
        (BelongsIn(thing=item, place="Shelf"), BelongsIn(thing=frames.frame(item), place="Shelf")),
    ):
        assert found(item, this_form) == found(item, other_form) != set()


@pytest.fixture
def seen_world():
    """Somebody has looked at these: one mug is of steel, one has lost its handle, and one is red and stands on the other table."""
    mug, table = (0.09, 0.08, 0.1), (1.2, 0.8, 0.04)
    world = world_with(
        (twin.Table, "table", 0.0, 0.70, table), (twin.Table, "other table", 4.0, 0.70, table), (twin.Mug, "steel", 0.0, 0.77, mug),
        (twin.Mug, "without", 0.3, 0.77, mug), (twin.Mug, "red", 4.0, 0.77, mug),
    )  # fmt: skip
    named = {each.name.name: each for each in world.semantic_annotations}
    with world.modify_world():
        for name, seen in (("steel", {"material": "steel"}), ("without", {"has_handle": False, "clean": False})):
            world.add_semantic_annotation(semantic_annotation=HouseholdState(name=PrefixedName(name=f"seen {name}"), root=named[name].root, **seen))
    named["red"].root.visual.shapes[0].color = Color(hue=0.0, saturation=1.0, value=1.0)
    return world


def test_what_the_world_says_counts_before_what_is_usual(seen_world, frames):
    mug, table = variable(twin.Mug, seen_world.semantic_annotations), variable(twin.Table, seen_world.semantic_annotations)
    assert found(mug, frames.frame(mug).material == "steel") == {"steel"}
    assert found(mug, frames.frame(mug).material == "ceramic") == {"without", "red"}, "nobody has looked, so it is what is usual"
    assert found(mug, frames.frame(mug).has_handle == True) == {"steel", "red"} and found(mug, frames.frame(mug).has_handle == False) == {"without"}  # noqa: E712
    assert found(mug, frames.frame(mug).colour == "red") == {"red"} and found(mug, frames.frame(mug).colour == "white") == {"steel", "without"}
    assert found(mug, frames.frame(mug).height == 100) == {"steel", "without", "red"} and frames.frame("Mug").height != 100
    assert found(mug, SlotValueOf(frame=mug, slot="clean") == False) == {"without"}  # noqa: E712
    # what follows from it as well
    care = {each.name.name: str(WashingCareOf(thing=each)()) for each in entity(mug).tolist()}
    assert care["steel"] == frames.frame("SteelMaterial").washing_care != care["red"] == frames.frame("Mug").washing_care
    # in general, it is as before
    assert frames.frame("Mug").material == "ceramic"
    pairs = set_of(mug, table).where(LocationOf(thing=mug) == table).tolist()
    assert {(pair[mug].name.name, pair[table].name.name) for pair in pairs} == {("steel", "table"), ("without", "table"), ("red", "other table")}
    assert found(mug, LocationOf(thing=mug) == "Table") == {"steel", "without", "red"}
    assert found(mug, BelongsIn(thing=mug, place="Shelf")) == {"steel", "without", "red"}, "where it is kept, wherever it is now"


def test_a_change_in_the_world_is_seen_at_once(seen_world, frames):
    state = next(each for each in seen_world.semantic_annotations if isinstance(each, HouseholdState) and each.material)
    mug = variable(twin.Mug, seen_world.semantic_annotations)
    query = entity(mug).where(frames.frame(mug).material == "glass")
    assert not query.tolist()
    with seen_world.modify_world():
        state.note(material="glass")
    assert [each.name.name for each in query.tolist()] == ["steel"]


def test_the_frames_need_no_property_system():
    """The world counts first without it, in a Python that cannot even find it."""
    said = subprocess.run([sys.executable, "-c", ALONE], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(Path(kr_systems.__file__).parents[1])})  # fmt: skip
    assert said.stdout.split() == ["steel", "ceramic"], said.stderr


def test_a_word_that_is_in_no_list_is_an_error_for_what_was_seen_too(seen_world, frames):
    mug = variable(twin.Mug, seen_world.semantic_annotations)
    with pytest.raises(NoSuchName, match="redd"):
        found(mug, frames.frame(mug).colour == "redd")


def test_what_is_not_known(frames):
    thing = frames.things()

    def names(condition):
        return {each.name for each in entity(thing).where(condition).tolist()}

    yes, no = names(IsSingleUse(thing=thing) == True), names(IsSingleUse(thing=thing) == False)  # noqa: E712
    unknown = names(IsSingleUse(thing=thing) == None)  # noqa: E711
    assert "PaperCup" in yes and yes == names(IsSingleUse(thing=thing)) and "Pot" in unknown
    assert not yes & no and not yes & unknown and not no & unknown
    assert names(not_(IsSingleUse(thing=thing))) == no | unknown, "as not_ is in CRAM"


def test_actions_have_slots_too(frames):
    action = variable(KnownAction, frames.stored)
    wet = entity(action).where(ToolOf(action=action) == "Sponge", LeavesSurfaceWet(action=action))
    assert "Wiping" in {each.name for each in wet.tolist()}
    assert ToolOf(action="Wiping")() == "Sponge"
    assert OriginOf(action="Wiping")() == None  # noqa: E711  (and not who wrote the frame)


def test_how_often_it_is_so(item, frames):
    assert found(item, ChanceOf(frame=item, state="material", value="ceramic") > 0.5) == {"mug", "mug on the floor"}
    assert ChanceOf(frame="Falling", state="broken", of="Glass")() == frames.frame("Falling").chance_of("broken", of="Glass") > 0


def test_a_slip_in_the_spelling_is_an_error(item):
    with pytest.raises(NoSuchName, match="weight"):
        found(item, SlotValueOf(frame=item, slot="wieght") > 0)
    with pytest.raises(NoSuchName, match="Shelf"):
        found(item, BelongsIn(thing=item, place="Shelff"))


def test_they_can_be_said_in_english(item, frames):
    said = verbalize_expression(entity(item).where(frames.frame(item).material == "ceramic", IsSingleUse(thing=item)))
    assert "the material of the HasRootBody is 'ceramic'" in said and "it is single use" in said
    said = verbalize_expression(entity(item).where(ChanceOf(frame=item, state="material", value="steel") > 0.5))
    assert "the chance of material being steel" in said


def test_which_frames_they_go_by(frames):
    assert frames_in_use() is frames
    other = Frames()
    with other.asking():
        assert frames_in_use() is other, "whatever is asked for is learned there"
    assert frames_in_use() is frames
    use_frames(None)
    _in_use.otherwise = None
    assert isinstance(frames_in_use(), Frames) and frames_in_use() is frames_in_use() is not frames, "a household, made once"


def test_a_query_that_knows_the_types_before_it_is_evaluated(item, frames):
    assert WashingCareOf(thing=item)._type_.__name__ == "Care" and LocationOf(thing=item)._type_ is KnownFrame


def test_no_name_is_taken_already(item):
    """So that everything can be imported next to CRAM's classes and those of the property system."""
    taken = {name for module in (factories, predicate) for name in vars(module)}
    for package in (semantic_digital_twin.reasoning, semantic_digital_twin.robots, semantic_digital_twin.semantic_annotations):
        for module in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
            try:
                taken |= set(vars(importlib.import_module(module.name)))
            except ImportError:
                continue  # it needs something that is not installed
    assert not taken & set(predicates.__all__)


def test_together_with_the_property_system(item, table, frames):
    properties = pytest.importorskip("kr_systems.knowledge_systems.properties.digital_twin")
    assert not set(digital_twin.__all__) & set(properties.__all__), "an import of everything from both hides nothing"
    generic = {predicates.called(slot, slot in ("hard", "has_handle")) for slot in predicates.GENERIC - {"open_at"}} | {"OpeningOf"}
    assert generic <= set(properties.__all__) and not generic & set(vars(digital_twin)), "plain facts are asked for over there"
    on_it = SupportedBy(supported=item.root, supporting=table.root)
    fragile = properties.IsFragile(thing=item)
    assert found(item, on_it, fragile, not_(BelongsIn(thing=item, place=table))) == {"mug"}
    assert found(item, properties.MaterialOf(thing=item) == "ceramic", frames.frame(item).material == "ceramic") == {
        "mug",
        "mug on the floor",
    }
    weight = frames.frame(item).weight
    assert found(item, or_(fragile, and_(weight != None, weight < 0.5))) == {"mug", "apple", "mug on the floor"}


def test_a_kind_of_one_system_is_found_in_the_other_by_its_name(frames):
    properties = pytest.importorskip("kr_systems.knowledge_systems.properties.digital_twin")
    thing = variable(properties.in_use().kind("Mug"), properties.in_use().stored)
    assert entity(thing).where(properties.IsFragile(thing=thing), BelongsIn(thing=thing.name, place="Shelf")).tolist()
    cup = variable(frames.kind("Cup"), frames.stored)
    assert "Mug" in {each.name for each in entity(cup).where(cup.name == "Mug", properties.IsFragile(thing=cup.name)).tolist()}


def test_names_are_good_english():
    names = {name: each.__name__ for name, each in predicates.PREDICATES.items()}
    assert (names["location"], names["electric"], names["has_spout"], names["leaves_waste"], names["poisonous"], names["may_burn"]) == (
        "LocationOf", "IsElectric", "HasASpout", "LeavesWaste", "IsPoisonous", "MayBurn",
    )  # fmt: skip
    assert len(set(names.values())) == len(names) and not any("Usual" in name for name in names.values())
    assert set(predicates.NAMED_OTHERWISE) <= set(names) and not predicates.GENERIC & set(names)


def test_editors_know_them_too():
    written = Path(predicates.__file__).with_suffix(".pyi")
    assert written.read_text() == predicates.for_editors(), "write what for_editors() gives into predicates.pyi"
