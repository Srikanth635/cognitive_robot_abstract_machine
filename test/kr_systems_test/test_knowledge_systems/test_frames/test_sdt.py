"""The frames and the semantic digital twin: what is read from its worlds, and what its annotations say of a frame."""

import os
import pathlib
import re
import subprocess
import sys

import pytest
from krrood.entity_query_language.factories import entity
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    CounterTop,
    Mug,
    Pot,
    PotLid,
    Table,
    WineBottle,
)
from semantic_digital_twin.world import World
from .small_worlds import world_with

import kr_systems
from kr_systems.knowledge_systems.frames import digital_twin
from kr_systems.knowledge_systems.frames import (
    ActionInput,
    Beliefs,
    ExampleDescriber,
    Filler,
    FrameGenerator,
    IsUsedIn,
    KnowledgeBase,
    Look,
    Lookalike,
    Origin,
    Sighting,
    Trait,
)
from kr_systems.knowledge_systems.frames.knowledge.checks import check_background, check_kinds
from kr_systems.knowledge_systems.frames.writing.library import household
from kr_systems.knowledge_systems.frames.digital_twin import AnnotationDescriber, Correspondence, Frames, WorldReader

EXAMPLES = ExampleDescriber()


def with_annotations(other=EXAMPLES) -> KnowledgeBase:
    return KnowledgeBase(describer=AnnotationDescriber(other=other))


def slots(knowledge, name):
    return {n: slot for n, slot in knowledge.slots(knowledge.kind(name)).items() if slot.typical is not None}


# The world --------------------------------------------------------------------------------


def two_tables() -> World:
    """A kitchen with a table in it and a hall with one, and a mug on each."""
    table, mug = (1.2, 0.8, 0.04), (0.09, 0.09, 0.1)
    return world_with(
        (Table, "table_1", 0.0, 0.70, table), (Mug, "mug", 0.0, 0.77, mug),
        (Table, "table_2", 4.0, 0.70, table), (Mug, "mug", 4.0, 0.77, mug),
    )  # fmt: skip


def rename(world: World, kind: type, *names: PrefixedName) -> None:
    for annotation, name in zip([a for a in world.semantic_annotations if type(a) is kind], names, strict=True):
        annotation.name = name


def test_what_shares_a_name_but_not_a_prefix_is_told_apart():
    world = two_tables()
    rename(world, Mug, *(PrefixedName(name="mug", prefix=prefix) for prefix in ("kitchen", "hall")))
    reader = WorldReader(world=world, context="flat")
    views = reader.beliefs().views
    assert {t: [s.name for s in look.things] for t, look in views.items()} == {
        "table_1": ["kitchen/mug"],
        "table_2": ["hall/mug"],
    }
    assert reader.find("hall/mug").name.prefix == "hall" and reader.find("mug") is None


def test_what_shares_its_full_name_is_told_apart_by_its_body():
    reader = WorldReader(world=two_tables(), context="flat")
    names = [thing.name for look in reader.beliefs().views.values() for thing in look.things]
    assert len(set(names)) == 2 and all(name.startswith("mug#") for name in names)
    for name in names:
        assert name.endswith(str(reader.find(name).root.id))
    assert names == [t.name for look in reader.beliefs().views.values() for t in look.things], "and it stays so"


def test_an_answer_leads_back_to_the_right_thing():
    reader = WorldReader(world=two_tables(), context="flat")
    beliefs = reader.beliefs()
    (second,) = beliefs.views["table_2"].things
    generator = FrameGenerator(knowledge=with_annotations(household()))
    representation = generator.understand("pick up the mug from table 2", beliefs).representation()
    mug = representation.frame("Mug")
    assert mug.grounding.entity == second.name and mug.slot("location").status == "observed"
    assert representation.frame(mug.slot("location").frame).grounding.entity == "table_2"
    assert reader.support_of(reader.find(second.name), reader.surfaces().values()) is reader.find("table_2")


def test_places_that_share_a_name_are_told_apart_and_still_found_by_it():
    world = two_tables()
    rename(world, Table, *(PrefixedName(name="side_table", prefix=prefix) for prefix in ("kitchen", "hall")))
    beliefs = WorldReader(world=world, context="flat").beliefs()
    assert set(beliefs.surfaces) == {"kitchen/side_table", "hall/side_table"}
    rename(world, Table, *(PrefixedName(name="side_table") for _ in range(2)))
    beliefs = WorldReader(world=world, context="flat").beliefs()
    assert len(beliefs.surfaces) == 2 and all(name.startswith("side_table#") for name in beliefs.surfaces)


def test_a_lid_is_a_thing_of_its_own_while_it_covers_nothing():
    table, pot, lid = (1.2, 0.8, 0.04), (0.2, 0.2, 0.12), (0.2, 0.2, 0.02)
    world = world_with(
        (Table, "table_1", 0.0, 0.70, table), (Pot, "pot", 0.0, 0.78, pot), (PotLid, "lid", 0.25, 0.73, lid)
    )  # fmt: skip

    def kinds() -> set[str]:
        views = WorldReader(world=world, context="kitchen").beliefs().views
        return {thing.category for look in views.values() for thing in look.things}

    assert kinds() == {"Pot", "PotLid"}
    pot, lid = (next(a for a in world.semantic_annotations if type(a) is kind) for kind in (Pot, PotLid))
    with world.modify_world():
        world.move_branch_with_fixed_connection(branch_root=lid.root, new_parent=pot.root)
    assert kinds() == {"Pot"}


@pytest.mark.parametrize("first", ["Bread", "Bottle"])
def test_a_tin_of_tuna_is_a_can_whatever_was_seen_before(first):
    knowledge = with_annotations(household())
    knowledge.kind_or_new(first, knowledge.kind("Item"))
    tuna = knowledge.kind_or_new("TunaCan", knowledge.kind("Item"))
    assert [kind.__name__ for kind in tuna.lineage()][:3] == ["Can", "StorageVessel", "Vessel"]


# CRAM's own kitchen -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def cram_kitchen() -> WorldReader:
    return WorldReader(world=KitchenEnvironment().create_world(), context="kitchen")


def test_every_place_in_the_kitchen_of_cram_can_be_found_again(cram_kitchen):
    surfaces = cram_kitchen.surfaces()
    assert len(surfaces) > 30 and all(cram_kitchen.find(name) is surface for name, surface in surfaces.items())


def test_a_shelf_or_drawer_is_told_with_the_furniture_that_it_is_a_part_of(cram_kitchen):
    inside = cram_kitchen.beliefs().inside
    assert inside["fridge_drawer"] == "refrigerator" and inside["cupboard_shelf_0"] == "cupboard"
    assert inside["coffee_table_shelf"] == "coffee_table" and inside["counter_drawer_0"] == "module_3_cabinet"
    assert "dining_table" not in inside and "refrigerator" not in inside


@pytest.mark.parametrize("before", [(), ("Bread", "Egg"), ("MilkCarton", "Potato")])
def test_where_cereal_is_kept_does_not_depend_on_what_was_seen_before(before):
    knowledge = with_annotations(household())
    for name in before:
        knowledge.kind_or_new(name, knowledge.kind("Item"))
    seen = Look(things=[Sighting(name="thing_1", category="Cereal")])
    beliefs = Beliefs(context="kitchen", surfaces={"counter_1": "Countertop"}, robot_at="counter_1", views={"counter_1": seen})
    given = ActionInput(action="Placing", roles={"target": Filler(entity="thing_1")})
    shown = FrameGenerator(knowledge=knowledge).understand(given, beliefs).representation()
    assert next(each for each in shown.choices if each.role == "destination").usual[0] == "Pantry"


@pytest.mark.parametrize(
    "text, action, place",
    [
        ("open the fridge", "OpeningFurniture", "refrigerator"),
        ("wipe the kitchen island", "Wiping", "kitchen_island"),
        ("put the mug on the coffee table", "Placing", "coffee_table"),
        ("put the milk into the fridge", "PlacingInside", "refrigerator"),
        ("switch on the dishwasher", "SwitchingOnAppliance", "dishwasher"),
    ],
)
def test_requests_are_about_the_places_of_cram(cram_kitchen, text, action, place):
    generator = FrameGenerator(knowledge=with_annotations(household()))
    representation = generator.understand(text, cram_kitchen.beliefs()).representation()
    (goal,) = [representation.frame(name) for name in representation.goals]
    grounded = {frame.grounding.entity for frame in representation.frames if frame.grounding}
    assert goal.kind == action and place in grounded and not representation.loose_ends()


# Frames from annotations ------------------------------------------------------------------


def test_every_name_leads_back_to_its_annotation():
    known = Correspondence()
    for frame in (kind.__name__ for kind in KnowledgeBase(describer=EXAMPLES).kinds):
        annotation = known.annotation(frame)
        assert annotation is None or known.frame_name(annotation) == frame, frame
    assert known.annotation("Countertop") is CounterTop


def test_the_skeleton_of_a_frame_comes_from_its_annotation():
    knowledge = with_annotations(Lookalike())
    kind = knowledge.kind_or_new("WineBottle", knowledge.kind("Item"))
    assert [k.__name__ for k in kind.__mro__[:4]] == ["WineBottle", "Bottle", "Vessel", "Item"]
    assert knowledge.origin(kind) is Origin.WORLD_MODEL
    found = slots(knowledge, "WineBottle")
    assert (found["material"].typical, found["open_at"].typical, found["cap"].typical) == ("glass", "top", "ScrewCap")
    assert "density" not in found, "what glass is like is not said by the frame of a bottle"
    assert "wine" in WineBottle.__doc__.lower() and kind.__doc__ == "A wine bottle."


NAMES = [
    "MilkCarton",
    "JamJar",
    "Sponge",
    "Fork",
    "BreadBasket",
    "Carafe",
    "PaperCup",
    "Trolley",
    "Table",
    "Mug",
    "Pot",
]


@pytest.mark.parametrize("name", NAMES)
def test_nothing_that_another_describer_says_is_lost(name):
    alone, together = KnowledgeBase(describer=household()), with_annotations(household())
    bound = "Surface" if name in ("Trolley", "Table") else "Item"
    before, after = (
        (knowledge.kind_or_new(name, knowledge.kind(bound)), slots(knowledge, name))[1]
        for knowledge in (alone, together)
    )
    assert before.keys() <= after.keys()
    for slot in before:
        assert after[slot].typical == before[slot].typical or before[slot].confidence <= 0.2, slot
        assert after[slot].confidence >= before[slot].confidence, slot


def test_every_annotation_of_the_household_gives_a_frame_that_passes_the_checks():
    knowledge = with_annotations(Lookalike())
    describer = knowledge.describer
    before = {kind.__name__ for kind in knowledge.kinds}
    problems = []
    for annotation in describer.household():
        name = describer.correspondence.frame_name(annotation)
        bound = knowledge.kind("Surface" if name == "Fridge" or not hasattr(annotation, "grasp_strategy") else "Item")
        if not knowledge.knows(name) and (found := describer.describe(knowledge, name, bound)):
            problems += check_kinds(knowledge, found, name, bound)
        elif knowledge.knows(name):
            problems += check_background(knowledge, name, describer.describe_background(knowledge, name))
    assert not problems
    new = describer.start(knowledge)
    assert len(new) > 70 and not before & set(new)
    assert {"Mug", "Kettle", "Banana", "Fridge", "Dishwasher", "CuttingKnife"} <= set(new)
    assert not {"Airplane", "Bolt", "Baseball", "Elevator"} & set(new)


def test_what_is_known_already_gets_what_was_measured():
    knowledge = with_annotations()
    assert "ripens" in knowledge.enrich("Apple")
    apple = slots(knowledge, "Apple")
    assert "density" not in apple and apple["ripens"].typical is True and apple["ripens"].origin == "world model"
    assert apple["weight"].typical == 0.18
    assert knowledge.enrich("Apple") == []


def test_what_is_no_annotation_is_left_to_the_other_describer():
    knowledge = with_annotations()
    teaspoon = knowledge.kind_or_new("Teaspoon", knowledge.kind("Item"))
    assert Correspondence().annotation("Teaspoon") is None and teaspoon.__base__ is knowledge.kind("Spoon")


def test_starting_frames_are_saved(tmp_path):
    knowledge = with_annotations()
    knowledge.describer.start(knowledge)
    knowledge.save(tmp_path / "knowledge.json")
    again = KnowledgeBase.load(tmp_path / "knowledge.json", describer=EXAMPLES)
    for name in ("Kettle", "WineBottle", "Apple", "Fridge"):
        assert {n: str(s) for n, s in slots(again, name).items()} == {
            n: str(s) for n, s in slots(knowledge, name).items()
        }
        assert again.origin(again.kind(name)) is knowledge.origin(knowledge.kind(name))


OTHERS = (
    r"^\s*(from|import) (semantic_digital_twin|coraplex|giskardpy|cramph|robokudo|segmind|kr_systems\.cram_interface|kr_systems\.knowledge_systems\.frames\.(digital_twin|coraplex))\b"
)
ONLY_OURS = {**os.environ, "PYTHONPATH": str(pathlib.Path(kr_systems.__file__).parents[1])}


def test_the_packages_meet_only_where_they_should():
    package = pathlib.Path(digital_twin.__file__).parent
    for path in package.rglob("*.py"):
        used = set(re.findall(r"from kr_systems\.knowledge_systems\.(frames[\w.]*) import", path.read_text()))
        used = {name for name in used if not name.startswith("frames.digital_twin")}
        if path.parent.name == "orm":  # whoever keeps the records has to know them
            used = {name for name in used if not name.startswith(("frames.knowledge", "frames.frame_classes"))}
        assert used <= {"frames"}, path
    for path in package.parent.rglob("*.py"):
        if path.relative_to(package.parent).parts[0] in ("digital_twin", "coraplex"):
            continue
        assert not re.search(OTHERS, path.read_text(), re.MULTILINE), path


def test_the_core_runs_on_krrood_alone():
    """Nothing else of CRAM is even loaded with it."""
    asked = "import sys; from kr_systems.knowledge_systems import frames; frames.Frames(); print(*{name.split('.')[0] for name in sys.modules})"
    loaded = subprocess.run([sys.executable, "-c", asked], capture_output=True, text=True, check=True, env=ONLY_OURS)
    assert "krrood" in loaded.stdout and not re.search(r"\b(semantic_digital_twin|coraplex|giskardpy)\b", loaded.stdout)


def test_a_trait_says_who_knows_it():
    assert Trait(name="fragile", value=True, confidence=0.5).as_slot("model").origin == "model"


# Everything in a world, without an instruction ---------------------------------------------------


def test_everything_in_the_kitchen_of_cram_has_a_frame_of_its_own(cram_kitchen):
    here = Frames().of_world(cram_kitchen)
    solid = [each for each in cram_kitchen.annotations(HasRootBody)]
    assert len(solid) > 100 and here.answer.problem is None and not here.answer.loose_ends()
    assert all(here.frame_of(each).annotation is each for each in solid)
    assert not here.answer.of_role("robot")


def test_the_parts_of_a_fridge_are_found_with_a_query(cram_kitchen):
    here = Frames().of_world(cram_kitchen)
    part, fridge = here.things(), here.frame_of("refrigerator")
    found = {each.annotation.name.name for each in entity(part).where(part.part_of == fridge).evaluate()}
    assert {"fridge_door", "fridge_drawer"} <= found
    door = here.frame_of("fridge_door")
    assert fridge.door is door and door.handle is here.frame_of("fridge_door_handle") and door.open is False


def test_a_mug_on_a_table_knows_where_it_is_and_what_it_is_for():
    world = world_with((Table, "table", 0.0, 0.4, (1.0, 1.0, 0.8)), (Mug, "mug", 0.0, 0.85, (0.08, 0.08, 0.1)))
    frames = Frames()
    here = frames.of_world(WorldReader(world=world, context="test"))
    mug, action = here.frame_of("mug"), frames.actions()
    assert mug.location is here.frame_of("table") and mug.purposes == ("drinking",) and mug.is_supposed("weight")
    uses = {str(each) for each in entity(action).where(IsUsedIn(thing=mug, action=action)).evaluate()}
    assert "Brewing" in uses and "PickingUp" not in uses
    assert {each.name.name for each in map(lambda frame: frame.annotation, here.stored) if each} == {"mug", "table"}
