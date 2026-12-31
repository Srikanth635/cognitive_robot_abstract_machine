"""Finding the right parent: missing classes in between, moving kinds, and actions that inherit."""

import dataclasses

import pytest

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    ExampleDescriber,
    FrameGenerator,
    KnowledgeBase,
    Lookalike,
)
from kr_systems.knowledge_systems.frames.frame_classes.entities import Bowl, Cup, Cutlery, Item, Robot, Vessel
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import DescriberError, UnknownActionError
from kr_systems.knowledge_systems.frames.frame_classes.generated import GeneratedAction, Goal, Parameter, Role
from kr_systems.knowledge_systems.frames.knowledge.base import Default, Description, Origin, Usual
from kr_systems.knowledge_systems.frames.knowledge.checks import check_actions, check_kinds
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence
from kr_systems.knowledge_systems.frames.knowledge.kinship import Kinship

FORK = {"width": 24.0, "height": 12.0, "has_handle": False, "weight": 0.06}
CARTON = {"width": 70.0, "height": 195.0, "has_handle": False, "weight": 0.65}


@pytest.fixture
def knowledge():
    return KnowledgeBase(describer=ExampleDescriber())


def kind(name, parent, defaults=(), **options):
    values = {slot: Default(value=value, confidence=0.5) for slot, value in dict(defaults).items()}
    return Description(name=name, parent=parent, summary="", origin=Origin.MODEL, defaults=values, **options)


def observe(knowledge, name, looks, times=3):
    for _ in range(times):
        for slot, value in looks.items():
            knowledge.record(Evidence(kind=name, slot=slot, value=value, context="k"))


def family_of(knowledge, name):
    move = Kinship(knowledge=knowledge).better_family(name, "k")
    return move.after.family if move else None


# A class in between ------------------------------------------------------------------


def test_a_missing_class_comes_with_the_new_kind(knowledge):
    jam_jar = knowledge.kind_or_new("JamJar", Item)
    jar = knowledge.kind("Jar")
    assert jam_jar.__mro__[1:4] == (jar, knowledge.kind("StorageVessel"), Vessel)
    knowledge.learn_kind(kind("HoneyJar", "Jar", {"width": 60.0}))
    slots = knowledge.slots(knowledge.kind("HoneyJar"))
    assert slots["location"].typical == "Countertop"


def test_a_known_class_in_between_is_not_described_again(knowledge):
    knowledge.learn_kind(kind("Jar", "Vessel"))
    assert [d.name for d in knowledge.describer.describe(knowledge, "JamJar", Item)] == ["JamJar"]


@pytest.mark.parametrize(
    "between, below, complaint",
    [
        (kind("Cup", "Vessel"), kind("Fork", "Cup"), "Cup exists already"),
        (kind("Fork", "Item"), kind("Fork", "Fork"), "Fork exists already"),
        (kind("table ware", "Item"), kind("Fork", "table ware"), "not a CamelCase name"),
        (kind("Tool", "Item"), kind("Fork", "Item"), "The parent of Fork must be Tool"),
        (kind("Tool", "Sink"), kind("Fork", "Tool"), "not a known Item"),
        (kind("Tool", "Item", {"weight": -1.0}), kind("Fork", "Tool"), "Tool: weight must be positive"),
        (kind("Tool", "Item", {"smell": 1.0}), kind("Fork", "Tool"), "no slot smell"),
    ],
)
def test_bad_classes_in_between_are_explained(knowledge, between, below, complaint):
    assert complaint in " ".join(check_kinds(knowledge, (between, below), "Fork", Item))


# Moving to another family ------------------------------------------------------------


@pytest.mark.parametrize("wrong", ["Vessel", "Item"])
def test_a_fork_moves_to_the_cutlery(knowledge, wrong):
    knowledge.learn_kind(kind("Fork", wrong))
    observe(knowledge, "Fork", FORK, times=2)
    assert family_of(knowledge, "Fork") is None  # too early to say
    observe(knowledge, "Fork", FORK)
    assert family_of(knowledge, "Fork") == "Cutlery"
    knowledge.move_kind("Fork", "Cutlery")
    assert issubclass(knowledge.kind("Fork"), Cutlery) and knowledge.learned_kinds["Fork"].formerly == (wrong,)
    assert knowledge.slots(knowledge.kind("Fork"), "k")["width"].typical == 24.0  # what was learned stays
    assert family_of(knowledge, "Fork") is None


def test_what_is_right_or_unlike_anything_stays(knowledge):
    knowledge.learn_kind(kind("Fork", "Cutlery"))
    observe(knowledge, "Fork", FORK)
    knowledge.learn_kind(kind("Basket", "Vessel"))
    observe(knowledge, "Basket", {"width": 12.0, "height": 400.0, "has_handle": True, "weight": 2.0})
    observe(knowledge, "Cup", FORK, times=9)  # written by a person
    assert [family_of(knowledge, name) for name in ("Fork", "Basket", "Cup")] == [None] * 3


def test_a_kind_never_goes_back(knowledge):
    knowledge.learn_kind(kind("Fork", "Vessel", formerly=("Cutlery",)))
    observe(knowledge, "Fork", FORK)
    assert family_of(knowledge, "Fork") is None


def test_the_first_of_a_family_stays(knowledge):
    knowledge.learn_kind(kind("Tool", "Item"))
    knowledge.learn_kind(kind("Fork", "Tool"))
    observe(knowledge, "Fork", FORK)
    assert family_of(knowledge, "Fork") is None


def test_what_a_kind_has_been_good_for_holds_it(knowledge):
    """Something small that milk was poured from stays a vessel, although it looks like cutlery."""
    knowledge.action_or_new("Pouring")
    knowledge.learn_kind(kind("Fork", "Vessel"))
    observe(knowledge, "Fork", FORK)
    assert family_of(knowledge, "Fork") == "Cutlery"
    knowledge.usual_fillers.append(Usual(action="Pouring", role="source", given={}, filler="Fork"))
    assert family_of(knowledge, "Fork") is None
    knowledge.usual_fillers.clear()
    observe(knowledge, "Fork", {"empty": True}, times=1)
    assert family_of(knowledge, "Fork") is None


def test_everything_below_moves_along_and_is_loaded_again(knowledge, tmp_path):
    knowledge.learn_kind(kind("Fork", "Vessel"))
    knowledge.learn_kind(kind("CakeFork", "Fork"))
    knowledge.learn_kind(kind("Silverware", "Cutlery"))  # later in the file than what goes below it
    knowledge.move_kind("Fork", "Silverware")
    assert issubclass(knowledge.kind("CakeFork"), Cutlery) and not issubclass(knowledge.kind("CakeFork"), Vessel)
    with pytest.raises(ValueError):
        knowledge.move_kind("Fork", "CakeFork")
    knowledge.save(tmp_path / "learned.json")
    loaded = KnowledgeBase.load(tmp_path / "learned.json", Lookalike())
    lineage = [k.__name__ for k in loaded.kind("CakeFork").lineage()]
    assert lineage == ["CakeFork", "Fork", "Silverware", "Cutlery", "Item", "Entity"]


# Actions that inherit ----------------------------------------------------------------


def test_an_action_inherits_what_it_does_not_change(knowledge):
    scooping, pouring = knowledge.action_or_new("Scooping"), knowledge.action_or_new("Pouring")
    general = knowledge.action("Transferring")
    assert issubclass(scooping, general) and issubclass(pouring, general) and general.is_general
    assert knowledge.slots(pouring)["amount"].typical == 200.0 and knowledge.slots(scooping)["amount"].typical == 30.0
    conditions = [x.condition for x in knowledge.expectations(pouring)]
    assert len(conditions) == len(set(conditions)) == 5
    assert conditions.index("source.held == True") < conditions.index("robot.location == target.location")
    action = pouring(robot=Robot(), substance=knowledge.kind("Substance")(), source=Cup(), target=Bowl())
    action.target.observe("capacity", 400.0)
    for thing, slot, value in knowledge.transition(pouring).carried_out_on(action):
        thing.infer(slot, value)
    assert action.target.empty is False


def test_a_general_action_alone_is_of_no_use(knowledge):
    general = next(d for d in knowledge.describer._actions if d.name == "Transferring")
    knowledge.learn_action(general)
    with pytest.raises(UnknownActionError, match="only in general"):
        knowledge.action_or_new("Transferring")
    assert "at least one step" in " ".join(
        check_actions(KnowledgeBase(describer=Lookalike()), (general,), "Transferring")
    )
    assert knowledge.action_for(Goal(kind="Cup", slot="held", value=True)) == "PickingUp"


TOOL = Role(name="source", kind="Item", prepositions=("from",))


def test_an_example_with_an_unknown_parent_is_reported(knowledge):
    knowledge.describer._actions = [d for d in knowledge.describer._actions if d.name != "Transferring"]
    with pytest.raises(DescriberError, match="not a generated action"):
        knowledge.action_or_new("Pouring")


TOOL = Role(name="source", kind="Item", prepositions=("from",))


@pytest.mark.parametrize(
    "changes, complaint",
    [
        ({"parent": "Placing"}, "Placing is not a generated action"),
        ({"parent": "Teleporting"}, "Teleporting is not a generated action"),
        ({"roles": (TOOL,)}, "source is a Vessel in Transferring"),
        ({"parameters": (Parameter(name="target", typical=1.0, confidence=0.5, unit="s"),)}, "target is used twice"),
    ],
)
def test_bad_heirs_are_explained(knowledge, changes, complaint):
    general, pouring = knowledge.describer.describe_action(knowledge, "Pouring", None, None)
    knowledge.learn_action(general)
    assert complaint in " ".join(check_actions(knowledge, (dataclasses.replace(pouring, **changes),), "Pouring"))


def test_heirs_are_there_after_loading(knowledge, tmp_path):
    for name in ("Pouring", "Scooping"):
        knowledge.action_or_new(name)
    knowledge.save(tmp_path / "learned.json")
    loaded = KnowledgeBase.load(tmp_path / "learned.json", Lookalike())
    assert loaded.learned_actions == knowledge.learned_actions
    assert issubclass(loaded.action("Scooping"), loaded.action("Transferring"))
    assert issubclass(loaded.action("Scooping"), GeneratedAction)


def test_asking_for_a_general_action_brings_a_way_to_do_it(knowledge):
    shown = FrameGenerator(knowledge=knowledge).understand("transfer the milk into the bowl").representation()
    assert shown.problem is None and shown.goals == ("Pouring",)


def test_a_wrong_parent_is_corrected_after_enough_was_seen(knowledge):
    knowledge.describer._kinds["Fork"] = kind("Fork", "Vessel", FORK, why_here="Somebody was wrong.")
    maker, lessons = FrameGenerator(knowledge=knowledge), []
    for number in range(4):
        fork = {"name": f"fork_{number}", "category": "Fork", "features": FORK}
        views = {"Sink": {"things": [fork]}}
        beliefs = {"context": f"flat {number}", "surfaces": {"Sink": "Sink"}, "robot_at": "Sink", "views": views}
        maker.understand("go to the sink", Beliefs.from_data(beliefs))
        lessons += [lesson for lesson in maker.learn() if "is now a kind of" in lesson]
    assert len(lessons) == 1 and lessons[0].startswith("Fork is now a kind of Cutlery, not of Vessel")


def test_what_is_written_down_is_not_asked_for_if_somebody_expects_another_family():
    """Once a model had to make up a door, since a door was expected to be an item that is picked up."""
    from kr_systems.knowledge_systems.frames.writing.library import household

    knowledge = KnowledgeBase(describer=household())
    for expected in (Item, Robot):
        door = knowledge.kind_or_new("Door", expected)
        assert knowledge.origin(door) is Origin.HANDWRITTEN and not issubclass(door, expected)
