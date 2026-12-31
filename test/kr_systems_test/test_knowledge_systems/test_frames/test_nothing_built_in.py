"""What is known of certain things and actions is in the frames and in files, and not in the code that works with them."""

import ast
import dataclasses
from pathlib import Path

import pytest

from kr_systems.knowledge_systems import frames
from kr_systems.knowledge_systems.frames import FrameGenerator, KnowledgeBase, household
from kr_systems.knowledge_systems.frames.frame_classes.entities import ENTITIES, Surface
from kr_systems.knowledge_systems.frames.frame_classes.generated import ActionDescription
from kr_systems.knowledge_systems.frames.frame_classes.records import unpack
from kr_systems.knowledge_systems.frames.knowledge.checks import check_actions
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Description, Origin

CODE = Path(frames.__file__).parent
WORKS_WITH_FRAMES = ("asking", "boundary", "knowledge", "language", "mind", "reading")


def goals(text, knowledge=None):
    knowledge = knowledge or KnowledgeBase(describer=household())
    shown = FrameGenerator(knowledge=knowledge).understand(text).representation()
    return [goal.partition(" ")[0] for goal in shown.goals]


def strings_in(path):
    """Every string that the program uses, without its documentation."""
    tree = ast.parse(path.read_text())
    documentation = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
    return {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in documentation
    }


@pytest.mark.parametrize("folder", WORKS_WITH_FRAMES)
def test_no_frame_of_the_library_is_mentioned_in_the_code(folder):
    library = household()
    names = {*library.kind_names, *library.written_actions} - {kind.__name__ for kind in ENTITIES}
    mentioned = {path.name: found for path in (CODE / folder).glob("*.py") if (found := strings_in(path) & names)}
    assert not mentioned


def described(name, kind="Item", parent=None, steps=()):
    """An action that is done to something, as a model would describe it."""
    target = {"name": "target", "kind": kind, "prepositions": [""], "typical": None, "confidence": 0, "part_of": None}
    nothing = dict.fromkeys(("parameters", "new_slots", "expectations", "before", "after"), [])
    data = {"name": name, "parent": parent, "summary": "", "roles": [target], "steps": list(steps), **nothing}
    return dataclasses.replace(unpack(ActionDescription, data), origin="model")


@pytest.fixture
def knowledge():
    """An ordinary one that has learned to juggle."""
    knowledge = KnowledgeBase(describer=household())
    knowledge.learn_action(described("Juggling", steps=({"action": "Holding", "roles": [], "until": None, "repeats": False, "words": "hold it"},)))
    return knowledge


@pytest.mark.parametrize(
    "text, expected",
    [
        ("juggle the pan and knife", ["Juggling", "Juggling"]),
        ("take the cup and juggle", ["PickingUp", "Juggling"]),
        ("wash and juggle the cup", ["Washing", "Juggling"]),
    ],
)
def test_an_action_that_was_learned_is_read_like_one_of_the_library(knowledge, text, expected):
    assert goals(text, knowledge) == expected


def test_a_new_place_with_a_door_is_opened_like_the_others():
    knowledge = KnowledgeBase(describer=household())
    knowledge.kind_or_new("Cabinet", Surface)
    for name, states in (("Larder", ("HasOpenState",)), ("Ledge", ())):
        knowledge.learn_kind(
            Description(
                name=name, parent="Furniture", summary="A place.", origin=Origin.MODEL, applicable_states=states
            )
        )
    assert goals("put the plate in the larder", knowledge) == ["PlacingInside"]
    assert goals("put the plate on the ledge", knowledge) == ["Placing"]
    assert goals("open the larder door", knowledge) == goals("open the larder", knowledge) == ["OpeningFurniture"]


def test_two_things_to_make_are_two():
    assert goals("make coffee and scrambled eggs") != goals("make coffee")
    assert len(goals("make coffee and scrambled eggs")) == 2


def test_a_general_action_with_an_unknown_class_is_a_complaint_and_no_crash(knowledge):
    general, special = described("Playing", kind="Nonsense"), described("Tossing", parent="Playing")
    assert any("Nonsense is not a known class" in problem for problem in check_actions(knowledge, (general, special)))
