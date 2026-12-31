"""
No decision of the planner names a single thing, a robot or an action.

Names belong into the frames, the digital twin and the model of the robot. This looks at
the code itself, without its descriptions, for any class of a thing or a robot, and any
action of the frames or of CRAM.
"""

from __future__ import annotations

import ast
import inspect
import pkgutil
from importlib import import_module
from pathlib import Path

import pytest
import semantic_digital_twin.robots as package
import semantic_digital_twin.semantic_annotations.semantic_annotations as things
from semantic_digital_twin.robots.robot_parts import AbstractRobot

from kr_systems import planner_sdt
from kr_systems.planner_sdt.skills import actions_of_cram

SOURCES = sorted(Path(planner_sdt.__file__).parent.glob("*.py"))

LINKS_TO_CRAM = {"skills.py", "statements.py", "carrying_out.py", "backing_off.py"}
"""
Where CRAM's own ways of driving, looking and pulling the arms in may be named.
"""

NEEDED_BY_ANY_STEP = {
    "Action",
    "CarryAction",
    "FaceAndLookAtAction",
    "MoveManipulatorAction",
    "MoveTorsoAction",
    "NavigateAction",
    "ParkArmsAction",
    "PathPlanningNavigateAction",
}
"""
What any step begins or ends with, whatever it does, or a hand is taken back with.
"""

TRUE_OF_ANYTHING = {"Drawer", "Handle"}
"""
Parts of furniture that the digital twin has for how things open.
"""

KNOWN_LEFT = {
    ("goals.py", "Table"),
    ("possible_tables.py", "DiningTable"),
    ("possible_tables.py", "Table"),
    ("settings.py", "DrinkingContainer"),
}
"""
What is still named, all of it in the part that writes a table that is set as a goal.
That a glass will do for a cup belongs into the frames, which do not say it yet.
"""


def names_in(path: Path) -> set[str]:
    """
    :return: Every name and every single word in the code of a file, without its
        descriptions.
    """
    tree = ast.parse(path.read_text())
    described = {
        id(each.value)
        for each in ast.walk(tree)
        if isinstance(each, ast.Expr) and isinstance(each.value, ast.Constant)
    }
    found = set()
    for each in ast.walk(tree):
        if isinstance(each, ast.Name):
            found.add(each.id)
        elif isinstance(each, ast.Attribute):
            found.add(each.attr)
        elif isinstance(each, ast.alias):
            found.add(each.name.rpartition(".")[2])
        elif isinstance(each, ast.Constant) and isinstance(each.value, str):
            if id(each) not in described:
                found.add(each.value)
    return found


@pytest.fixture(scope="module")
def kinds_of_things() -> set[str]:
    """
    The names of all classes of things in the digital twin.
    """
    return {
        name
        for name, each in vars(things).items()
        if inspect.isclass(each) and each.__module__ == things.__name__
    }


@pytest.fixture(scope="module")
def robots() -> set[str]:
    """
    The names of all robots in the digital twin.
    """
    for module in pkgutil.iter_modules(package.__path__):
        try:
            import_module(f"{package.__name__}.{module.name}")
        except ImportError:
            continue
    found, waiting = set(), [AbstractRobot]
    while waiting:
        kind = waiting.pop()
        waiting += kind.__subclasses__()
        if not inspect.isabstract(kind) and kind is not AbstractRobot:
            found.add(kind.__name__)
    return found


@pytest.mark.parametrize("path", SOURCES, ids=lambda each: each.name)
def test_no_single_thing_is_named(path, kinds_of_things):
    named = names_in(path) & kinds_of_things - TRUE_OF_ANYTHING
    assert {(path.name, each) for each in named} <= KNOWN_LEFT


@pytest.mark.parametrize("path", SOURCES, ids=lambda each: each.name)
def test_no_robot_is_named(path, robots):
    assert robots and not names_in(path) & robots


@pytest.mark.parametrize("path", SOURCES, ids=lambda each: each.name)
def test_no_action_of_the_frames_is_named(path, settings):
    actions = {each.__name__ for each in settings.frames.knowledge.actions}
    assert not names_in(path) & actions


@pytest.mark.parametrize("path", SOURCES, ids=lambda each: each.name)
def test_no_action_of_cram_is_named(path):
    allowed = NEEDED_BY_ANY_STEP if path.name in LINKS_TO_CRAM else {"Action"}
    assert not names_in(path) & {*actions_of_cram()} - allowed
