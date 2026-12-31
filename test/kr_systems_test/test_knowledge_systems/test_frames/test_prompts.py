"""
Everything that a model is ever asked is built in the same way, and nothing in it is about particular things or actions, apart from what
is read from the frames.
"""

import importlib
import inspect
import pkgutil
import re

import pytest

from kr_systems.knowledge_systems import frames
from kr_systems.knowledge_systems.frames import KnowledgeBase, household
from kr_systems.knowledge_systems.frames.frame_classes.actions import Navigating, PickingUp, Placing
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity
from kr_systems.knowledge_systems.frames.language.contracts import SECTIONS, WHO, Contract, in_order, tidied
from kr_systems.knowledge_systems.frames.language.scope import CONFIDENCES, CONVENTIONS

BASIC = {action.__name__ for action in (Navigating, PickingUp, Placing)}
"""What the robot can do from the start, which is what every instruction comes down to."""
GENERAL = {"Entity", "Item", "Surface", "Vessel", "Substance", "Liquid", "Part", "Material", "Person", "Robot", "Food", "Furniture"}
SPOKEN = {"Can", "Table", "Glass", "Household"}
"""Ordinary words that are the names of things too: what one can do, and a table that is set."""


def contracts():
    for module in pkgutil.walk_packages(frames.__path__, "kr_systems.knowledge_systems.frames."):
        if ".writing." in module.name or ".reading." in module.name:
            importlib.import_module(module.name)
    found, below = [], Contract.__subclasses__()
    while below:
        contract = below.pop()
        below += contract.__subclasses__()
        if not inspect.isabstract(contract) and contract.__module__.startswith("kr_systems.knowledge_systems.frames."):
            found.append(contract)
    return sorted(set(found), key=lambda contract: contract.__name__)


@pytest.fixture(scope="module")
def names():
    knowledge = KnowledgeBase(describer=household())
    things = {kind.__name__ for kind in knowledge.kinds} | set(knowledge.describer.kind_names)
    actions = {action.__name__ for action in knowledge.actions} | set(knowledge.describer.written_actions)
    return (things | actions) - GENERAL - BASIC - SPOKEN - {Entity.__name__}


def test_there_are_many():
    assert len(contracts()) > 30


@pytest.mark.parametrize("contract", contracts(), ids=lambda contract: contract.__name__)
def test_every_question_says_what_is_wanted_in_the_same_way(contract):
    """A verb first and a full stop at the end, and who the model is only once for all of them."""
    assert re.match(r"[A-Z][a-z]+ ", contract.task) and contract.task.endswith(".")
    assert not re.search(r"\b[Yy]ou (are|supply|know|describe|help|turn)\b", contract.task), "that is said in WHO"
    assert all(rule.strip().endswith((".", "?")) for rule in contract.rules)
    assert not hasattr(contract, "role"), "there is one role for all of them"


@pytest.mark.parametrize("contract", contracts(), ids=lambda contract: contract.__name__)
def test_no_rule_names_a_particular_thing_or_action(contract, names):
    """What a rule needs as an example would be the answer that comes back.  Examples are taken from the frames."""
    said = " ".join((contract.task, *contract.rules))
    camel = set(re.findall(r"\b[A-Z][A-Za-z]+\b", said)) & {name for name in names if re.search(r"[a-z][A-Z]", name)}
    assert not camel
    spoken = {re.sub(r"(?<!^)(?=[A-Z])", " ", name).lower() for name in names if not name.endswith("ing")}
    assert not [name for name in sorted(spoken) if re.search(rf"\b{name}s?\b", said.lower())]


def test_sections_come_in_one_order():
    said = {"request": "What is it?", "so_far": "It is round.", "known_classes": "- Item", "examples": "", "frame": "Jug"}
    assert list(in_order(said)) == ["known_classes", "examples", "frame", "so_far", "request"]
    with pytest.raises(ValueError, match="No question has a section background"):
        in_order({"background": "", "request": ""})
    assert SECTIONS[-3:] == ("request", "your_last_answer", "problems_with_your_last_answer")


def test_who_the_model_is_and_what_confidence_means_is_said_once():
    assert "household robot" in WHO
    [scale] = [line for line in CONVENTIONS if line.startswith("Confidences")]
    assert all(f"{step:g} for" in scale for step in CONFIDENCES)


def test_numbers_are_brought_into_one_form():
    said = {"value": 183.7, "least": 171.2, "most": 200.0, "confidence": 0.85, "others": [{"value": "wood", "confidence": 0.13}]}
    assert tidied(said) == {
        "value": 180.0, "least": 170.0, "most": 200.0, "confidence": 0.8, "others": [{"value": "wood", "confidence": 0.2}],
    }  # fmt: skip
    assert tidied({"confidence": 7}) == {"confidence": 7}, "what is wrong stays as it is, so that somebody notices"
