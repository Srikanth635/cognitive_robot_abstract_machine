"""
Whatever goes wrong outside, the generator goes on: a model that does not answer or answers nonsense, damaged
files, strange requests, and very many inputs.
"""

import json
import subprocess
import sys

import pytest

from kr_systems.knowledge_systems.frames import (
    Describer,
    ExampleDescriber,
    FrameGenerator,
    KnowledgeBase,
    LanguageModel,
    Lookalike,
    ModelDescriber,
    ModelReader,
    Settings,
)
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import (
    DescriberError,
    FileError,
    UnreachableError,
    UnreadableError,
)
from kr_systems.knowledge_systems.frames.knowledge.base import Description, Origin
from kr_systems.knowledge_systems.frames.knowledge.checks import check_kinds
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence, Source
from kr_systems.knowledge_systems.frames.language.models import Recorded


class Dead(LanguageModel):
    """Nobody is there."""

    def __init__(self):
        self.asked = 0

    def answer(self, prompt, schema):
        self.asked += 1
        raise UnreachableError("The Claude API could not be reached.")


class Babbling(LanguageModel):
    """Often gives an answer of the agreed form, and never one that makes sense."""

    WORDS = ("Cup", "", "clean", "target.clean == True", "Wiping", "a b", "1/0", "width", "Vessel", "DiningTable")

    def __init__(self, chance):
        self.chance = chance

    def answer(self, prompt, schema):
        sort = self.chance.random()
        if sort < 0.1:
            raise UnreadableError("The answer was no JSON.")
        if sort < 0.3:
            return self.chance.choice([None, "nonsense", {}])
        return self._make(schema)

    def _make(self, schema, depth=0):
        chance = self.chance
        if "enum" in schema:
            return chance.choice(schema["enum"])
        if "anyOf" in schema:
            return self._make(chance.choice(schema["anyOf"]), depth + 1)
        match schema.get("type"):
            case "object":
                return {name: self._make(inner, depth + 1) for name, inner in schema["properties"].items()}
            case "array":
                return [self._make(schema["items"], depth + 1) for _ in range(chance.randint(0, 2))]
            case "string":
                return chance.choice(self.WORDS)
            case "number":
                return chance.choice([0, -1, 1, 5, 0.5, 1e9])
            case "boolean":
                return chance.random() < 0.5
        return None


class Moody(ExampleDescriber):
    """Knows a lot, and does not always feel like answering."""


def moody(chance):
    describer = Moody()
    for name in [name for name in dir(Describer) if name[0] != "_" and callable(getattr(Describer, name))]:

        def answer(*args, known=getattr(describer, name), **kwargs):
            if chance.random() < 0.4:
                raise DescriberError("No usable answer.")
            return known(*args, **kwargs)

        setattr(describer, name, answer)
    return describer


TEXTS = (
    "bring the cup to the table", "wipe the table with the sponge", "open the milk carton", "juggle the knives",
    "pour the milk into the bowl", "set the table for 2 for dinner", "set the table for 99 for dinner",
    "tidy the kitchen", "make the room cozy", "the cup fell off the table", "somebody spilled milk on the table",
    "the plate is dirty", "it is breakfast time for 2", "", "?!", "go", "go to the moon", "bring it to the table",
    "put the cup on the cup", "bring the 999 cups to the table", "pick up the sink", "put the shelf on the shelf",
    "the table vanished", "the kitchen exploded", "the cup is on the moon", "äöü ß", "self the true", "x" * 2000,
)  # fmt: skip


# A model that does not answer --------------------------------------------------------------------


def test_an_instruction_that_needs_the_answer_says_why_it_fails():
    knowledge = KnowledgeBase(describer=ModelDescriber(model=Dead()))
    generator = FrameGenerator(knowledge=knowledge)
    assert generator.understand("juggle the cup").problem == "The Claude API could not be reached."


def test_a_reader_that_does_not_answer_is_no_crash():
    generator = FrameGenerator(knowledge=KnowledgeBase(describer=Lookalike()), reader=ModelReader(model=Dead()))
    understanding = generator.understand("bring the cup to the table")
    assert understanding.problem == "The Claude API could not be reached."
    assert "problem" in str(understanding.representation())


def test_a_kind_cannot_be_its_own_parent():
    knowledge = KnowledgeBase(describer=Lookalike())
    knowledge.kind_or_new("Carafe", Item)
    itself = Description(name="Carafe", parent="Carafe", summary="A carafe.", origin=Origin.MODEL)
    assert "a kind of itself" in check_kinds(knowledge, (itself,), "Carafe", Item)[0]


# Strange requests ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, reason",
    [
        ("pick up the sink", "The target of PickingUp has to be a Item, unlike Sink."),
        ("put the shelf on the table", "The target of Placing has to be a Item, unlike Shelf."),
        ("bring 999 cups to the table", "That is 999 things to do, and I take on 50 at most at a time."),
    ],
)
def test_what_makes_no_sense_is_refused(text, reason):
    understanding = FrameGenerator(knowledge=KnowledgeBase(describer=Lookalike())).understand(text)
    assert understanding.problem == reason
    str(understanding.representation())


def test_many_things_are_all_shown():
    generator = FrameGenerator(knowledge=KnowledgeBase(describer=Lookalike()))
    shown = generator.understand("bring 50 cups to the table").representation()
    assert len(shown.goals) == 50 and {*shown.goals} <= {node.id for node in shown.frames}


# Files ---------------------------------------------------------------------------------------------


def test_a_damaged_file_is_refused_and_left_alone(tmp_path):
    path = tmp_path / "learned.json"
    KnowledgeBase(describer=Lookalike()).save(path)
    good = path.read_text()
    later = json.dumps(json.loads(good) | {"format": 99})
    for text in ("", good[: len(good) // 2], "[]", '{"a": 1}', later):
        path.write_text(text)
        with pytest.raises(FileError, match="learned.json"):
            KnowledgeBase.load(path, Lookalike())
        command = [sys.executable, "-m", "kr_systems.knowledge_systems.frames", "--store", str(path), "go to the shelf"]
        done = subprocess.run(command, capture_output=True, text=True)
        assert done.returncode == 1 and "learned.json" in done.stderr and "Traceback" not in done.stderr
        assert path.read_text() == text


def test_a_file_of_another_format_is_refused(tmp_path):
    path = tmp_path / "learned.json"
    knowledge = KnowledgeBase(describer=Lookalike())
    knowledge.kind_or_new("Carafe", Item)
    knowledge.save(path)
    data = json.loads(path.read_text())
    data["format"] = 2
    path.write_text(json.dumps(data))
    with pytest.raises(FileError, match="has format 2"):
        KnowledgeBase.load(path, Lookalike())


def test_a_folder_is_made_if_need_be(tmp_path):
    KnowledgeBase(describer=Lookalike()).save(tmp_path / "new" / "learned.json")
    assert (tmp_path / "new" / "learned.json").exists()


def test_damaged_answers_are_refused(tmp_path):
    (tmp_path / "answers.json").write_text("{broken")
    with pytest.raises(FileError, match="answers.json"):
        Recorded(path=tmp_path / "answers.json")


# Many inputs ---------------------------------------------------------------------------------------


def seen(number, **changes):
    given = {"kind": "Cup", "slot": "width", "value": 80.0, "context": "here", "individual": f"cup {number}"}
    return Evidence(**given | changes)


def test_what_was_seen_long_ago_is_forgotten_but_not_what_a_person_said():
    knowledge = KnowledgeBase(describer=Lookalike())
    knowledge.record(seen(0, value=70.0, source=Source.PERSON))
    knowledge.record(seen(0, context="elsewhere"))
    for number in range(3 * Settings().learning.most_seen):
        knowledge.record(seen(number))
    kept = knowledge.sightings("Cup", "width")
    assert len(kept) == len(knowledge.evidence) == Settings().learning.most_seen + 2
    assert kept[-1].individual == f"cup {3 * Settings().learning.most_seen - 1}"
    assert knowledge.slots(knowledge.kind("Cup"), "here")["width"].typical == 70.0


def test_a_habit_that_changes_is_noticed():
    knowledge = KnowledgeBase(describer=Lookalike())
    for number in range(300):
        knowledge.record(seen(number, slot="location", value="Shelf"))
    for number in range(300, 360):
        knowledge.record(seen(number, slot="location", value="Sink"))
    assert knowledge.slots(knowledge.kind("Cup"), "here")["location"].typical == "Sink"
