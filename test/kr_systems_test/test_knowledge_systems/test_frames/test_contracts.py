"""What is agreed on between the parts: questions to a model, and readings."""

import dataclasses
import json

import pytest

from kr_systems.knowledge_systems.frames import (
    ExampleDescriber,
    InstructionInput,
    KnowledgeBase,
    Lookalike,
    ModelReader,
    Recorded,
)
from kr_systems.knowledge_systems.frames.frame_classes.actions import Navigating, PickingUp, Placing
from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import ContractError, DescriberError
from kr_systems.knowledge_systems.frames.frame_classes.records import pack, violations
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import SetTable
from kr_systems.knowledge_systems.frames.language.contracts import WHO, Contract, LanguageModel, ask, record
from kr_systems.knowledge_systems.frames.reading.readers import InputReader, Vocabulary, check_parts
from kr_systems.knowledge_systems.frames.reading.requests import Request, Unread, Wish


class Canned(LanguageModel):
    """Gives prepared answers, and remembers what it was asked."""

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def answer(self, prompt, schema):
        self.prompts.append(prompt)
        return self.answers.pop(0)


class Copycat(LanguageModel):
    """Answers with the examples written by hand, in the form that a model has to use."""

    examples = ExampleDescriber()

    def answer(self, prompt, schema):
        request, fresh = prompt.sections["request"], KnowledgeBase(describer=Lookalike())
        words = request.replace(",", "").replace(".", "").split()
        if "new kind" in request:
            chain = self.examples.describe(fresh, words[4], Item)
            described = [
                {
                    "name": d.name,
                    "summary": d.summary,
                    "serves": [],
                    "defaults": [{"slot": s, **pack(v), "others": others(v)} for s, v in d.defaults.items()],
                    "parts": [pack(part) for part in d.parts],
                    "traits": [pack(trait) for trait in d.traits],
                }
                for d in chain or [dataclasses.replace(self.examples._kinds["JamJar"], name=words[4], defaults={})]
            ]
            between = described[0] if len(described) > 1 else None
            parent = chain[0].parent if chain else words[-1]
            return {k: v for k, v in described[-1].items() if k != "name"} | {"parent": parent, "between": between}
        if "action" in request:
            name = "Opening" if "an action" in request else words[3]
            return {"actions": [without_origin(d) for d in self.examples.describe_action(fresh, name, None, None)]}
        if "plays the role" in request:
            return {"filler": "JamJar" if "jam" in prompt.sections["instruction"] else "MilkCarton"}
        return without_origin(self.examples.describe_scenario(fresh, words[-1]))


def others(default):
    return [{"value": value, "confidence": confidence} for value, confidence in default.others]


def without_origin(description):
    return {name: value for name, value in pack(description).items() if name not in ("origin", "formerly")}


# Asking a model --------------------------------------------------------------------------


class Doubling(Contract):
    task, rules = "Double a number.", ("Be exact.",)

    def subject(self, question):
        return f"twice {question}"

    def background(self, question):
        return {"text": str(question), "so_far": ""}

    def request(self, question):
        return "Double it."

    def schema(self, question):
        return record(result={"type": "number"})

    def read(self, question, data):
        return data["result"]

    def check(self, question, answer):
        return [] if answer == 2 * question else [f"{answer} is not twice {question}."]


def test_an_answer_is_sent_back_until_it_keeps_the_contract():
    model = Canned({"result": "six"}, {"result": 5}, {"result": 6})
    assert ask(model, Doubling(), 3) == 6
    first, second, third = map(str, model.prompts)
    assert first == "<text>\n3\n</text>\n\n<request>\nDouble it.\n</request>"
    assert "result must be a number" in second and "5 is not twice 3" in third
    assert '<your_last_answer>\n{"result": "six"}\n</your_last_answer>' in second and '{"result": 5}' in third
    assert "six" not in third.split("<problems")[0]  # only the last one, or it would not be clear which to correct
    system = model.prompts[0].system
    assert system.startswith(f"<role>\n{WHO} Double a number.\n</role>\n\n<scope>\nThe robot works in a private household")
    assert "</scope>\n\n<conventions>\n- Say what most households would agree on" in system
    assert system.endswith("</conventions>\n\n<rules>\n- Be exact.\n</rules>")
    with pytest.raises(DescriberError, match="No usable description of twice 3: 5 is not twice 3"):
        ask(Canned(*[{"result": 5}] * 3), Doubling(), 3)


@pytest.mark.parametrize(
    "data, complaint",
    [
        ({"parent": "Cup", "sizes": [1.0], "note": None}, ""),
        ({"parent": "Cup", "sizes": [1.0, "big"], "note": None}, "sizes, item 2 must be a number"),
        ({"parent": "Fork", "sizes": [], "note": None}, "parent must be one of Cup, Bowl, not 'Fork'"),
        ({"parent": "Cup", "sizes": []}, "lacks note"),
        ({"parent": "Cup", "sizes": [], "note": {"text": 3}}, "note, text must be a string"),
        ({"parent": "Cup", "sizes": [True], "note": None, "x": 1}, "no place for x"),
        ([], "must be a object"),
    ],
)
def test_data_is_held_against_the_schema(data, complaint):
    schema = record(
        parent={"type": "string", "enum": ["Cup", "Bowl"]},
        sizes={"type": "array", "items": {"type": "number"}},
        note={"anyOf": [{"type": "null"}, record(text={"type": "string"})]},
    )
    found = " ".join(violations(schema, data))
    assert complaint in found and bool(complaint) == bool(found)


def test_answers_can_be_repeated_without_the_model(tmp_path):
    path = tmp_path / "answers.json"
    model = Canned({"result": 6})
    for source in (model, model, None):
        assert ask(Recorded(path=path, model=source), Doubling(), 3) == 6
    assert len(model.prompts) == 1 and next(iter(json.loads(path.read_text()).values()))["request"] == "Double it."
    with pytest.raises(DescriberError, match="no answer"):
        ask(Recorded(path=path), Doubling(), 4)


# Reading ---------------------------------------------------------------------------------

WORDS = Vocabulary(kinds=("Cup", "Plate"), surfaces=("DiningTable", "Shelf"), occasions=("breakfast",))


def reading(*parts, unclear=None):
    return {"unclear": unclear, "parts": list(parts)}


def part(**given):
    return {
        "action": None,
        "table": None,
        "state": None,
        "fact": None,
        "event": None,
    } | given


def action(name, *things, origin=None):
    mentions = [{"role": role, "kind": kind, "is_definite": True, "number": number} for role, kind, number in things]
    return part(action={"name": name, "things": mentions, "origin": origin})


def set_table(**given):
    return part(table={"occasion": None, "people": None, "table": None, "with_guests": False} | given)


def test_a_model_can_read_what_no_pattern_covers():
    model = Canned(
        reading(
            set_table(occasion="breakfast", people=2),
            action("Placing", ("target", "Cup", 1), ("destination", "Shelf", 1), origin="Sink"),
            action("Placing", ("target", "Cup", 2), ("destination", "Shelf", 1)),
            action("Wiping", ("", "DiningTable", 1), ("with", "Sponge", 1)),
        )
    )
    said = "we're two for breakfast, and afterwards both cups go up on the shelf and the table gets a wipe"
    shelf = Designator(kind="Shelf")
    assert ModelReader(model=model).read(InstructionInput(said), WORDS) == [
        Wish(scenario=SetTable, occasion="breakfast", details={"people": 2}),
        Request(action=Placing, roles={"target": Designator(kind="Cup"), "destination": shelf}, origin="Sink"),
        Request(action=Placing, roles={"target": Designator(kind="Cup", tag="2"), "destination": shelf}),
        Unread(action="Wiping", nouns={"": "DiningTable", "with": "Sponge"}, clause=said),
    ]
    assert said in model.prompts[0].sections["instruction"] and "DiningTable" in str(model.prompts[0])


def test_a_bad_reading_is_sent_back():
    model = Canned(
        reading(action("PickingUp", ("thing", "Cup", 1))),
        reading(part()),
        reading(action("PickingUp", ("target", "Cup", 1))),
    )
    assert ModelReader(model=model).read(InstructionInput("the cup, please"), WORDS)[0].action is PickingUp
    assert "PickingUp needs exactly these roles: target" in str(model.prompts[1])
    assert "exactly one of action, table, state, fact and event" in str(model.prompts[2])


@pytest.mark.parametrize(
    "wrong, complaint",
    [
        (Request(action=Navigating, roles={}), "exactly these roles: target"),
        (Request(action=Navigating, roles={"target": Designator(kind="the shelf")}), "not a CamelCase name"),
        (Unread(action="Wiping", nouns={"with": "Sponge"}, clause=""), "needs a direct object"),
        (Wish(scenario=SetTable, details={"people": 40.0}), "1 to 12 people"),
        (Wish(scenario=SetTable, occasion="Sunday brunch"), "one word in lower case"),
    ],
)
def test_readers_have_to_keep_their_contract(wrong, complaint):
    assert complaint in " ".join(check_parts([wrong]))
    with pytest.raises(ContractError):
        type("Broken", (InputReader,), {"_read": lambda self, text, words: [wrong]})().read(InstructionInput(""), WORDS)


def test_nothing_to_do_is_no_reading():
    assert check_parts([]) == ["There must be at least one thing to do."]
