"""
A stand-in for a language model that knows the examples written by hand, and never says the same twice: other words,
other numbers, another order, something left out, and now and then an answer that is of no use.
"""

import copy
import json
import random

from kr_systems.knowledge_systems.frames import ExampleDescriber, LanguageModel
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import DescriberError, UnreadableError
from kr_systems.knowledge_systems.frames.frame_classes.records import pack
from kr_systems.knowledge_systems.frames.writing.describers import with_parents

FREE = ("summary", "sentence", "because", "description")
IN_ANY_ORDER = ("defaults", "traits", "parts", "others", "terminals", "surfaces", "storage", "chances", "new_slots")
CAN_BE_LEFT_OUT = ("defaults", "traits", "others")
SHARES = ("confidence", "likelihood", "how_likely")


class Varying(LanguageModel):
    """How far it strays is set from outside, so that it can be seen what the frames make of it."""

    name = "nobody in particular"
    examples = ExampleDescriber()

    def __init__(self, seed, spread=0.12, nonsense=0.15, dissent=0.0):
        self.chance, self.spread, self.nonsense = random.Random(seed), spread, nonsense
        self.dissent = dissent
        self.asked = []

    def answer(self, prompt, schema):
        contract, _, subject = prompt.title.partition(": ")
        self.asked.append(prompt.title)
        found = getattr(self, contract.removesuffix("Contract").lower(), self.unknown)(prompt, subject)
        varied = self.vary(copy.deepcopy(found)) if self.spread else found
        if self.chance.random() < self.dissent:
            varied = self.disagree(varied)
        if self.chance.random() < self.nonsense:
            return self.spoil(varied)
        return varied

    # What it knows -----------------------------------------------------------------------

    def unknown(self, prompt, subject):
        raise DescriberError(f"Nobody knows about {prompt.title}.")

    def kind(self, prompt, subject):
        chain = with_parents(self.examples._kinds, subject, lambda name: is_listed(prompt, name))
        if not chain:
            return self.unknown(prompt, subject)
        described = [
            {
                "name": d.name,
                "summary": d.summary,
                "serves": [],
                "defaults": [
                    {"slot": s, **pack(v), "others": others(v)}
                    for s, v in d.defaults.items()
                    if s != "location" or is_listed(prompt, v.value)
                ],
                "parts": [pack(part) for part in d.parts],
                "traits": [pack(trait) for trait in d.traits],
            }
            for d in chain
        ]
        last = {name: value for name, value in described[-1].items() if name != "name"}
        if len(described) == 1:
            return last | {"parent": chain[0].parent, "between": None}
        above = [default for each in described[:-1] for default in each["defaults"]]  # it can name one family only
        between = described[-2] | {"defaults": list({default["slot"]: default for default in above}.values())}
        return last | {"parent": chain[0].parent, "between": between}

    def action(self, prompt, subject):
        examples = {d.name: d for d in self.examples._actions}
        chain = with_parents(examples, subject, lambda name: is_listed(prompt, name))
        return {"actions": [without_origin(d) for d in chain]} if chain else self.unknown(prompt, subject)

    def event(self, prompt, subject):
        name = subject.removeprefix("the event ")
        if name not in self.examples._events:
            return self.unknown(prompt, subject)
        return without_origin(self.examples._events[name], "part_of")

    def state(self, prompt, subject):
        word = subject.removeprefix("a room that is ")
        return (
            without_origin(self.examples._states[word]) if word in self.examples._states else self.unknown(prompt, word)
        )

    def situation(self, prompt, subject):
        return without_origin(self.examples._situations[0])

    def scene(self, prompt, subject):
        return without_origin(self.examples._scenes[0])

    def table(self, prompt, subject):
        return without_origin(self.examples._scenarios[subject.removeprefix("a table for ")])

    def filler(self, prompt, subject):
        words = prompt.sections["instruction"]
        for filler in self.examples._fillers:
            if filler["action"] in subject and filler["role"] in subject and filler["word"] in words:
                return {"filler": filler["filler"]}
        return {"filler": None}

    # How it says it ----------------------------------------------------------------------

    def vary(self, data, name=""):
        chance = self.chance
        if name in FREE and isinstance(data, str):
            return chance.choice([data, f"Usually: {data}", data.upper()])
        if isinstance(data, dict):
            varied = {key: self.vary(value, key) for key, value in data.items()}
            if "least" in varied:  # it does not contradict itself
                typical = varied["value" if "value" in varied else "typical"]
                varied |= {"least": min(varied["least"], typical), "most": max(varied["most"], typical)}
            return varied
        if isinstance(data, list):
            items = [self.vary(item) for item in data]
            if name in IN_ANY_ORDER:
                chance.shuffle(items)
            if name in CAN_BE_LEFT_OUT and len(items) > 1 and chance.random() < 2 * self.spread:
                items.pop()
            return items
        if isinstance(data, float) and name in SHARES:
            return round(min(1.0, max(0.0, data + chance.uniform(-1, 1) * self.spread)), 2)
        if isinstance(data, float):
            return data * (1 + chance.uniform(-1, 1) * self.spread)
        return data

    def disagree(self, data):
        """Something that keeps the form and is seen in another way than usual."""
        match data:
            case {"parent": "Vessel" | "Tool" | "Cutlery", "defaults": _}:
                return data | {"parent": "Item", "between": None}
            case {"actions": [str(), *_] as names}:
                return {"actions": self.chance.choice([[*names[:-1], "Shaking"], [name.lower() for name in names], []])}
            case {"actions": [dict(), *_]}:
                other = self.chance.choice(["is_open", "opened", "closed", "unlocked"])
                text = json.dumps(data).replace(".open", f".{other}").replace('"name": "open"', f'"name": "{other}"')
                data = json.loads(text)
                action = data["actions"][-1]
                if self.chance.random() < 0.5 and len(action["expectations"]) > 1:
                    action["expectations"].pop(self.chance.randrange(len(action["expectations"])))
        return data

    def spoil(self, data):
        """Something that breaks the contract, in one way or another."""
        match self.chance.randrange(4):
            case 0:
                raise UnreadableError("The answer was no JSON.")
            case 1:
                return {}
            case 2:
                return data | {"parent": "Spaceship", "name": "spaceship 9", "actions": ["fly"], "filler": 7}
            case _:
                return {key: value for key, value in list(data.items())[1:]}


def is_listed(prompt, name):
    """Whether the question itself says that there is a frame for it."""
    known = f"{prompt.sections.get('known_classes', '')}\n{prompt.sections.get('known_actions', '')}"
    return f"- {name} (" in known or f"- {name}(" in known


def others(default):
    return [{"value": value, "confidence": confidence} for value, confidence in default.others]


def without_origin(description, *more):
    """As the form of an answer has it: nobody is asked who said it."""

    def left(data):
        if isinstance(data, dict):
            return {name: left(value) for name, value in data.items() if name not in ("origin", "formerly", *more)}
        return [left(item) for item in data] if isinstance(data, list) else data

    return left(pack(description))
