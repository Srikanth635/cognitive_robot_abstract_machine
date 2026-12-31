"""
What a language model is asked when a procedure of a frame needs an answer.  The question about a value is made from the slot itself: its
type, its unit and the words that it can hold say what an answer has to look like, so there is one contract for every slot.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item, Surface
from kr_systems.knowledge_systems.frames.frame_classes.fixed import contradicted
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.generated import NewSlot
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value
from kr_systems.knowledge_systems.frames.frame_classes.units import kept_in, unit_problem
from kr_systems.knowledge_systems.frames.frame_classes.values import choices
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase, Origin
from kr_systems.knowledge_systems.frames.knowledge.checks import SNAKE_CASE, check_value, role_kinds, said_already
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Default
from kr_systems.knowledge_systems.frames.knowledge.uses import Attribute, Misfit, Use
from kr_systems.knowledge_systems.frames.language.contracts import Contract, record
from kr_systems.knowledge_systems.frames.writing.questions import ENDS, default_from, in_order, list_kinds
from kr_systems.knowledge_systems.frames.writing.short_questions import CHANCE, WHY


def known_of(knowledge: KnowledgeBase, frame: type[Frame]) -> str:
    """A frame in a paragraph: its family, what it is, and its values."""
    family = " < ".join(kind.__name__ for kind in frame.lineage())
    values = (f"{s.name} = {s}" for s in knowledge.slots(frame).values() if s.typical is not None and not s.transient)
    return f"{family}: {frame.description()}\n{'; '.join(values)}"


# If needed -----------------------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class ValueQuestion:
    knowledge: KnowledgeBase
    frame: str
    slot: Slot

    @property
    def kind(self) -> type[Frame]:
        return self.knowledge.any_frame(self.frame)

    @property
    def type(self) -> type:
        """Whether the answer is a truth value, a number or a word."""
        if self.slot.name in self.knowledge.slots(self.kind):
            return self.knowledge.value_type(self.kind, self.slot.name)
        return str if self.slot.is_text else bool if self.slot.yes_or_no else float

    @property
    def options(self) -> tuple[str, ...]:
        """The words or frames to choose from, or nothing if it can be any."""
        knowledge = self.knowledge
        if words := choices(self.slot.name):
            return words
        kinds = in_order(knowledge, knowledge.kinds)
        if self.slot.name == "location":
            places = (k for k in kinds if issubclass(k, Surface) and k is not Surface and k.keeps_things)
            return tuple(k.__name__ for k in places if not knowledge.is_kind_of(k.__name__, self.frame))
        if self.slot.name == "material":
            words = (kind.word() for kind in kinds if knowledge.is_kind_of(kind.__name__, "Material"))
            return tuple(word for word in words if word)
        return ()

    @property
    def what(self) -> str:
        return self.slot.name.replace("_", " ")


class ValueContract(Contract[ValueQuestion, "Default | None"]):
    """The usual value of one slot."""

    task = "Say what is usual for one slot of one kind of thing."
    rules = (
        "Answer for the ordinary thing in a household, and null for the value if there is no usual one or you do not know.",
        "Give a low confidence to what varies a lot.",
        ENDS,
        "For a word, give under others what else is usual.",
    )

    def subject(self, question: ValueQuestion) -> str:
        return f"{question.frame}.{question.slot.name}"

    def background(self, question: ValueQuestion) -> dict[str, str]:
        knowledge, name = question.knowledge, question.slot.name
        relatives = [
            f"- {kind.__name__}: {knowledge.slots(kind)[name]}"
            for kind in in_order(knowledge, knowledge.kinds)
            if issubclass(question.kind, Entity)
            and kind.__base__ is question.kind.__base__
            and kind is not question.kind
            and name in knowledge.slots(kind)
            and knowledge.slots(kind)[name].typical is not None
        ]
        return {"frame": known_of(knowledge, question.kind), "known_relatives": "\n".join(relatives[:12])}

    def request(self, question: ValueQuestion) -> str:
        name, what = question.frame, question.what
        if question.type is bool:
            return f"Does this usually hold for a {name}: {what}?"
        if question.slot.name == "location":
            return f"Where do people usually keep a {name}?"
        return f"What is the usual {what} of a {name}{f', in {question.slot.unit}' if question.slot.unit else ''}?"

    def schema(self, question: ValueQuestion) -> dict[str, typing.Any]:
        if question.type is bool:
            form: dict[str, typing.Any] = {"type": "boolean"}
        elif question.type is float:
            form = {"type": "number"}
        else:
            form = {"type": "string"} | ({"enum": list(question.options)} if question.options else {})
        more: dict[str, typing.Any] = {}
        if question.type is float:
            unit = f" In {question.slot.unit}." if question.slot.unit else ""
            more = {end: {"type": "number", "description": f"See the rules.{unit}"} for end in ("least", "most")}
        elif question.type is str:
            more = {"others": {"type": "array", "items": record(value=form, confidence=CHANCE)}}
        return record(value={"anyOf": [form, {"type": "null"}]}, confidence=CHANCE, because=WHY, **more)

    def read(self, question: ValueQuestion, data: dict) -> Default | None:
        return None if data["value"] is None else default_from({"others": []} | data)

    def check(self, question: ValueQuestion, answer: Default | None) -> list[str]:
        return check_value(question.knowledge, question.frame, question.slot, answer) if answer else []


# If no frame has such a slot -----------------------------------------------------------------------------

TRUTH, NUMBER, WORD = "true or not", "a number", "a word"
UNITS = "Numbers are kept in kg, mm, ml, min or degrees C where these fit, and in years or months for long times."
HOLDS = {"type": "string", "enum": [TRUTH, NUMBER, WORD], "description": f"What the property is. {UNITS}"}
UNIT = {"anyOf": [{"type": "string"}, {"type": "null"}], "description": "Only for a number that has one. Else null."}


def new_slot(name: str, holds: str | None, unit: str | None) -> Slot:
    """An empty slot of that sort."""
    unit = kept_in(unit)[0] if holds == NUMBER else None
    return Slot(name=name, unit=unit or None, yes_or_no=holds == TRUTH, is_text=holds == WORD, is_background=True)


def slot_problems(knowledge: KnowledgeBase, kind: str, slot: Slot) -> list[str]:
    """Why such things cannot have such a new slot, as sentences."""
    frame = Action if kind == Action.__name__ else knowledge.any_frame(kind)
    if not SNAKE_CASE.fullmatch(slot.name):
        return [f"{slot.name!r} is not a snake_case name."]
    if slot.name in knowledge.slots(frame) or hasattr(frame, slot.name):
        return [f"A {kind} has something called {slot.name} already."]
    problem = unit_problem(slot.name, slot.unit) if slot.unit else None
    if slot.yes_or_no and issubclass(frame, Entity):
        problem = said_already(knowledge, NewSlot(kind=kind, name=slot.name, yes_or_no=True))
    return [problem] if problem else []


@dataclass(frozen=True, kw_only=True)
class AttributeQuestion:
    knowledge: KnowledgeBase
    name: str
    frame: str
    seen: Value | None = None
    """What was observed, if that is why somebody asks."""

    @property
    def options(self) -> list[str]:
        """What can have it: such things, or anything more general.  What was not seen of this one may be a matter of other things."""
        knowledge, kind = self.knowledge, self.knowledge.any_frame(self.frame)
        known = knowledge.kinds if issubclass(kind, Entity) else knowledge.actions
        general = [each.__name__ for each in kind.lineage() if each in known or each is Action]
        if self.seen is None:
            above = {each.__base__ for each in known}
            general += [each.__name__ for each in in_order(knowledge, [each for each in known if each in above])]
        return list(dict.fromkeys(general))

    @property
    def same(self) -> list[str]:
        """The slots that may say it in another word."""
        slots = self.knowledge.slots(self.knowledge.any_frame(self.frame)).values()
        return [slot.name for slot in slots if not slot.is_part]


MEANT, ANOTHER_WORD, NOTHING = "a property of its own", "another word for a slot", "nothing"


class AttributeContract(Contract[AttributeQuestion, "Attribute | None"]):
    """What a property is that no frame has so far.  What is usual for it is asked afterwards, slot by slot."""

    task = "Say what a property is that no frame has so far."
    rules = (
        f"Say {ANOTHER_WORD!r} if one of the slots says the same, and name that.",
        f"Say {NOTHING!r} if it is no property that things or actions in a household have, or if it looks like a slip in the spelling.",
        "Give it to the most general class of which it makes sense, so that all the others inherit it.",
        "Do not give a value here.",
    )

    def subject(self, question: AttributeQuestion) -> str:
        return f"{question.frame}.{question.name}"

    def background(self, question: AttributeQuestion) -> dict[str, str]:
        knowledge = question.knowledge
        return {"frame": known_of(knowledge, knowledge.any_frame(question.frame)), "known_slots": ", ".join(question.same)}

    def request(self, question: AttributeQuestion) -> str:
        what = question.name.replace("_", " ")
        if question.seen is None:
            return f"Somebody wants to know this of a {question.frame}: {what}. No frame has a slot for it. What is it?"
        value = Slot().describe(question.seen)
        return f"This was observed of a {question.frame}: {what} is {value}. No frame has a slot for it. What is it?"

    def schema(self, question: AttributeQuestion) -> dict[str, typing.Any]:
        holds = HOLDS if question.seen is None else HOLDS | {"enum": [_sort_of(question.seen)]}
        return record(
            verdict={"type": "string", "enum": [MEANT, ANOTHER_WORD, NOTHING]},
            same_as={"anyOf": [{"type": "string", "enum": question.same}, {"type": "null"}]},
            has_it={"type": "string", "enum": question.options},
            holds=holds,
            unit=UNIT,
        )

    def read(self, question: AttributeQuestion, data: dict) -> Attribute | None:
        if data["verdict"] == NOTHING:
            return None
        if data["verdict"] == ANOTHER_WORD:
            return Attribute(kind=question.frame, same_as=data["same_as"])
        return Attribute(kind=data["has_it"], slot=new_slot(question.name, data["holds"], data["unit"]))

    def check(self, question: AttributeQuestion, answer: Attribute | None) -> list[str]:
        if answer is None:
            return []
        if answer.slot is None:
            return [] if answer.same_as else ["Name the slot that says the same."]
        return slot_problems(question.knowledge, answer.kind, answer.slot)


def _sort_of(value: Value) -> str:
    return TRUTH if isinstance(value, bool) else WORD if isinstance(value, str) else NUMBER


# If added ------------------------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class RolesQuestion:
    knowledge: KnowledgeBase
    name: str

    @property
    def roles(self) -> dict[str, tuple[str, str]]:
        """Every role of an action that such a thing can play, as it is written in the answer."""
        kind, found = self.knowledge.kind(self.name), {}
        for action in in_order(self.knowledge, self.knowledge.actions):
            for role, accepted in role_kinds(action).items():
                if role != "robot" and issubclass(kind, accepted):
                    found[f"{action.__name__}.{role}"] = action.__name__, role
        return found


MOST_USES = 6


class RolesContract(Contract[RolesQuestion, tuple[Use, ...]]):
    """The actions that a thing is made for, among those that there are."""

    task = "Say in which actions a thing takes part."
    rules = (
        f"Name at most {MOST_USES}, the most usual first, and none if no action fits.",
        "Name only what such a thing is made for or usually used for. Leave out what can be done with every thing, such as "
        "picking it up.",
    )

    def subject(self, question: RolesQuestion) -> str:
        return question.name

    def background(self, question: RolesQuestion) -> dict[str, str]:
        knowledge = question.knowledge
        actions = dict.fromkeys(action for action, _ in question.roles.values())
        lines = (f"- {name}: {knowledge.action(name).description()}" for name in actions)
        return {"frame": known_of(knowledge, knowledge.kind(question.name)), "known_actions": "\n".join(lines)}

    def request(self, question: RolesQuestion) -> str:
        return f"In which of these actions does a {question.name} usually take part, and in which role?"

    def schema(self, question: RolesQuestion) -> dict[str, typing.Any]:
        roles = list(question.roles)
        role = {"type": "string"} | ({"enum": roles} if roles else {})
        return record(uses={"type": "array", "items": record(role=role, confidence=CHANCE, because=WHY)})

    def read(self, question: RolesQuestion, data: dict) -> tuple[Use, ...]:
        roles, found = question.roles, []
        for item in data["uses"]:
            action, role = roles[item["role"]]
            most = question.knowledge.settings.trusting.at_most
            found.append(
                Use(
                    thing=question.name,
                    action=action,
                    role=role,
                    confidence=min(float(item["confidence"]), most),
                    because=item["because"],
                    origin=Origin.MODEL.value,
                )
            )
        return tuple(found)

    def check(self, question: RolesQuestion, answer: tuple[Use, ...]) -> list[str]:
        names = [f"{use.action}.{use.role}" for use in answer]
        problems = [f"{name} is named twice." for name in dict.fromkeys(names) if names.count(name) > 1]
        problems += [
            f"The confidence for {use} has to be from 0 to 1." for use in answer if not 0 <= use.confidence <= 1
        ]
        return problems + ([f"Name at most {MOST_USES} uses."] if len(answer) > MOST_USES else [])


# If it does not fit --------------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class MisfitQuestion:
    knowledge: KnowledgeBase
    name: str
    odd: dict[str, Value]
    """What was seen that is not as usual."""

    @property
    def options(self) -> list[type[Entity]]:
        """What it could be instead: everything of which nothing is contradicted."""
        kinds = (kind for kind in self.knowledge.kinds if issubclass(kind, Item) and kind.__name__ != self.name)
        return in_order(
            self.knowledge, [kind for kind in kinds if kind is not Item and not contradicted(kind, self.odd)]
        )


ANOTHER, MISSING, UNUSUAL = "another kind of thing", "the frame lacks a slot", "only an unusual one"


class MisfitContract(Contract[MisfitQuestion, "Misfit | None"]):
    """Whether something is another thing, or its frame says too little."""

    task = "Say why something is not as usual."
    rules = (
        f"Say {ANOTHER!r} if what was seen is usual for one of the known classes, and name that.",
        f"Say {MISSING!r} if there is a property that some such things have and others do not, and that explains it. Give it a snake_case name, and say what it holds.",
        f"Say {UNUSUAL!r} if such things are now and then like that.",
    )

    def subject(self, question: MisfitQuestion) -> str:
        return question.name

    def background(self, question: MisfitQuestion) -> dict[str, str]:
        knowledge = question.knowledge
        frame = known_of(knowledge, knowledge.kind(question.name))
        return {"frame": frame, "known_classes": list_kinds(knowledge, question.options)}

    def request(self, question: MisfitQuestion) -> str:
        slots = question.knowledge.slots(question.knowledge.kind(question.name))
        seen = "; ".join(
            f"its {slot} is {slots[slot].describe(value)}, and usual is {slots[slot]}"
            for slot, value in question.odd.items()
        )
        return f"Something was taken for a {question.name}, but {seen}. What does that come from?"

    def schema(self, question: MisfitQuestion) -> dict[str, typing.Any]:
        names = [kind.__name__ for kind in question.options]
        return record(
            verdict={"type": "string", "enum": [ANOTHER, MISSING, UNUSUAL]},
            instead={"anyOf": [{"type": "string", "enum": names}, {"type": "null"}]},
            lacks={
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "description": "The name of the new slot. Else null.",
            },
            holds={"anyOf": [HOLDS, {"type": "null"}], "description": "What the new slot holds. Else null."},
            unit=UNIT,
            because=WHY,
        )

    def read(self, question: MisfitQuestion, data: dict) -> Misfit:
        lacks = data["lacks"] if data["verdict"] == MISSING else None
        return Misfit(
            kind=question.name,
            slots=tuple(question.odd),
            instead=data["instead"] if data["verdict"] == ANOTHER else None,
            lacks=lacks,
            new_slot=new_slot(lacks, data["holds"] or TRUTH, data["unit"]) if lacks else None,
            because=data["because"],
            source=Origin.MODEL.value,
        )

    def check(self, question: MisfitQuestion, answer: Misfit) -> list[str]:
        knowledge = question.knowledge
        if answer.instead:
            slots = knowledge.slots(knowledge.kind(answer.instead))
            against = [
                f"A {answer.instead} does not explain it either, since its {slot} is {slots[slot]}."
                for slot, value in question.odd.items()
                if slot in slots and knowledge.procedures.is_odd(slots[slot], value)
            ]
            return against
        return slot_problems(knowledge, question.name, answer.new_slot) if answer.new_slot else []
