"""
The contracts for everything a language model is asked about frames.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import typing
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.applicable_states import APPLICABLE_STATES, explained
from kr_systems.knowledge_systems.frames.frame_classes.background import COMMON_SENSE, Trait
from kr_systems.knowledge_systems.frames.frame_classes.elsewhere import without_what_is_elsewhere
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item, Surface
from kr_systems.knowledge_systems.frames.frame_classes.events import EventDescription
from kr_systems.knowledge_systems.frames.frame_classes.expressions import ExpressionError, paths
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.generated import ActionDescription, GeneratedAction, Goal, NewSlot
from kr_systems.knowledge_systems.frames.frame_classes.movements import MOVEMENTS, PLACES, Movement
from kr_systems.knowledge_systems.frames.frame_classes.naming import CAMEL_CASE, class_name
from kr_systems.knowledge_systems.frames.frame_classes.parts import Part, PartOf
from kr_systems.knowledge_systems.frames.frame_classes.records import json_schema, pack, unpack
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import ScenarioDescription, SetTable
from kr_systems.knowledge_systems.frames.frame_classes.scenes import SceneDescription
from kr_systems.knowledge_systems.frames.frame_classes.situations import SituationDescription
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value
from kr_systems.knowledge_systems.frames.frame_classes.states import StateDescription
from kr_systems.knowledge_systems.frames.frame_classes.stories import StoryDescription
from kr_systems.knowledge_systems.frames.knowledge.base import Default, Description, KnowledgeBase, Origin
from kr_systems.knowledge_systems.frames.knowledge.checks import (
    check_actions,
    check_background,
    check_event,
    check_kinds,
    check_scenario,
    check_scene,
    check_situation,
    check_slot,
    check_state,
    check_story,
    describable_slots,
    role_kinds,
)
from kr_systems.knowledge_systems.frames.knowledge.storytelling import Happening, StoryMaker, in_words
from kr_systems.knowledge_systems.frames.language.contracts import Contract, record

AnyClass = typing.TypeVar("AnyClass", bound=type[Frame])


def in_order(knowledge: KnowledgeBase, frames: typing.Iterable[AnyClass]) -> list[AnyClass]:
    """
    Those written by hand first, and the others by name, so that a question does not depend on what happened to be
    learned first.
    """
    learned = {*knowledge.learned_kinds, *knowledge.learned_actions}
    return sorted(frames, key=lambda frame: (frame.__name__ in learned, frame.__name__ in learned and frame.__name__))


def list_records(known: dict[str, typing.Any], learned: typing.Collection[str]) -> str:
    """Descriptions of what is known, a line each, in the same sort of order."""
    names = sorted(known, key=lambda name: (name in learned, name in learned and name))
    return "\n".join(json.dumps(pack(known[name])) for name in names)


ENDS = "For a number, give under least and most what nine out of ten such things lie between."
RANGE = {"least": {"type": "number"}, "most": {"type": "number"}}
"""What only numbers have."""
APPLICABLE = {
    "applicable_states": {
        "type": "array",
        "items": {"type": "string", "enum": list(APPLICABLE_STATES)},
        "description": f"Which states apply to such things in a household, besides those of the parent. {explained()}",
    }
}


def default_from(item: dict[str, typing.Any]) -> Default:
    """A usual value as an answer has it."""
    value = item["value"]
    return Default(
        value=float(value) if isinstance(value, int) and not isinstance(value, bool) else value,
        confidence=float(item["confidence"]),
        because=item["because"],
        others=likeliest_first(item["others"]),
        **{end: float(item[end]) for end in RANGE if end in item},
    )


def likeliest_first(others: list[dict[str, typing.Any]]) -> tuple[tuple[str, float], ...]:
    """What else is usual, in an order that does not depend on how it was listed."""
    said = [(other["value"], float(other["confidence"])) for other in others]
    return tuple(sorted(said, key=lambda other: (-other[1], other[0])))


def list_kinds(knowledge: KnowledgeBase, kinds: list[type[Entity]]) -> str:
    return "\n".join(
        f"- {kind.__name__} ({kind.__base__.__name__}): {kind.description()} "
        + "; ".join(f"{s.name} = {s}" for s in knowledge.slots(kind).values() if not s.is_background)
        + list_background(knowledge, kind)
        for kind in in_order(knowledge, kinds)
    )


def as_purposes(said: typing.Iterable[str]) -> tuple[str, ...]:
    """What things are good for, always written in the same way."""
    return tuple(dict.fromkeys(" ".join(purpose.lower().split()) for purpose in said))


def purpose_problems(purposes: typing.Iterable[str]) -> list[str]:
    return [f"{purpose!r} is too long for a purpose." for purpose in purposes if not 0 < len(purpose) <= 40]


def list_background(knowledge: KnowledgeBase, frame: type[Frame]) -> str:
    """What is known of a frame besides, for decisions that come later."""
    known = [f"{s.name} = {s}" for s in knowledge.slots(frame).values() if s.is_background]
    return f" Background: {'; '.join(known)}." if known else ""


def list_slots_to_come(knowledge: KnowledgeBase) -> str:
    """Names that are taken, so that nobody calls the same thing by another one."""
    lines = []
    for slot in knowledge.slots_to_come():
        what = "true or false" if slot.yes_or_no else f"a number{f' in {slot.unit}' if slot.unit else ''}"
        lines.append(f"- {slot.name} of a {slot.kind}: {what}{', as it is at the moment' if slot.transient else ''}")
    return "\n".join(lines)


def with_slots_to_come(
    knowledge: KnowledgeBase, descriptions: tuple[ActionDescription, ...]
) -> tuple[ActionDescription, ...]:
    """The same with those slots among the new ones that have a name already and are used, for they were left out."""
    roles, declared, completed = {}, set(), []
    for description in descriptions:
        roles |= {role.name: role.kind for role in description.roles if knowledge.knows(role.kind)}
        declared |= {(slot.kind, slot.name) for slot in description.new_slots}
        used = {tuple(aspect.slot.split(".")) for aspect in (*description.before, *description.after)}
        for text in description.expressions:
            with contextlib.suppress(ExpressionError):  # the checks say what is wrong with it
                used |= {tuple(path) for path in paths(text)}
        missing = [
            slot
            for slot in knowledge.slots_to_come()
            if (slot.kind, slot.name) not in declared
            and any((role, slot.name) in used and knowledge.is_kind_of(kind, slot.kind) for role, kind in roles.items())
        ]
        declared |= {(slot.kind, slot.name) for slot in missing}
        completed.append(dataclasses.replace(description, new_slots=(*description.new_slots, *missing)))
    return tuple(completed)


def list_actions(knowledge: KnowledgeBase) -> str:
    lines = []
    for action in in_order(knowledge, knowledge.actions):
        roles = ", ".join(f"{role}: {kind.__name__}" for role, kind in role_kinds(action).items())
        expected = "; ".join(str(x) for x in knowledge.expectations(action))
        lines.append(
            f"- {action.__name__}({roles}): {action.description()} Expects: {expected or 'nothing'}."
            + list_background(knowledge, action)
        )
        if issubclass(action, GeneratedAction):  # these can be inherited from, so show every part
            lines.append(f"  Generated: {json.dumps(pack(action.described_by))}")
    return "\n".join(lines)


def list_movements() -> str:
    """What a step can be if it is no action by itself."""
    lines = [f"- {name}: {kind.description()}" for name, kind in MOVEMENTS.items() if kind is not Movement]
    return "\n".join([*lines, f"Each has the roles target, {', '.join(PLACES)}. Give those that matter."])


CLOSEST = (
    "Choose the closest parent, which is the most specific class that is true of every such thing."
)
WHY_HERE = {
    "why_here": {
        "type": "string",
        "description": "Only if the parent is not the class that its name points to, or if it is like none of the "
        "families of a very general parent: why, in a few words. Usually left out.",
    }
}



# Kinds of things -------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class KindQuestion:
    knowledge: KnowledgeBase
    name: str
    bound: type[Entity]
    """What it has to be, because of the role it plays."""

    @property
    def options(self) -> list[type[Entity]]:
        return in_order(self.knowledge, [kind for kind in self.knowledge.kinds if issubclass(kind, self.bound)])


class KindContract(Contract[KindQuestion, tuple[Description, ...]]):
    """A new kind, after a class between it and the known ones if that is missing."""

    may_be_outside = True
    beside = ("defaults", "serves", "traits")
    task = "Describe a new kind of thing by a parent class and by typical values for the slots that it inherits."
    rules = (
        "Values are defaults that hold unless something else is observed. Give each a confidence from 0 to 1, low "
        "for quantities that vary a lot. Leave out slots without a typical value.",
        ENDS,
        "If a value is far from that of similar classes, say why under because.",
        "Describe the kind in general, not one example of it.",
        CLOSEST,
        "Leave out what is just as it is for the parent. It is inherited.",
        "If the known classes lack one that this kind and others like it obviously belong to, describe that class too and give it the values they have in common.",
        "A location is the name of a known surface.",
        "Name a part only if something is done to it. A part has a "
        "class of its own, which it shares with the same parts of other things.",
        COMMON_SENSE,
    )

    def subject(self, question: KindQuestion) -> str:
        return question.name

    def background(self, question: KindQuestion) -> dict[str, str]:
        kinds = in_order(question.knowledge, question.knowledge.kinds)
        surfaces = [kind.__name__ for kind in kinds if Surface in kind.__mro__[1:]]
        return {
            "known_classes": list_kinds(question.knowledge, question.options),
            "known_surfaces": ", ".join(surfaces),
            "known_parts": list_kinds(question.knowledge, [k for k in question.knowledge.kinds if issubclass(k, Part)]),
        }

    def request(self, question: KindQuestion) -> str:
        return f"Describe the new kind {question.name}, a kind of {question.bound.__name__}."

    def schema(self, question: KindQuestion) -> dict[str, typing.Any]:
        knowledge = question.knowledge
        slots = [slot for kind in question.options for slot in describable_slots(knowledge, kind)]
        purposes = sorted({purpose for kind in knowledge.kinds for purpose in knowledge.purposes(kind)})
        described = {
            "summary": {"type": "string"},
            "serves": {
                "type": "array",
                "items": {"type": "string"},
                "description": "What it is good for. Things that serve the same purpose can replace each other, so use one of these where "
                f"it fits, and otherwise a few words of the same sort: {', '.join(purposes)}.",
            },
            "defaults": {
                "type": "array",
                "items": record(
                    slot={"type": "string", "enum": list(dict.fromkeys(slots))} if slots else {"type": "string"},
                    value={"anyOf": [{"type": "boolean"}, {"type": "number"}, {"type": "string"}]},
                    confidence={"type": "number"},
                    because={"type": "string", "description": "Why, in a few words, if it is unusual. Else empty."},
                    others={
                        "type": "array",
                        "items": record(value={"type": "string"}, confidence={"type": "number"}),
                        "description": "For a word such as a material: what else is usual. Else empty.",
                    },
                    optional=RANGE,
                ),
            },
            "parts": json_schema(tuple[PartOf, ...]),
            "traits": json_schema(tuple[Trait, ...]),
        }
        return record(
            parent={"type": "string", "enum": [kind.__name__ for kind in question.options]},
            between={
                "anyOf": [
                    record(
                        name={"type": "string", "description": "CamelCase, singular"}, **described, optional=APPLICABLE
                    ),
                    {"type": "null"},
                ],
                "description": "A missing class below the parent and above the new kind. Usually null.",
            },
            **described,
            optional=APPLICABLE | WHY_HERE,
        )

    def read(self, question: KindQuestion, data: dict) -> tuple[Description, ...]:
        between = data["between"]
        above = [self._description(between, between["name"], data["parent"])] if between else []
        return *above, self._description(data, question.name, between["name"] if between else data["parent"])

    def check(self, question: KindQuestion, answer: tuple[Description, ...]) -> list[str]:
        problems = check_kinds(question.knowledge, answer, question.name, question.bound)
        return problems + purpose_problems(purpose for description in answer for purpose in description.serves)

    def _description(self, data: dict, name: str, parent: str) -> Description:
        return Description(
            name=name,
            parent=parent,
            summary=data["summary"],
            origin=Origin.MODEL,
            defaults={item["slot"]: default_from(item) for item in data["defaults"]},
            serves=as_purposes(data["serves"]),
            applicable_states=tuple(data.get("applicable_states", ())),
            parts=unpack(tuple[PartOf, ...], data["parts"]),
            traits=without_what_is_elsewhere(unpack(tuple[Trait, ...], data["traits"])),
            why_here=data.get("why_here", ""),
        )


# Actions ---------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class ActionQuestion:
    knowledge: KnowledgeBase
    name: str | None
    """What it is called, or None if any action will do that reaches the goal."""
    goal: Goal | None
    instruction: str | None


class ActionContract(Contract[ActionQuestion, tuple[ActionDescription, ...]]):
    """A new action, after the more general one it is a special case of if that is missing."""

    may_be_outside = True
    beside = ("prepositions", "traits", "is_sign")
    task = (
        "Describe an action as a frame: its roles, what it expects, its usual steps, and how its things are "
        "before and after it. The robot works out by itself how it moves."
    )
    rules = (
        "Describe the action in general, not for one instruction. It is stored and used again.",
        "Expectations are what has to be true before it can be done. For each, name the action that makes it true, if "
        "there is one. List them in the order in which people see to them. Do not include earlier actions as "
        "steps: that the tool is in the hand is an expectation, repaired by PickingUp.",
        "The robot has to be where it acts: compare robot.location with the location of a thing, or with a surface.",
        "Steps are the one to four things that it usually consists of, in order. Each names a movement or a known "
        "action, who plays its roles, and in words what is meant. Take a known action if the step is just that, and "
        "otherwise the movement that comes closest.",
        "If the action is a special case of a known generated one, name that as its parent and give only what is "
        "different or added. If it is not, but others would share most of it, describe that general action first and "
        "make it the parent. The general action may have no steps if each special case is done in a different way.",
        "The frame before and the frame after are about the same slots. What the action changes is found by comparing "
        "them, so every slot in the frame after has to be in the frame before too, with null if it can hold anything. "
        "What the expectations say need not be repeated in the frame before.",
        "If the action is done to a part of a thing, such as its cap, give the part a role of its own, with the role "
        "of the whole as part_of.",
        "What fills a vessel is a Substance and not the vessel. If the action is done to it, give it a "
        "role of its own, beside the role of the vessel that it is in.",
        "Say only what is typical. A parameter is a typical measure that people would name, such as how much is poured "
        "or how long it takes. Angles, forces, speeds and anything that has to be calculated are no part of the frame.",
        "Add a new slot only for something the action depends on or changes, and give it to the most general class "
        "that has it. If it is among the slots with a name already, use that name, and leave it out of the new slots.",
        "Expressions are written over the names of the roles and parameters. They may use slots (target.weight), numbers, "
        "True, False, == != < <= > >=, and, or, not. They compare, and do not calculate.",
        COMMON_SENSE,
    )

    def subject(self, question: ActionQuestion) -> str:
        return question.name or str(question.goal)

    def background(self, question: ActionQuestion) -> dict[str, str]:
        return {
            "known_classes": list_kinds(question.knowledge, question.knowledge.kinds),
            "known_properties": list_slots_to_come(question.knowledge),
            "known_actions": list_actions(question.knowledge),
            "known_movements": list_movements(),
            "instruction": question.instruction or "",
        }

    def request(self, question: ActionQuestion) -> str:
        wanted = f"the action {question.name}" if question.name else "an action"
        if goal := question.goal:
            wanted += f", which has to make this true of its target, a {goal.kind}: {goal.slot} == {goal.value}"
        needed = " It is needed for the instruction." if question.instruction else ""
        return f"Describe {wanted}.{needed}"

    def schema(self, question: ActionQuestion) -> dict[str, typing.Any]:
        return record(
            actions={
                "type": "array",
                "items": json_schema(ActionDescription, leave_out=("origin", "formerly")),
                "description": "The action itself, and before it a missing more general one, if there should be.",
            }
        )

    def read(self, question: ActionQuestion, data: dict) -> tuple[ActionDescription, ...]:
        described = unpack(tuple[ActionDescription, ...], data["actions"])
        described = with_slots_to_come(question.knowledge, described)
        return tuple(dataclasses.replace(d, origin=Origin.MODEL.value) for d in described)

    def check(self, question: ActionQuestion, answer: tuple[ActionDescription, ...]) -> list[str]:
        return check_actions(question.knowledge, answer, question.name, question.goal)


@dataclass(frozen=True, kw_only=True)
class EventQuestion:
    knowledge: KnowledgeBase
    name: str
    clause: str


class EventContract(Contract[EventQuestion, EventDescription]):
    """What an event changes, and what somebody will want to be done about it."""

    may_be_outside = True
    beside = ("prepositions", "traits", "is_sign", "words")
    task = (
        "Describe what happens without the robot doing it: its roles, how its things are before and after it, and "
        "what people want to be true again afterwards."
    )
    rules = (
        "Describe the event in general, not this one case. It is stored and used again.",
        "The frame before and the frame after are about the same slots, and what the event changes is found by "
        "comparing them. Every slot under after or possible has to be under before too, with null if it can hold "
        "anything.",
        "What is under after is practically certain. What merely may have happened goes under possible, with how "
        "often it does for each kind of target. Give only what makes a difference to what has to be done.",
        "An expectation may read what is only possible. It is then checked again after somebody has looked.",
        "Expectations are what is normally put right after such an event, each with the action that does it. "
        "Leave them empty if nothing is.",
        "Add a new slot only for something the event changes, and give it to the most general class that has it.",
        "Expressions are written over the names of the roles and origin, and their slots, such as target.location.",
        COMMON_SENSE,
    )

    def subject(self, question: EventQuestion) -> str:
        return f"the event {question.name}"

    def background(self, question: EventQuestion) -> dict[str, str]:
        return {
            "known_classes": list_kinds(question.knowledge, question.knowledge.kinds),
            "known_actions": list_actions(question.knowledge),
            "known_events": list_records(question.knowledge.events, question.knowledge.learned_events),
            "what_was_said": question.clause,
        }

    def request(self, question: EventQuestion) -> str:
        return f"Describe the event {question.name}."

    def schema(self, question: EventQuestion) -> dict[str, typing.Any]:
        return json_schema(EventDescription, leave_out=("origin", "part_of", "fits"))

    def read(self, question: EventQuestion, data: dict) -> EventDescription:
        return dataclasses.replace(unpack(EventDescription, data), origin=Origin.MODEL.value)

    def check(self, question: EventQuestion, answer: EventDescription) -> list[str]:
        return check_event(question.knowledge, answer, question.name)


@dataclass(frozen=True, kw_only=True)
class FillerQuestion:
    knowledge: KnowledgeBase
    action: type[Action]
    role: str
    instruction: str


class FillerContract(Contract[FillerQuestion, str | None]):
    """What usually plays a role that an instruction leaves open."""

    task = "Say what usually plays a role that an instruction leaves open."
    rules = (
        "Give a CamelCase class name, known or new, or null if it is unclear.",
        "Be as specific as the instruction lets you be.",
    )

    def subject(self, question: FillerQuestion) -> str:
        return f"the {question.role} of {question.action.__name__}"

    def background(self, question: FillerQuestion) -> dict[str, str]:
        kinds = [k for k in question.knowledge.kinds if issubclass(k, self._kind(question))]
        return {"known_classes": list_kinds(question.knowledge, kinds), "instruction": question.instruction}

    def request(self, question: FillerQuestion) -> str:
        kind = self._kind(question).__name__
        return f"Which kind of {kind} usually plays the role {question.role} of {question.action.__name__} here?"

    def schema(self, question: FillerQuestion) -> dict[str, typing.Any]:
        return record(filler={"type": ["string", "null"]})

    def read(self, question: FillerQuestion, data: dict) -> str | None:
        return class_name(data["filler"]) if data["filler"] else None

    def check(self, question: FillerQuestion, answer: str | None) -> list[str]:
        valid = answer is None or CAMEL_CASE.fullmatch(answer)
        return [] if valid else [f"{answer!r} is not a CamelCase name."]

    def _kind(self, question: FillerQuestion) -> type:
        return role_kinds(question.action)[question.role]


# End states and looks --------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class TableQuestion:
    knowledge: KnowledgeBase
    occasion: str


class TableContract(Contract[TableQuestion, ScenarioDescription]):
    """What a table looks like once it is set for some meal."""

    may_be_outside = True
    beside = ("traits",)
    task = "Describe what a table looks like once it is set for a meal."
    rules = (
        "Say only how it should be in the end, not how to get there.",
        "Keep to what most people would expect and what an ordinary household has.",
        "Every position holds one thing that a robot can pick up with one hand.",
        "Use known classes where they fit, and a new CamelCase name otherwise.",
        COMMON_SENSE,
    )

    def subject(self, question: TableQuestion) -> str:
        return f"a table for {question.occasion}"

    def background(self, question: TableQuestion) -> dict[str, str]:
        knowledge = question.knowledge
        examples = "\n".join(
            f"- {s.occasion}: each person {s.setting.layout}; shared {list(s.shared)}"
            for s in knowledge.scenarios
            if issubclass(s, SetTable)
        )
        items = [kind for kind in knowledge.kinds if issubclass(kind, Item)]
        return {"known_classes": list_kinds(knowledge, items), "known_tables": examples}

    def request(self, question: TableQuestion) -> str:
        return f"Describe the table set for {question.occasion}."

    def schema(self, question: TableQuestion) -> dict[str, typing.Any]:
        return json_schema(ScenarioDescription, leave_out=("origin",))

    def read(self, question: TableQuestion, data: dict) -> ScenarioDescription:
        return dataclasses.replace(unpack(ScenarioDescription, data), origin=Origin.MODEL.value)

    def check(self, question: TableQuestion, answer: ScenarioDescription) -> list[str]:
        return check_scenario(question.knowledge, answer, question.occasion)


@dataclass(frozen=True, kw_only=True)
class StateQuestion:
    knowledge: KnowledgeBase
    word: str


class StateContract(Contract[StateQuestion, StateDescription]):
    """What has to hold in a room for it to be as somebody wants it."""

    may_be_outside = True
    beside = ("traits",)
    task = "Describe what has to hold in a room for it to be as somebody wants it."
    rules = (
        "Say only how it should be, as rules about everything of some kind that is in the room, not how to get there.",
        "Keep to what most people would expect. Two or three rules are usually enough.",
        "A rule about the place of a thing compares target.location with home, which is where it is usually kept, or "
        "with a slot of the state, if such things then belong elsewhere.",
        "If it is about how two things are to each other, such as clean ones that do not stand among used ones, name "
        "the class of the second one as the partner.",
        "If it is a known state with something added or changed, make that its parent and say only what is different.",
        "Every rule has the action that puts it right, a known one where possible.",
        "Add a new slot only for something that no class has yet and that can be seen.",
        COMMON_SENSE,
    )

    def subject(self, question: StateQuestion) -> str:
        return f"a room that is {question.word}"

    def background(self, question: StateQuestion) -> dict[str, str]:
        knowledge = question.knowledge
        return {
            "known_classes": list_kinds(knowledge, knowledge.kinds),
            "known_actions": list_actions(knowledge),
            "known_states": list_records(knowledge.states, knowledge.learned_states),
        }

    def request(self, question: StateQuestion) -> str:
        return f"Describe what makes a room {question.word}, or ready for it."

    def schema(self, question: StateQuestion) -> dict[str, typing.Any]:
        return json_schema(StateDescription, leave_out=("origin",))

    def read(self, question: StateQuestion, data: dict) -> StateDescription:
        return dataclasses.replace(unpack(StateDescription, data), origin=Origin.MODEL.value)

    def check(self, question: StateQuestion, answer: StateDescription) -> list[str]:
        return check_state(question.knowledge, answer, question.word)


@dataclass(frozen=True, kw_only=True)
class SituationQuestion:
    knowledge: KnowledgeBase
    clues: tuple[str, ...]


class SituationContract(Contract[SituationQuestion, SituationDescription]):
    """What may be going on in a room that no known situation explains."""

    may_be_outside = True
    beside = ("traits",)
    task = "Describe what is going on in a room, so that the robot recognises it the next time."
    rules = (
        "Describe the sort of situation that people would know by name, and not this single case.",
        "A terminal is something that can be seen: a thing, a person or a surface, where it is, and what it is like.",
        "If things only belong to the situation when they go together, say so with a relation between the two terminals.",
        "Explain the clues first. Then add what else is usually there, and what is typically missing.",
        "Make it a special case of a known situation if it is one. Then give only what is new.",
        "Add a new slot only for something that no class has yet and that can be seen.",
        COMMON_SENSE,
    )

    def subject(self, question: SituationQuestion) -> str:
        return "what is going on"

    def background(self, question: SituationQuestion) -> dict[str, str]:
        knowledge = question.knowledge
        return {
            "known_classes": list_kinds(knowledge, knowledge.kinds),
            "known_states": ", ".join(knowledge.states),
            "known_situations": list_records(knowledge.situations, knowledge.learned_situations),
            "clues": "\n".join(f"- {clue}" for clue in question.clues),
        }

    def request(self, question: SituationQuestion) -> str:
        return "No known situation explains these clues. Describe the one that most likely does."

    def schema(self, question: SituationQuestion) -> dict[str, typing.Any]:
        return json_schema(SituationDescription, leave_out=("origin",))

    def read(self, question: SituationQuestion, data: dict) -> SituationDescription:
        return dataclasses.replace(unpack(SituationDescription, data), origin=Origin.MODEL.value)

    def check(self, question: SituationQuestion, answer: SituationDescription) -> list[str]:
        return check_situation(question.knowledge, answer)


@dataclass(frozen=True, kw_only=True)
class StoryQuestion:
    knowledge: KnowledgeBase
    run: tuple[Happening, ...]


class StoryContract(Contract[StoryQuestion, StoryDescription]):
    """The story behind something that happened several times in the same order."""

    beside = ("traits",)
    task = "Describe what usually happens one after another, so that the robot knows what comes next."
    rules = (
        "Describe the sort of story that people would know by name, and not this single case.",
        "Every stage is a known situation, event, action or end state. What was seen has to be among them, in the "
        "same order. Add what usually happens before, between and after, as far as there is a frame for it.",
        "Say what goes through the story: a role of the story is filled by the same thing in every stage that shares "
        "it.",
        "Make it a special case of a known story if it is one. Then give only the stages that are different.",
        COMMON_SENSE,
    )

    def subject(self, question: StoryQuestion) -> str:
        return "what usually happens one after another"

    def background(self, question: StoryQuestion) -> dict[str, str]:
        knowledge = question.knowledge
        return {
            "known_classes": list_kinds(knowledge, knowledge.kinds),
            "known_actions": list_actions(knowledge),
            "known_events": list_records(knowledge.events, knowledge.learned_events),
            "known_states": "\n".join(f"{s.class_name}: {s.summary}" for s in knowledge.states.values()),
            "known_situations": list_records(knowledge.situations, knowledge.learned_situations),
            "known_stories": list_records(knowledge.stories, knowledge.learned_stories),
            "what_happened": "\n".join(f"- {line}" for line in in_words(question.run)),
        }

    def request(self, question: StoryQuestion) -> str:
        return "This happened several times in this order, the last time like that. Describe the story behind it."

    def schema(self, question: StoryQuestion) -> dict[str, typing.Any]:
        return json_schema(StoryDescription, leave_out=("origin",))

    def read(self, question: StoryQuestion, data: dict) -> StoryDescription:
        return dataclasses.replace(unpack(StoryDescription, data), origin=Origin.MODEL.value)

    def check(self, question: StoryQuestion, answer: StoryDescription) -> list[str]:
        problems = check_story(question.knowledge, answer)
        if not problems and not StoryMaker(knowledge=question.knowledge).covers(answer, question.run):
            problems.append("What was seen has to be among the stages, in the same order.")
        return problems


@dataclass(frozen=True, kw_only=True)
class SameQuestion:
    knowledge: KnowledgeBase
    name: str
    other: str


class SameContract(Contract[SameQuestion, bool | None]):
    """Whether two frames are two names for one thing."""

    task = "Say whether two frames are only two names for the same, so that nothing is kept twice."
    rules = (
        "Two frames are the same if people would use one for the other in any task, whatever word they prefer.",
        "They are not the same if one is a special case of the other, or is used for something else.",
        "Answer null if that depends on the household.",
    )

    def subject(self, question: SameQuestion) -> str:
        return f"whether {question.name} is the same as {question.other}"

    def background(self, question: SameQuestion) -> dict[str, str]:
        knowledge, names = question.knowledge, (question.name, question.other)
        if knowledge.knows(question.name):
            return {"frame": list_kinds(knowledge, [knowledge.kind(name) for name in names])}
        described = [knowledge.learned_actions.get(name) or knowledge.events[name] for name in names]
        return {"frame": "\n".join(json.dumps(pack(description)) for description in described)}

    def request(self, question: SameQuestion) -> str:
        return f"Are {question.name} and {question.other} two names for the same?"

    def schema(self, question: SameQuestion) -> dict[str, typing.Any]:
        return record(same={"type": ["boolean", "null"]})

    def read(self, question: SameQuestion, data: dict) -> bool | None:
        return data["same"]

    def check(self, question: SameQuestion, answer: bool | None) -> list[str]:
        return []


@dataclass(frozen=True, kw_only=True)
class MeaningQuestion:
    knowledge: KnowledgeBase
    word: str
    names: tuple[str, ...]


class MeaningContract(Contract[MeaningQuestion, str | None]):
    """Whether a word is only another name for something that there is a frame for, asked before a new one is made."""

    task = "Say which of the things and actions that the robot knows a word means."
    rules = (
        "Name a frame only if people use the word for the very same.",
        "Answer null if the word means a special sort of it, something similar, or something else. It then gets a frame "
        "of its own.",
        "Answer null if you are not sure.",
    )

    def subject(self, question: MeaningQuestion) -> str:
        return f"what {question.word} means"

    def background(self, question: MeaningQuestion) -> dict[str, str]:
        return {"known_frames": ", ".join(question.names)}

    def request(self, question: MeaningQuestion) -> str:
        return f"Is {question.word} only another name for one of the known frames, and for which?"

    def schema(self, question: MeaningQuestion) -> dict[str, typing.Any]:
        return record(frame={"anyOf": [{"type": "string"}, {"type": "null"}]})

    def read(self, question: MeaningQuestion, data: dict) -> str | None:
        return data["frame"]

    def check(self, question: MeaningQuestion, answer: str | None) -> list[str]:
        known = answer is None or answer in question.names
        return [] if known else [f"{answer} is none of the known frames. Name one of them exactly, or answer null."]


@dataclass(frozen=True, kw_only=True)
class LooksQuestion:
    knowledge: KnowledgeBase
    features: dict[str, Value]

    @property
    def options(self) -> list[type[Entity]]:
        known = [kind for kind in self.knowledge.kinds if issubclass(kind, Item) and kind is not Item]
        return in_order(self.knowledge, known)


class LooksContract(Contract[LooksQuestion, str | None]):
    """Which known kind something is that no frame fits."""

    task = "Say which known class something is, going by what was measured."
    rules = ("Answer null unless one of the known classes is clearly more likely than the others.",)

    def subject(self, question: LooksQuestion) -> str:
        return "something unfamiliar"

    def background(self, question: LooksQuestion) -> dict[str, str]:
        measured = "\n".join(f"{name} = {value}" for name, value in question.features.items())
        return {"known_classes": list_kinds(question.knowledge, question.options), "measured": measured}

    def request(self, question: LooksQuestion) -> str:
        return "Which of the known classes is this?"

    def schema(self, question: LooksQuestion) -> dict[str, typing.Any]:
        names = [kind.__name__ for kind in question.options]
        return record(kind={"anyOf": [{"type": "string", "enum": names}, {"type": "null"}]})

    def read(self, question: LooksQuestion, data: dict) -> str | None:
        return data["kind"]


# Rooms, properties and background --------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class SceneQuestion:
    knowledge: KnowledgeBase
    name: str | None
    """What somebody called it, or None."""
    surfaces: tuple[str, ...]
    """What is in it."""


class SceneContract(Contract[SceneQuestion, SceneDescription]):
    """A sort of room that no frame describes."""

    may_be_outside = True
    beside = ("traits", "storage")
    task = "Describe a sort of room, so that the robot recognises it by what is in it."
    rules = (
        "Describe such rooms in general, and not this single one.",
        "Under surfaces, give what things are put on in such a room, those that tell it from other rooms first. Use "
        "known classes where they fit.",
        "Under storage, name whole classes of things only if they are kept in one place there.",
        COMMON_SENSE,
    )

    def subject(self, question: SceneQuestion) -> str:
        return f"the room {question.name}" if question.name else "this sort of room"

    def background(self, question: SceneQuestion) -> dict[str, str]:
        knowledge = question.knowledge
        rooms = [
            f"- {name}: {room.description()} Surfaces: {', '.join(room.usual_surfaces)}."
            + list_background(knowledge, room)
            for name, room in knowledge.scenes.items()
        ]
        return {
            "known_classes": list_kinds(knowledge, [k for k in knowledge.kinds if issubclass(k, Item | Surface)]),
            "known_rooms": "\n".join(rooms),
            "what_was_said": ", ".join(question.surfaces),
        }

    def request(self, question: SceneQuestion) -> str:
        wanted = f"the sort of room called {question.name}" if question.name else "the sort of room this most likely is"
        return f"Describe {wanted}."

    def schema(self, question: SceneQuestion) -> dict[str, typing.Any]:
        return json_schema(SceneDescription, leave_out=("origin",))

    def read(self, question: SceneQuestion, data: dict) -> SceneDescription:
        return dataclasses.replace(unpack(SceneDescription, data), origin=Origin.MODEL.value)

    def check(self, question: SceneQuestion, answer: SceneDescription) -> list[str]:
        return check_scene(question.knowledge, answer, question.name, question.surfaces)


@dataclass(frozen=True, kw_only=True)
class SlotQuestion:
    knowledge: KnowledgeBase
    name: str
    kind: str
    """What it was said of."""


class SlotContract(Contract[SlotQuestion, NewSlot | None]):
    """What to make of something that a thing is said to be, and that no frame mentions."""

    may_be_outside = True
    task = "Say what to make of something that a thing is said to be, and that no frame mentions."
    rules = (
        "Give the slot to the most general known class that it can be true of.",
        "It is a sign if it is out of the ordinary, so that somebody who comes in would ask what is going on.",
        "Answer null if it says nothing that could ever matter to a household.",
    )

    def subject(self, question: SlotQuestion) -> str:
        return f"what it means that something is {question.name}"

    def background(self, question: SlotQuestion) -> dict[str, str]:
        knowledge = question.knowledge
        lineage = [k for k in knowledge.kind(question.kind).lineage() if issubclass(k, Entity)]
        return {"known_classes": list_kinds(knowledge, lineage), "known_signs": ", ".join(knowledge.signs())}

    def request(self, question: SlotQuestion) -> str:
        return f"A {question.kind} is reported to be {question.name}. Describe that as a yes-or-no slot."

    def schema(self, question: SlotQuestion) -> dict[str, typing.Any]:
        return record(slot={"anyOf": [json_schema(NewSlot), {"type": "null"}]})

    def read(self, question: SlotQuestion, data: dict) -> NewSlot | None:
        return unpack(NewSlot, data["slot"]) if data["slot"] else None

    def check(self, question: SlotQuestion, answer: NewSlot | None) -> list[str]:
        return check_slot(question.knowledge, answer, question.name, question.kind) if answer else []


@dataclass(frozen=True, kw_only=True)
class BackgroundQuestion:
    knowledge: KnowledgeBase
    frame: str


class BackgroundContract(Contract[BackgroundQuestion, tuple[Trait, ...]]):
    """What else people know about something that there is a frame for."""

    is_separable = True
    task = "Say what else people know about something that has a frame."
    rules = (
        COMMON_SENSE,
        "Do not repeat what the frame has already. Give each a confidence from 0 to 1.",
    )

    def subject(self, question: BackgroundQuestion) -> str:
        return f"what else is known of {question.frame}"

    def background(self, question: BackgroundQuestion) -> dict[str, str]:
        knowledge = question.knowledge
        frame = knowledge.any_frame(question.frame)
        slots = "; ".join(f"{s.name} = {s}" for s in knowledge.slots(frame).values())
        used = {(s.name, s.unit or "") for every in knowledge.learned_slots.values() for s in every if s.is_background}
        names = ", ".join(f"{name} in {unit}" if unit else name for name, unit in sorted(used))
        family = " < ".join(k.__name__ for k in frame.lineage())
        return {"frame": f"{family}: {frame.description()} {slots}", "known_background_slots": names}

    def request(self, question: BackgroundQuestion) -> str:
        return f"What else do people know about {question.frame}?"

    def schema(self, question: BackgroundQuestion) -> dict[str, typing.Any]:
        return record(traits=json_schema(tuple[Trait, ...]))

    def read(self, question: BackgroundQuestion, data: dict) -> tuple[Trait, ...]:
        return without_what_is_elsewhere(unpack(tuple[Trait, ...], data["traits"]))

    def check(self, question: BackgroundQuestion, answer: tuple[Trait, ...]) -> list[str]:
        return check_background(question.knowledge, question.frame, answer)
