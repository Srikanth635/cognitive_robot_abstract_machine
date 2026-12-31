"""
A new thing in seven short questions instead of a long one.  Each has a form of its own, is shown what was answered
before, and is about one topic of :mod:`~kr_systems.knowledge_systems.frames.knowledge.topics`.  The first three are asked at once, because
nothing can be done with a thing before.  The others wait until there is time.
"""

from __future__ import annotations

import abc
import dataclasses
import typing
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.background import Trait
from kr_systems.knowledge_systems.frames.frame_classes.elsewhere import without_what_is_elsewhere
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item, Surface, Vessel
from kr_systems.knowledge_systems.frames.frame_classes.hints import Advice, Enquiry
from kr_systems.knowledge_systems.frames.frame_classes.looks import Cue
from kr_systems.knowledge_systems.frames.frame_classes.naming import snake_case
from kr_systems.knowledge_systems.frames.frame_classes.parts import Part, PartOf
from kr_systems.knowledge_systems.frames.frame_classes.records import json_schema, unpack
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot
from kr_systems.knowledge_systems.frames.frame_classes.values import choices
from kr_systems.knowledge_systems.frames.knowledge.base import Description, KnowledgeBase, Origin
from kr_systems.knowledge_systems.frames.knowledge.checks import check_kinds, check_told, describable_slots
from kr_systems.knowledge_systems.frames.knowledge.known_parts import names_of_parts
from kr_systems.knowledge_systems.frames.knowledge.placing import family_towards
from kr_systems.knowledge_systems.frames.knowledge.plausibility import impossible_together
from kr_systems.knowledge_systems.frames.knowledge.topics import Told, Topic
from kr_systems.knowledge_systems.frames.language.contracts import Contract, record
from kr_systems.knowledge_systems.frames.writing.questions import (
    APPLICABLE,
    CLOSEST,
    ENDS,
    RANGE,
    WHY_HERE,
    as_purposes,
    default_from,
    in_order,
    list_background,
    list_kinds,
    purpose_problems,
)

NOTHING_OF_IT = "none"
"""The word of a list that says that there is no such thing."""
EVEN = 0.5
"""What more than half of them have is usual."""
CHANCE = {"type": "number", "description": "0 to 1, how often that is so."}
WHY = {"type": "string", "description": "Why, in a few words."}


# What kind of thing it is ------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class Family:
    """The place of a new kind among the known ones."""

    between: Description | None
    """A class that was missing above it."""
    parent: str
    summary: str
    like: str | None
    """The known kind that is most like it."""
    difference: str
    why_here: str = ""
    """What speaks for the parent if there seems to be a closer one."""


@dataclass(frozen=True, kw_only=True)
class FamilyQuestion:
    knowledge: KnowledgeBase
    name: str
    bound: type[Entity]
    """What it has to be, because of the role it plays."""

    @property
    def options(self) -> list[type[Entity]]:
        return in_order(self.knowledge, [kind for kind in self.knowledge.kinds if issubclass(kind, self.bound)])


class FamilyContract(Contract[FamilyQuestion, Family]):
    may_be_outside = True
    more_voices = 2
    beside = ("like",)
    task = "Say what kind of thing something is, among the classes that there are."
    rules = (
        CLOSEST,
        "If the known classes lack one that this kind and others like it obviously belong to, give that class too.",
    )

    def subject(self, question: FamilyQuestion) -> str:
        return question.name

    def background(self, question: FamilyQuestion) -> dict[str, str]:
        lines = [f"- {k.__name__} ({k.__base__.__name__}): {k.description()}" for k in question.options]
        return {"known_classes": "\n".join(lines)}

    def request(self, question: FamilyQuestion) -> str:
        return f"What kind of {question.bound.__name__} is a {question.name}, and which known class is most like it?"

    def schema(self, question: FamilyQuestion) -> dict[str, typing.Any]:
        names = [kind.__name__ for kind in question.options]
        return record(
            parent={"type": "string", "enum": names},
            between={
                "anyOf": [record(name={"type": "string"}, summary={"type": "string"}), {"type": "null"}],
                "description": "A missing class below the parent and above the new kind, CamelCase. Usually null.",
            },
            summary={"type": "string", "description": "What such a thing is, in a sentence."},
            like={"anyOf": [{"type": "string", "enum": names}, {"type": "null"}]},
            difference={"type": "string", "description": "What sets it apart from that, in a few words. Else empty."},
            optional=WHY_HERE,
        )

    def read(self, question: FamilyQuestion, data: dict) -> Family:
        above = data["between"]
        between = above and Description(
            name=above["name"], parent=data["parent"], summary=above["summary"], origin=Origin.MODEL
        )
        parent = above["name"] if above else data["parent"]
        if not above and not data.get("why_here") and data["like"]:
            parent = family_towards(question.knowledge, parent, data["like"])
        said = {name: data[name] for name in ("summary", "like", "difference")}
        return Family(between=between, parent=parent, why_here=data.get("why_here", ""), **said)

    def check(self, question: FamilyQuestion, answer: Family) -> list[str]:
        new = Description(
            name=question.name,
            parent=answer.parent,
            summary=answer.summary,
            origin=Origin.MODEL,
            why_here=answer.why_here,
        )
        descriptions = (answer.between, new) if answer.between else (new,)
        return check_kinds(question.knowledge, descriptions, question.name, question.bound)


def check_ranking(answer: tuple[tuple[str, float], ...], what: str) -> list[str]:
    """What is wrong with up to four names, each with how often that is so."""
    names = [name for name, _ in answer]
    problems = [f"{name} is named twice." for name in dict.fromkeys(names) if names.count(name) > 1]
    problems += [f"The confidence for {name} has to be from 0 to 1." for name, sure in answer if not 0 <= sure <= 1]
    return problems + ([f"Name at most four {what}."] if len(answer) > 4 else [])


# Where else it is kept -----------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class PlacesQuestion:
    """About a thing whose usual places are not there."""

    knowledge: KnowledgeBase
    name: str
    usual: tuple[str, ...]

    @property
    def options(self) -> list[type[Entity]]:
        """The places that things are put in on purpose, except those that were ruled out."""
        kinds = [kind for kind in self.knowledge.kinds if issubclass(kind, Surface) and kind is not Surface]
        return in_order(self.knowledge, [k for k in kinds if k.keeps_things and k.__name__ not in self.usual])


class PlacesContract(Contract[PlacesQuestion, tuple[tuple[str, float], ...]]):
    """The second-best places for a thing, the best first."""

    task = "Say where else a thing is kept if its usual places are not there."
    rules = (
        "Name at most four places, the most usual first.",
        "Name only places where people keep it between uses, and not where it is used or washed.",
        "Leave out a place where it would spoil, do harm or be out of reach.",
    )

    def subject(self, question: PlacesQuestion) -> str:
        return question.name

    def background(self, question: PlacesQuestion) -> dict[str, str]:
        return {
            "known_surfaces": "\n".join(f"- {kind.__name__}: {kind.description()}" for kind in question.options),
            "frame": f"{question.name}: {question.knowledge.kind(question.name).description()}",
        }

    def request(self, question: PlacesQuestion) -> str:
        usual = " or ".join(question.usual)
        return f"A {question.name} is usually kept here: {usual}. Where do people keep it if they have no {usual}?"

    def schema(self, question: PlacesQuestion) -> dict[str, typing.Any]:
        names = [kind.__name__ for kind in question.options]
        place = record(place={"type": "string", "enum": names}, confidence=CHANCE)
        return record(places={"type": "array", "items": place})

    def read(self, question: PlacesQuestion, data: dict) -> tuple[tuple[str, float], ...]:
        return tuple((item["place"], float(item["confidence"])) for item in data["places"])

    def check(self, question: PlacesQuestion, answer: tuple[tuple[str, float], ...]) -> list[str]:
        return check_ranking(answer, "places")


@dataclass(frozen=True, kw_only=True)
class VesselsQuestion:
    """About a substance whose usual vessels are not there."""

    knowledge: KnowledgeBase
    name: str
    usual: tuple[str, ...]

    @property
    def options(self) -> list[type[Entity]]:
        kinds = [kind for kind in self.knowledge.kinds if issubclass(kind, Vessel) and kind is not Vessel]
        return in_order(self.knowledge, [kind for kind in kinds if kind.__name__ not in self.usual])


class VesselsContract(Contract[VesselsQuestion, tuple[tuple[str, float], ...]]):
    """What a substance is poured from if its usual vessels are not there, the best first."""

    task = "Say what else a substance is poured from if its usual vessels are not there."
    rules = (
        "Name at most four vessels, the most usual first.",
        "Name only vessels that people fill with it on purpose, to make, keep or serve it.",
        "Leave out a vessel that is made for something else, and one that would spoil it or do harm.",
        "If there is no such vessel, name none.",
    )

    def subject(self, question: VesselsQuestion) -> str:
        return question.name

    def background(self, question: VesselsQuestion) -> dict[str, str]:
        return {
            "known_vessels": "\n".join(f"- {kind.__name__}: {kind.description()}" for kind in question.options),
            "frame": f"{question.name}: {question.knowledge.kind(question.name).description()}",
        }

    def request(self, question: VesselsQuestion) -> str:
        usual = " or ".join(question.usual)
        return f"{question.name} is usually in this: {usual}. What do people pour it from if they have no {usual}?"

    def schema(self, question: VesselsQuestion) -> dict[str, typing.Any]:
        names = [kind.__name__ for kind in question.options]
        vessel = record(vessel={"type": "string", "enum": names}, confidence=CHANCE)
        return record(vessels={"type": "array", "items": vessel})

    def read(self, question: VesselsQuestion, data: dict) -> tuple[tuple[str, float], ...]:
        return tuple((item["vessel"], float(item["confidence"])) for item in data["vessels"])

    def check(self, question: VesselsQuestion, answer: tuple[tuple[str, float], ...]) -> list[str]:
        return check_ranking(answer, "vessels")


# One topic after another -------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class TopicQuestion:
    """About a kind of thing that has a frame, or is about to get one."""

    knowledge: KnowledgeBase
    name: str
    frame: type[Entity]
    """Its class, or that of its parent as long as it has none."""
    summary: str = ""
    like: str | None = None
    difference: str = ""
    told: Told = field(default_factory=Told)
    """What was answered so far and is in no frame yet."""

    @property
    def open_slots(self) -> dict[str, Slot]:
        """What there is no usual value for, or only that of a parent if the thing is new."""
        slots = describable_slots(self.knowledge, self.frame)
        if self.frame.__name__ != self.name:
            return slots
        return {name: slot for name, slot in slots.items() if self.knowledge.lacks(self.name, name)}

    def so_far(self) -> str:
        """Everything that is known, in one paragraph."""
        slots = self.knowledge.slots(self.frame)
        values = {n: str(s) for n, s in slots.items() if s.typical is not None and not s.transient}
        values |= {n: slots[n].describe(d.value) for n, d in self.told.defaults.items()}
        lines = [f"{self.name}: {self.summary or self.frame.description()}"]
        if self.like:
            lines.append(
                f"Most like a {self.like}, but {self.difference}." if self.difference else f"Like {self.like}."
            )
        lines.append("; ".join(f"{name} = {value}" for name, value in values.items()))
        lines += [f"It has a {part.name}, a {part.kind}." for part in self.told.parts]
        return "\n".join(filter(None, lines))


class TopicContract(Contract[TopicQuestion, Told]):
    """One short question.  Its answer is read and checked in the same way whatever it is about."""

    task = "Say what is usual for one kind of thing, about one topic only."
    topic: typing.ClassVar[Topic]
    asks: typing.ClassVar[str]
    """The question itself, with a place for the name."""

    def subject(self, question: TopicQuestion) -> str:
        return question.name

    def background(self, question: TopicQuestion) -> dict[str, str]:
        return {"so_far": question.so_far(), **self.also_known(question)}

    def also_known(self, question: TopicQuestion) -> dict[str, str]:
        return {}

    def request(self, question: TopicQuestion) -> str:
        return self.asks.format(name=question.name)

    def check(self, question: TopicQuestion, answer: Told) -> list[str]:
        return check_told(question.knowledge, question.name, question.frame, answer, self.topic)


class ValuesContract(TopicContract):
    """Usual values for a few slots, with what else is usual."""

    beside = ("others",)
    is_separable = True

    rules = (
        "Every slot in the list gets an answer. Null only if such a thing has no such thing at all, or if there is nothing usual. If it "
        "varies a lot, give the most usual value and a low confidence.",
        ENDS,
        "If a value is far from that of the class it is most like, say why under because.",
        "For a word, give under others what else is usual.",
    )

    @property
    @abc.abstractmethod
    def words(self) -> dict[str, tuple[str, ...]]:
        """What to choose from, for the slots that hold one of a few words."""

    def also_known(self, question: TopicQuestion) -> dict[str, str]:
        units = [f"- {n}{f' in {s.unit}' if s.unit else ''}" for n, s in self._slots(question).items()]
        choices = [f"- {name}: {', '.join(words)}" for name, words in self.words.items()]
        return {"known_slots": "\n".join(units), "known_words": "\n".join(choices)}

    def _slots(self, question: TopicQuestion) -> dict[str, Slot]:
        return {name: slot for name, slot in question.open_slots.items() if name in self.topic.slots}

    def schema(self, question: TopicQuestion) -> dict[str, typing.Any]:
        said = {}
        for name, slot in self._slots(question).items():
            kind = question.knowledge.value_type(question.frame, name)
            form = record(
                value={"type": {bool: "boolean", float: "number"}.get(kind, "string")},
                confidence=CHANCE,
                because={**WHY, "description": "Why, in a few words, if it is unusual. Else empty."},
                others={"type": "array", "items": record(value={"type": "string"}, confidence=CHANCE)},
                optional=RANGE if kind is float else None,
            )
            # there is a word for having none, or it is simply not true, and one way to say that is enough
            has_a_word = kind is bool or NOTHING_OF_IT in self.words.get(name, ())
            said[name] = form if has_a_word else {"anyOf": [form, {"type": "null"}]}
        return record(usual=record(**said))

    def read(self, question: TopicQuestion, data: dict) -> Told:
        return Told(defaults={name: default_from(said) for name, said in data["usual"].items() if said})


def parts_to_choose_from(knowledge: KnowledgeBase, frame: type[Entity]) -> dict[str, str | None]:
    """
    The kinds with what they are called, or None if no thing is known to have one.  Then it is called what the answer says, and so is a
    part as such, which comes last.  What is a mere slot of such a thing already, as in has_handle, is asked for there.
    """
    slots = describable_slots(knowledge, frame)
    names = names_of_parts(knowledge, Part.__name__)
    return {kind: name for kind, name in names.items() if f"has_{snake_case(kind)}" not in slots} | {Part.__name__: None}


class BuildContract(ValuesContract):
    topic = Topic.BUILD
    asks = (
        "How large and heavy is a usual {name}, what is it made of, and where is it kept? The width is its "
        "shorter extent across without a handle, and the length is its longest extent across with one."
    )
    words = {}

    def also_known(self, question: TopicQuestion) -> dict[str, str]:
        knowledge = question.knowledge
        kinds = in_order(knowledge, knowledge.kinds)
        materials = [kind.word() for kind in kinds if knowledge.is_kind_of(kind.__name__, "Material")]
        surfaces = [kind.__name__ for kind in kinds if Surface in kind.__mro__[1:]]
        return {
            **super().also_known(question),
            "known_materials": ", ".join(word for word in materials if word),
            "known_surfaces": ", ".join(surfaces),
        }

    def check(self, question: TopicQuestion, answer: Told) -> list[str]:
        problems = super().check(question, answer)
        sizes = {name: default.value for name, default in answer.defaults.items()}
        if not problems and (problem := impossible_together(sizes)):
            problems.append(problem)
        return problems


class ShapeContract(ValuesContract):
    topic = Topic.SHAPE
    beside = (*ValuesContract.beside, "called")
    rules = (
        *ValuesContract.rules,
        "Name a part only if people turn, open, press or take off just that while they use the thing. Most things have no such part. What "
        "never moves by itself is only a feature of its form, and none either.",
        "Take a known part only if it is literally that.",
    )
    asks = (
        "What form does a usual {name} have, on which side can one get at its inside, and does it have a handle? Which "
        "parts does it have that are moved or taken off when it is used?"
    )
    words = {slot: choices(slot) for slot in ("form", "open_at")}

    def also_known(self, question: TopicQuestion) -> dict[str, str]:
        knowledge = question.knowledge
        return {**super().also_known(question), "known_parts": ", ".join(parts_to_choose_from(knowledge, question.frame))}

    def schema(self, question: TopicQuestion) -> dict[str, typing.Any]:
        kinds = list(parts_to_choose_from(question.knowledge, question.frame))
        part = record(
            kind={"type": "string", "enum": kinds, "description": f"{Part.__name__} if none of the others says what it is."},
            called={"type": "string", "description": "snake_case, what it is to the whole."},
            confidence=CHANCE,
        )
        return record(**super().schema(question)["properties"], parts={"type": "array", "items": part})

    def read(self, question: TopicQuestion, data: dict) -> Told:
        names = parts_to_choose_from(question.knowledge, question.frame)
        parts = [
            PartOf(name=names[said["kind"]] or said["called"], kind=said["kind"], confidence=float(said["confidence"]))
            for said in sorted(data["parts"], key=lambda said: (said["kind"], said["called"]))
            if said["confidence"] > EVEN
        ]
        return super().read(question, data) + Told(parts=tuple(parts))


class AppearanceContract(ValuesContract):
    topic = Topic.LOOKS
    asks = (
        "What colour and finish does a usual {name} have? And what can be seen of it that tells something which cannot be seen?"
    )
    words = {slot: choices(slot) for slot in ("colour", "finish")}

    def also_known(self, question: TopicQuestion) -> dict[str, str]:
        known = [f"- {cue.sign}: {cue.slot} is {cue.value}" for cue in question.knowledge.cues.values()]
        return {**super().also_known(question), "known_signs": "\n".join(known)}

    def schema(self, question: TopicQuestion) -> dict[str, typing.Any]:
        signs = json_schema(tuple[Cue, ...], leave_out=("origin", "kind"))
        return record(**super().schema(question)["properties"], signs={**signs, "description": "New ones only."})

    def read(self, question: TopicQuestion, data: dict) -> Told:
        cues = tuple(Cue(**sign, kind=question.name, origin=Origin.MODEL.value) for sign in data["signs"])
        return super().read(question, data) + Told(cues=cues)


class UsesContract(TopicContract):
    topic = Topic.USES
    asks = "What is a usual {name} good for, what does it have that makes it so, and what is done to it?"
    rules = (
        "Use a known purpose where it fits, because things with the same purpose can replace each other.",
        "Under traits give what is needed for that and not known so far.",
        "Give the trait single_use if it is usually thrown away once it was used.",
    )

    def also_known(self, question: TopicQuestion) -> dict[str, str]:
        knowledge = question.knowledge
        purposes = sorted({purpose for kind in knowledge.kinds for purpose in knowledge.purposes(kind)})
        return {"known_purposes": ", ".join(purposes), "known_background": list_background(knowledge, question.frame).strip()}

    def schema(self, question: TopicQuestion) -> dict[str, typing.Any]:
        purpose = {"type": "string", "description": "A few words, as the known purposes are."}
        return record(
            purposes={"type": "array", "items": purpose}, traits=json_schema(tuple[Trait, ...]), optional=APPLICABLE
        )

    def read(self, question: TopicQuestion, data: dict) -> Told:
        return Told(
            serves=as_purposes(data["purposes"]),
            applicable_states=tuple(data.get("applicable_states", ())),
            traits=without_what_is_elsewhere(unpack(tuple[Trait, ...], data["traits"])),
        )

    def check(self, question: TopicQuestion, answer: Told) -> list[str]:
        return super().check(question, answer) + purpose_problems(answer.serves)


class MixedUpContract(TopicContract):
    topic = Topic.MIXED_UP
    asks = "If something looks like a {name} but one thing about it does not fit, what is it instead?"
    rules = ("Give only differences that can be seen or measured.",)

    def also_known(self, question: TopicQuestion) -> dict[str, str]:
        items = [kind for kind in question.knowledge.kinds if issubclass(kind, Item) and kind is not question.frame]
        return {"known_classes": list_kinds(question.knowledge, items)}

    def schema(self, question: TopicQuestion) -> dict[str, typing.Any]:
        advice = json_schema(tuple[Advice, ...], leave_out=("origin", "kind"))
        return record(advice=advice)

    def read(self, question: TopicQuestion, data: dict) -> Told:
        origin = Origin.MODEL.value
        return Told(advice=tuple(Advice(**item, kind=question.name, origin=origin) for item in data["advice"]))


class BeforeUseContract(TopicContract):
    topic = Topic.BEFORE_USE
    asks = "What does somebody careful find out about a {name} before it is used?"
    rules = (
        "Ask only for what changes from one such thing to the next and what does harm if nobody knows it.",
        "Use a known slot where one holds the answer.",
    )

    def also_known(self, question: TopicQuestion) -> dict[str, str]:
        knowledge = question.knowledge
        return {
            "known_slots": ", ".join(knowledge.slots(question.frame)),
            "known_actions": ", ".join(action.__name__ for action in in_order(knowledge, knowledge.actions)),
            "known_questions": "\n".join(enquiry.question for enquiry in knowledge.enquiries_about(question.name)),
        }

    def schema(self, question: TopicQuestion) -> dict[str, typing.Any]:
        return record(questions=json_schema(tuple[Enquiry, ...], leave_out=("origin", "kind")))

    def read(self, question: TopicQuestion, data: dict) -> Told:
        items = unpack(tuple[Enquiry, ...], [{**item, "kind": question.name} for item in data["questions"]])
        return Told(enquiries=tuple(dataclasses.replace(e, origin=Origin.MODEL.value) for e in items))


CONTRACTS: dict[Topic, TopicContract] = {
    contract.topic: contract()
    for contract in (
        BuildContract, ShapeContract, AppearanceContract, UsesContract, MixedUpContract,
        BeforeUseContract,
    )
}  # fmt: skip
"""Every topic but the first, which has to be answered before there is anything to ask about."""
