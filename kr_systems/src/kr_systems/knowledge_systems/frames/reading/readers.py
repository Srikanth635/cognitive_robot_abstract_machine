"""
Reading inputs.  A reader is told what there is to refer to, and answers in terms of actions,
roles, facts and events.  Nothing behind it sees the text, so it can be replaced by one
that reads something else, such as predicates or designators written down by a plan.
"""

from __future__ import annotations

import abc
import typing
from collections.abc import Collection
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.boundary.inputs import (
    EventInput,
    Input,
    InstructionInput,
    ScenarioInput,
    TextInput,
)
from kr_systems.knowledge_systems.frames.frame_classes.actions import Action, Navigating, PickingUp, Placing, Searching
from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import ContractError, FrameError, UnknownActionError
from kr_systems.knowledge_systems.frames.frame_classes.generated import ActionDescription
from kr_systems.knowledge_systems.frames.frame_classes.records import documented, json_schema, unpack
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import SetTable
from kr_systems.knowledge_systems.frames.frame_classes.states import RoomState
from kr_systems.knowledge_systems.frames.knowledge.checks import CAMEL_CASE, SNAKE_CASE, role_kinds
from kr_systems.knowledge_systems.frames.language.contracts import Contract, LanguageModel, ask
from kr_systems.knowledge_systems.frames.reading.instructions import in_known_words, read_instruction
from kr_systems.knowledge_systems.frames.reading.requests import (
    OR,
    Fact,
    Happened,
    NotRead,
    Part,
    Request,
    Unread,
    Wish,
    refuse_impossible,
)
from kr_systems.knowledge_systems.frames.reading.statements import read_event, read_scenario, sort_of

REQUESTABLE: tuple[type[Action], ...] = (Navigating, PickingUp, Placing, Searching)
"""The written actions that somebody may ask for.  The others only repair these."""
MOST_PEOPLE = 12


@dataclass(frozen=True, kw_only=True)
class Vocabulary:
    """What an instruction can refer to by name."""

    kinds: tuple[str, ...]
    surfaces: tuple[str, ...]
    """The map of the room."""
    occasions: tuple[str, ...]
    """For which a table is known."""
    generated: tuple[ActionDescription, ...] = ()
    """Known actions beyond the written ones."""
    events: dict[str, str] = field(default_factory=dict)
    """Known events, with what each is about."""
    states: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """Known ways for a room to be, with phrases that ask for each."""


class InputReader(abc.ABC):
    def read(self, given: Input, vocabulary: Vocabulary) -> list[Part]:
        """
        What is said, in order.

        :raises UnknownActionError: if it cannot be understood.
        :raises ContractError: if the reader broke its side of the contract.
        """
        parts = self._read(given, vocabulary)
        if problems := check_parts(parts):
            raise ContractError(" ".join(problems))
        refuse_impossible(parts)
        return parts

    @abc.abstractmethod
    def _read(self, given: Input, vocabulary: Vocabulary) -> list[Part]: ...

    def sort(self, given: TextInput, vocabulary: Vocabulary) -> Input:
        """Work out whether it is an instruction, a scenario or an event.  A reader that cannot tell takes orders."""
        return InstructionInput(given.text)


def check_parts(parts: list[Part]) -> list[str]:
    """What is wrong with what a reader returned, as sentences."""
    if not parts:
        return ["There must be at least one thing to do."]
    problems = []
    for part in parts:
        match part:
            case Request():
                name = part.action.__name__
                needed = set(role_kinds(part.action)) - {"robot"}
                if set(part.roles) != needed:
                    problems.append(f"{name} needs exactly these roles: {', '.join(sorted(needed))}.")
                kinds = [d.kind for d in part.roles.values()] + ([part.origin] if part.origin else [])
            case NotRead():
                continue
            case Unread():
                kinds = [part.action, *part.nouns.values()]
                if "" not in part.nouns:
                    problems.append(f"{part.action} needs a direct object, under an empty preposition.")
            case Wish():
                people = part.details.get("people", 1)
                if people != int(people) or not 1 <= people <= MOST_PEOPLE:
                    problems.append(f"A table can be set for 1 to {MOST_PEOPLE} people, not {people:g}.")
                words = part.occasion.split(OR) if part.occasion else []
                if not all(word.isalpha() and word.islower() for word in words):
                    problems.append(f"The occasion must be one word in lower case, not {part.occasion!r}.")
                kinds = [part.details["table"]] if "table" in part.details else []
            case Fact():
                kinds = [part.kind, *([part.value] if part.slot == "location" else [])]
                if not SNAKE_CASE.fullmatch(part.slot):
                    problems.append(f"{part.slot!r} is not a name for a slot.")
            case Happened():
                kinds = [part.event, *part.nouns.values()]
                if "" not in part.nouns:
                    problems.append(f"{part.event} needs something it happened to, under an empty preposition.")
        problems += [f"{kind!r} is not a CamelCase name." for kind in kinds if not CAMEL_CASE.fullmatch(kind)]
    return problems


SORTS: dict[str, type[Input]] = {kind.name: kind for kind in (InstructionInput, ScenarioInput, EventInput)}


class PatternReader(InputReader):
    """Knows a few sentence patterns, and takes other clauses apart by their prepositions."""

    PATTERNS: typing.ClassVar[dict[type[Input], typing.Callable[[str, Collection[str], Collection[str]], list[Part]]]] = {
        InstructionInput: read_instruction,
        ScenarioInput: read_scenario,
        EventInput: read_event,
    }

    def _read(self, given: Input, vocabulary: Vocabulary) -> list[Part]:
        text = in_known_words(given.text, vocabulary.states)
        return self.PATTERNS[type(given)](text, *self._names(vocabulary))

    @staticmethod
    def _names(vocabulary: Vocabulary) -> tuple[Collection[str], Collection[str]]:
        """Of all things and of all actions, whoever described them and whenever."""
        return (*vocabulary.kinds, *vocabulary.surfaces), {action.name for action in vocabulary.generated}

    def sort(self, given: TextInput, vocabulary: Vocabulary) -> Input:
        text = in_known_words(given.text, vocabulary.states)
        return SORTS[sort_of(text, *self._names(vocabulary))](given.text)


@dataclass(kw_only=True)
class InTurn(InputReader):
    """
    Several readers, of which the next one is only asked if there is something that the one before cannot read.  Sentence
    patterns always read the same in the same way, so with them first a model has less to guess.
    """

    readers: tuple[InputReader, ...]

    def _read(self, given: Input, vocabulary: Vocabulary) -> list[Part]:
        parts: list[Part] = []
        failure: FrameError | None = None
        for reader in self.readers:
            try:
                read = reader.read(given, vocabulary)
            except FrameError as problem:
                failure = failure or problem
                continue
            if not any(isinstance(part, NotRead) for part in read):
                return read
            parts = parts or read
        if not parts:
            raise failure
        return parts

    def sort(self, given: TextInput, vocabulary: Vocabulary) -> Input:
        return self.readers[0].sort(given, vocabulary)


# With a language model -------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class Mention:
    """A thing that takes part in an action."""

    role: str = documented(
        "For Navigating, PickingUp and Placing one of their roles. For any other action the preposition that "
        "introduces the thing, such as with or into, or an empty string for the direct object."
    )
    kind: str = documented("CamelCase class name in the singular. A known one if the word means that, else a new one.")
    is_definite: bool = documented("True if a certain one is meant, as with 'the'. False for any, as with 'a'.")
    number: float = documented("1, or 2, 3 and so on to tell several things of one kind apart.")


@dataclass(frozen=True, kw_only=True)
class ReadAction:
    name: str = documented("Navigating, PickingUp, Placing, or else the CamelCase gerund of the verb.")
    things: tuple[Mention, ...]
    origin: str | None = documented("For PickingUp and Placing: the surface the target is on now, if it is said.")


@dataclass(frozen=True, kw_only=True)
class ReadTable:
    """A set table that is wished for."""

    occasion: str | None = documented("The word for the meal, such as breakfast, or null if it is not said.")
    people: float | None = documented("For how many, or null if it is not said.")
    table: str | None = documented("Which one, as a class name, or null if it is not said.")
    with_guests: bool = documented("Whether it is for people who come to visit.", default=False)


@dataclass(frozen=True, kw_only=True)
class ReadFact:
    """How something is now."""

    kind: str = documented("CamelCase class name of the thing or surface, in the singular.")
    is_definite: bool = documented("True if a certain one is meant, as with 'the'.")
    slot: str = documented("location, present, or another known or new slot in snake_case, such as clean or open.")
    value: bool | float | str = documented(
        "For a location the class name of the surface, else a truth value or number."
    )


@dataclass(frozen=True, kw_only=True)
class ReadEvent:
    """What happened, whoever did it."""

    name: str = documented("A known event, or else the CamelCase gerund of the verb, e.g. Leaking.")
    things: tuple[Mention, ...] = documented("The role of each is the preposition that introduces it.")


@dataclass(frozen=True, kw_only=True)
class ReadPart:
    """Exactly one of these is given."""

    action: ReadAction | None
    table: ReadTable | None
    state: str | None = documented(
        "One word for how the room should be, such as tidy, or null. A known one if it means that. If it can mean "
        "several known ones, all of them, joined by ' or ', with the most general first."
    )
    fact: ReadFact | None
    event: ReadEvent | None


@dataclass(frozen=True, kw_only=True)
class Reading:
    unclear: str | None = documented("What to ask back if the instruction cannot be understood, otherwise null.")
    parts: tuple[ReadPart, ...] = documented("In the order in which they are to be done. Empty if it is unclear.")


@dataclass(frozen=True, kw_only=True)
class ReadingQuestion:
    given: Input
    vocabulary: Vocabulary


class ReadingContract(Contract[ReadingQuestion, Reading]):
    """An input in any words, as actions, end states, facts and events."""

    task = "Turn what a person says into a list of actions, end states, facts and events."
    rules = (
        "Say what is asked for, not how to do it. The robot plans by itself: bringing something somewhere is one "
        "Placing, without the PickingUp and Navigating that it takes.",
        "A table to be set is an end state, not an action. So is a hint at one, such as a meal for some people. How a "
        "whole room should be is one as well, and so is a complaint that it is not like that.",
        "What is the case is a fact, and what somebody or something did is an event. Do not add actions that would "
        "follow from them. The robot works that out.",
        "Do not fill in what was not said. The robot has its own defaults.",
        "Several things of one kind are several actions, with the numbers 1, 2 and so on. The same number of the "
        "same kind always means the same thing.",
        "Replace pronouns by what they stand for.",
        "People matter as far as they change what there is to do in the house. That guests come for a meal is a table "
        "to be set for them. What they wear, bring or celebrate is left out.",
        "If it makes no sense to a household robot, or could mean very different things, ask back.",
    )

    def subject(self, question: ReadingQuestion) -> str:
        return f"what is meant by {question.given.text!r}"

    def background(self, question: ReadingQuestion) -> dict[str, str]:
        words = question.vocabulary
        actions = [
            f"- {action.__name__}({', '.join(r for r in role_kinds(action) if r != 'robot')}): {action.description()}"
            for action in REQUESTABLE
        ]
        for described in words.generated:
            introduced = [f"{w or 'direct object'}: {r.name}" for r in described.roles for w in r.prepositions]
            actions.append(f"- {described.name} ({', '.join(introduced)}): {described.summary}")
        return {
            "known_actions": "\n".join(actions),
            "known_classes": ", ".join(words.kinds),
            "known_surfaces": ", ".join(words.surfaces),
            "known_occasions": ", ".join(words.occasions),
            "known_states": ", ".join(words.states),
            "known_events": "\n".join(f"- {name}: {summary}" for name, summary in words.events.items()),
            question.given.name: question.given.text,
        }

    def request(self, question: ReadingQuestion) -> str:
        return f"What does this {question.given.name} say?"

    def schema(self, question: ReadingQuestion) -> dict[str, typing.Any]:
        return json_schema(Reading)

    def read(self, question: ReadingQuestion, data: dict) -> Reading:
        return unpack(Reading, data)

    def check(self, question: ReadingQuestion, answer: Reading) -> list[str]:
        if answer.unclear:
            return []
        if any(sum(x is not None for x in vars(part).values()) != 1 for part in answer.parts):
            return ["Every part must have exactly one of action, table, state, fact and event."]
        return check_parts(self.parts(question, answer))

    def parts(self, question: ReadingQuestion, reading: Reading) -> list[Part]:
        written = {action.__name__: action for action in REQUESTABLE}
        parts: list[Part] = []
        for part in reading.parts:
            if part.table is not None:
                details = {"people": part.table.people, "table": part.table.table}
                given = {name: value for name, value in details.items() if value is not None}
                parts.append(
                    Wish(
                        scenario=SetTable,
                        occasion=part.table.occasion,
                        details=given,
                        with_guests=part.table.with_guests,
                    )
                )
            elif part.state is not None:
                parts.append(Wish(scenario=RoomState, occasion=part.state))
            elif fact := part.fact:
                parts.append(Fact(kind=fact.kind, slot=fact.slot, value=fact.value, is_definite=fact.is_definite))
            elif event := part.event:
                nouns, definite = self._nouns(event.things)
                parts.append(Happened(event=event.name, nouns=nouns, clause=question.given.text, definite=definite))
            elif action := written.get(part.action.name):
                roles = {
                    m.role: Designator(
                        kind=m.kind, tag=f"{m.number:g}" if m.number > 1 else "", is_definite=m.is_definite
                    )
                    for m in part.action.things
                }
                parts.append(Request(action=action, roles=roles, origin=part.action.origin))
            else:
                nouns, definite = self._nouns(part.action.things)
                parts.append(
                    Unread(action=part.action.name, nouns=nouns, clause=question.given.text, definite=definite)
                )
        return parts

    def _nouns(self, things: tuple[Mention, ...]) -> tuple[dict[str, str], frozenset[str]]:
        return {m.role: m.kind for m in things}, frozenset(m.role for m in things if m.is_definite)


class SortingContract(Contract[TextInput, str]):
    """What sort of input a text is."""

    task = "Say what sort of input a text is."
    rules = (
        "An instruction asks for something to be done.",
        "An event is something that has just happened, whoever or whatever did it.",
        "A scenario says how things are, or what people are about to do.",
        "If a text is several of these, an event goes before a scenario, and both go before an instruction.",
    )

    def subject(self, question: TextInput) -> str:
        return f"what sort of input {question.text!r} is"

    def background(self, question: TextInput) -> dict[str, str]:
        return {"text": question.text}

    def request(self, question: TextInput) -> str:
        return "Is this an instruction, a scenario or an event?"

    def schema(self, question: TextInput) -> dict[str, typing.Any]:
        return {
            "type": "object",
            "properties": {"sort": {"type": "string", "enum": list(SORTS)}},
            "required": ["sort"],
            "additionalProperties": False,
        }

    def read(self, question: TextInput, data: dict) -> str:
        return data["sort"]


@dataclass(kw_only=True)
class ModelReader(InputReader):
    """Has a language model read, so that people can say it in their own words."""

    model: LanguageModel

    def sort(self, given: TextInput, vocabulary: Vocabulary) -> Input:
        return SORTS[ask(self.model, SortingContract(), given)](given.text)

    def _read(self, given: Input, vocabulary: Vocabulary) -> list[Part]:
        contract, question = ReadingContract(), ReadingQuestion(given=given, vocabulary=vocabulary)
        reading = ask(self.model, contract, question)
        if reading.unclear:
            raise UnknownActionError(reading.unclear)
        return contract.parts(question, reading)
