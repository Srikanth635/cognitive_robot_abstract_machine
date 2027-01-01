"""
Who is asked first about something that no class describes.  What everybody in a household knows was written down once,
checked, and is in the library.  A language model is only asked about the rest, and if it cannot help either, whatever
is closest is borrowed.  The less has to be asked, the less depends on what a model happens to say.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from pathlib import Path

from kr_systems.knowledge_systems.frames.boundary.files import read_json
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import DescriberError
from kr_systems.knowledge_systems.frames.frame_classes.generated import ActionDescription
from kr_systems.knowledge_systems.frames.frame_classes.records import unpack
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot
from kr_systems.knowledge_systems.frames.knowledge.base import Description, KnowledgeBase, Origin
from kr_systems.knowledge_systems.frames.knowledge.checks import check_kinds, check_told, check_value
from kr_systems.knowledge_systems.frames.knowledge.describer import Describer, Looks
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Default
from kr_systems.knowledge_systems.frames.knowledge.topics import Told, Topic
from kr_systems.knowledge_systems.frames.writing.describers import ExampleDescriber, Lookalike, get_to_know_places, with_parents

HERE = Path(__file__).parent


@dataclass(kw_only=True)
class Library(ExampleDescriber):
    """The things, places, actions and events of an ordinary household, written by hand."""

    more_actions: Path = HERE / "household_actions.json"
    more_things: Path = HERE / "household_things.json"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.read(self.more_actions, self.more_things)

    def describe(
        self, knowledge: KnowledgeBase, name: str, parent: type[Entity], looks: Looks | None = None
    ) -> tuple[Description, ...]:
        """Nothing about what is not in here."""
        return super().describe(knowledge, name, parent) if name in self._kinds else ()


@dataclass(kw_only=True)
class Supplement(Describer):
    """
    What a language model said once about the gaps in the library, kept in a file of its own.  It adds, and never
    replaces what a person wrote.  Everything it says is marked as the word of a model and examined like it, and without
    the file nothing of it is left.
    """

    origin: typing.ClassVar[str] = Origin.MODEL.value

    path: Path = HERE / "model_things.json"

    def __post_init__(self) -> None:
        data = (
            read_json(self.path)
            if self.path.exists()
            else {"by": "nobody", "kinds": [], "defaults": {}, "other_places": {}, "other_vessels": {}}
        )
        self._by = data["by"]
        self._kinds = {description.name: description for description in unpack(list[Description], data["kinds"])}
        self._defaults = unpack(dict[str, dict[str, Default]], data["defaults"])
        """What it added to frames that somebody else wrote."""
        self._places = unpack(dict[str, tuple[tuple[str, float], ...]], data["other_places"])
        """Where things are kept if their usual places are not there."""
        self._vessels = unpack(dict[str, tuple[tuple[str, float], ...]], data["other_vessels"])
        """What substances are poured from if their usual vessels are not there."""

    @property
    def name(self) -> str:
        """Which model it was."""
        return self._by

    @property
    def kind_names(self) -> typing.Collection[str]:
        return self._kinds.keys()

    def on_file(self, kind: str) -> Description | None:
        return self._kinds.get(kind)

    def parent_of(self, kind: str) -> str | None:
        return self._kinds[kind].parent if kind in self._kinds else None

    def describe(
        self, knowledge: KnowledgeBase, name: str, parent: type[Entity], looks: Looks | None = None
    ) -> tuple[Description, ...]:
        chain = with_parents(self._kinds, name, knowledge.knows)
        if not chain:
            return ()
        if not knowledge.knows(chain[0].parent):  # somebody else knows that one
            knowledge.kind_or_new(chain[0].parent, parent)
        if not knowledge.is_kind_of(chain[0].parent, parent.__name__):
            return ()
        for description in chain:
            get_to_know_places(knowledge, description.defaults)
        if problems := check_kinds(knowledge, chain, name, parent):
            raise DescriberError(f"What {self.name} said of {name} is not usable: {' '.join(problems)}")
        return chain

    def tell_more(self, knowledge: KnowledgeBase, kind: str, topic: Topic) -> Told | None:
        """What a person who described the rest of it left out."""
        missing = {
            slot: default
            for slot, default in self._defaults.get(kind, {}).items()
            if slot in topic.slots and knowledge.lacks(kind, slot)
        }
        if not missing:
            return None
        get_to_know_places(knowledge, missing)
        told = Told(defaults=missing)
        if problems := check_told(knowledge, kind, knowledge.kind(kind), told, topic):
            raise DescriberError(f"What {self.name} said of {kind} is not usable: {' '.join(problems)}")
        return told

    def tell_value(self, knowledge: KnowledgeBase, frame: str, slot: Slot) -> Default | None:
        described = self._kinds.get(frame)
        found = (self._defaults.get(frame, {}) | (described.defaults if described else {})).get(slot.name)
        if found is None:
            return None
        get_to_know_places(knowledge, {slot.name: found})
        if problems := check_value(knowledge, frame, slot, found):
            raise DescriberError(f"What {self.name} said of {frame} is not usable: {' '.join(problems)}")
        return found

    def place_of_contents(self, knowledge: KnowledgeBase, substance: str) -> Default | None:
        found = self._defaults.get(substance, {}).get("location")
        if found:
            get_to_know_places(knowledge, {"location": found})
        return found

    def by_heart(self) -> Describer:
        return self  # it was a model once, and is a file now

    def other_places(
        self, knowledge: KnowledgeBase, kind: str, usual: tuple[str, ...]
    ) -> tuple[tuple[str, float], ...]:
        """What it said of such things, or else of the closest family that it was asked about."""
        return self._second_best(self._places, knowledge, kind, usual)

    def other_vessels(
        self, knowledge: KnowledgeBase, substance: str, usual: tuple[str, ...]
    ) -> tuple[tuple[str, float], ...]:
        return self._second_best(self._vessels, knowledge, substance, usual)

    @staticmethod
    def _second_best(
        said: dict[str, tuple[tuple[str, float], ...]], knowledge: KnowledgeBase, kind: str, usual: tuple[str, ...]
    ) -> tuple[tuple[str, float], ...]:
        family = []
        while kind and not knowledge.knows(kind):  # it is only on file so far
            family.append(kind)
            kind = knowledge.describer.parent_of(kind)
        family += [general.__name__ for general in knowledge.kind(kind).lineage()] if kind else []
        found = next((said[name] for name in family if name in said), ())
        return tuple((name, sure) for name, sure in found if name not in usual)


@dataclass(kw_only=True)
class InOrder(Describer):
    """Several describers, of which the first that has an answer is believed."""

    describers: tuple[Describer, ...]

    def __post_init__(self) -> None:
        self._last = self.describers[0]
        """Who gave the last answer."""

    @property
    def origin(self) -> str:
        return self._last.origin

    @property
    def name(self) -> str:
        return self._last.name

    def by_heart(self) -> InOrder | None:
        known = tuple(each for describer in self.describers if (each := describer.by_heart()))
        return InOrder(describers=known) if known else None

    @property
    def kind_names(self) -> dict[str, None]:
        return {name: None for describer in self.describers for name in describer.kind_names}

    @property
    def written_actions(self) -> dict[str, ActionDescription]:
        return {name: d for describer in reversed(self.describers) for name, d in describer.written_actions.items()}

    def on_file(self, kind: str) -> Description | None:
        return next((found for describer in self.describers if (found := describer.on_file(kind))), None)

    def parent_of(self, kind: str) -> str | None:
        return next((above for describer in self.describers if (above := describer.parent_of(kind))), None)

    def describe(
        self, knowledge: KnowledgeBase, name: str, parent: type[Entity], looks: Looks | None = None
    ) -> tuple[Description, ...]:
        return self._first("describe", knowledge, name, parent, looks)

    def _first(self, question: str, *about: typing.Any) -> typing.Any:
        """
        :raises DescriberError: if somebody failed to answer and nobody else has an answer.
        """
        nothing, failure = None, None
        for describer in self.describers:
            try:
                answer = getattr(describer, question)(*about)
            except DescriberError as error:
                failure = failure or error
                continue
            if answer or answer is False:
                self._last = describer
                return answer
            nothing = answer
        if failure:
            raise failure
        return nothing


def _passed_on(question: str) -> typing.Callable[..., typing.Any]:
    def ask(self: InOrder, *about: typing.Any, **more: typing.Any) -> typing.Any:
        return self._first(question, *about, *more.values())

    ask.__name__, ask.__doc__ = question, getattr(Describer, question).__doc__
    return ask


QUESTIONS = (
    "describe_slot", "describe_attribute", "describe_background", "tell_more", "suggest_kind", "describe_action", "name_filler",
    "describe_event", "describe_scene", "describe_scenario", "describe_state", "describe_situation", "describe_story",
    "tell_value", "tell_uses", "explain_misfit", "other_places", "other_vessels", "place_of_contents", "are_same", "ask_again", "object_to", "meaning_of",
)  # fmt: skip
"""Everything else a describer can be asked.  Each is passed on in the same way."""
for _question in QUESTIONS:
    setattr(InOrder, _question, _passed_on(_question))


def household(*others: Describer) -> InOrder:
    """
    The library first, then what a model once added to it, then whoever else is given, such as a language model, and in
    the end whatever looks alike.
    """
    return InOrder(describers=(Library(), Supplement(), *others, Lookalike()))
