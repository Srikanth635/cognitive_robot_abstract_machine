"""
Everything that was learned, as data that can be saved and read back.  What it means is worked out elsewhere.
"""

from __future__ import annotations

import contextlib
import dataclasses
import typing
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from kr_systems.knowledge_systems.frames.boundary.database import is_database, read_database, write_database
from kr_systems.knowledge_systems.frames.boundary.files import read_json, write_json
from kr_systems.knowledge_systems.frames.frame_classes.events import EventDescription
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import FileError
from kr_systems.knowledge_systems.frames.frame_classes.generated import ActionDescription, DescribedStep
from kr_systems.knowledge_systems.frames.frame_classes.hints import Advice, Enquiry
from kr_systems.knowledge_systems.frames.frame_classes.looks import Cue
from kr_systems.knowledge_systems.frames.frame_classes.records import pack, unpack
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import ScenarioDescription
from kr_systems.knowledge_systems.frames.frame_classes.scenes import SceneDescription
from kr_systems.knowledge_systems.frames.frame_classes.situations import SituationDescription
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value
from kr_systems.knowledge_systems.frames.frame_classes.states import StateDescription
from kr_systems.knowledge_systems.frames.frame_classes.stories import StoryDescription
from kr_systems.knowledge_systems.frames.knowledge.adapting import OddSituation
from kr_systems.knowledge_systems.frames.knowledge.conflicts import CONFLICTS, Conflict
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Description, Origin, Usual
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence
from kr_systems.knowledge_systems.frames.knowledge.history import Case, Distinct, Entry
from kr_systems.knowledge_systems.frames.knowledge.matching import Link
from kr_systems.knowledge_systems.frames.knowledge.specific import general_name
from kr_systems.knowledge_systems.frames.knowledge.storytelling import Happening
from kr_systems.knowledge_systems.frames.knowledge.trust import Claim
from kr_systems.knowledge_systems.frames.knowledge.uses import Use


@dataclass(kw_only=True)
class Store:
    learned_kinds: dict[str, Description] = field(default_factory=dict)
    learned_actions: dict[str, ActionDescription] = field(default_factory=dict)
    usual_fillers: list[Usual] = field(default_factory=list)
    learned_events: dict[str, EventDescription] = field(default_factory=dict)
    learned_scenarios: dict[str, ScenarioDescription] = field(default_factory=dict)
    learned_states: dict[str, StateDescription] = field(default_factory=dict)
    learned_scenes: dict[str, SceneDescription] = field(default_factory=dict)
    learned_situations: dict[str, SituationDescription] = field(default_factory=dict)
    learned_stories: dict[str, StoryDescription] = field(default_factory=dict)
    chronicle: list[Happening] = field(default_factory=list)
    """What happened one after another, as far as it was noticed.  Stories are found in it."""
    similarities: list[Link] = field(default_factory=list)
    """The similarity network: which frame to try when another one fits badly."""
    odd_situations: list[OddSituation] = field(default_factory=list)
    """What was seen in rooms and no frame explained.  If it comes again, a frame is made of it."""
    learned_cues: dict[str, Cue] = field(default_factory=dict)
    """By sign and slot, what can be concluded from what is seen."""
    learned_advice: list[Advice] = field(default_factory=list)
    learned_enquiries: list[Enquiry] = field(default_factory=list)
    learned_purposes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """What things are good for besides what their classes say."""
    learned_applicable_states: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """What turned out to be possible with things besides what their classes say, such as that a crate can be opened."""
    learned_uses: list[Use] = field(default_factory=list)
    """Which roles things play in actions, where the frame of the action does not say so."""
    told: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """For each kind of thing, the topics that somebody was asked about."""
    learned_slots: dict[str, list[Slot]] = field(default_factory=dict)
    evidence: list[Evidence] = field(default_factory=list)
    claims: dict[str, list[Claim]] = field(default_factory=dict)
    """For each frame, what a language model said of it, with how far that can be relied on."""
    authors: dict[str, str] = field(default_factory=dict)
    """For each frame that a language model described, which one that was, or what stood in for it."""
    aliases: dict[str, str] = field(default_factory=dict)
    """Names of frames that were merged into others.  They are still understood."""
    distinct: list[Distinct] = field(default_factory=list)
    cases: list[Case] = field(default_factory=list)
    """Frames that were split, and how to tell which of the two a thing belongs to."""
    history: list[Entry] = field(default_factory=list)
    trials: dict[str, int] = field(default_factory=dict)
    """For each provisional kind or action, how often it fitted what was seen."""
    conflicts: list[Conflict] = field(default_factory=list)
    """Questions no person has answered yet."""

    def __post_init__(self) -> None:
        self.version = 0
        """Goes up whenever a class or its slots change."""
        self.recorded = 0
        """Goes up with every observation."""
        self.revisions: dict[Path, int] = {}
        """For each database, how often it had been written when this was last the same."""
        self.because = ""
        """The input that is being dealt with, for the history."""

    def canonical(self, name: str) -> str:
        """The name that a frame goes by now."""
        name = self.aliases.get(name, name)
        return general_name(name)

    def case_of(self, name: str, features: dict[str, Value]) -> str:
        """The special frame for a thing, if the frame for its kind was split."""
        for case in self.cases:
            if case.general == name and isinstance(value := features.get(case.slot), float):
                return self.case_of(case.of(value), features)
        return name

    def note(self, frame: str, change: str, before: typing.Any = None) -> None:
        """Add to the history."""
        entry = Entry(
            number=len(self.history) + 1,
            frame=frame,
            change=change,
            because=self.because,
            before=pack(before) if before is not None else None,
        )
        self.history.append(entry)

    def is_provisional(self, name: str) -> bool:
        return name in self.trials

    def is_bare(self, name: str) -> bool:
        """Whether little is known about a kind but its name, its family and the role it plays."""
        if not self.is_provisional(name) or name not in self.learned_kinds:
            return False
        known = self.learned_kinds[name]
        return not known.defaults or known.origin is Origin.WORLD_MODEL

    def are_distinct(self, one: str, other: str) -> bool:
        return any({one, other} == {known.one, known.other} for known in self.distinct)

    def learn_similarity(self, link: Link) -> bool:
        """Remember a shortcut, and try it before older ones from now on.  False if it was known."""
        is_new = link not in self.similarities
        self.similarities = [link, *(known for known in self.similarities if known != link)]
        return is_new

    def save(self, path: Path) -> None:
        """
        Write what was learned, as JSON or into a database, whichever the name of the file asks for.  The hand-written
        classes are code, so they are not in it.
        """
        data = {"format": FORMAT, **self._packed()}
        if is_database(path):
            self.revisions[path] = write_database(path, data, self.revisions.get(path))
        else:
            write_json(path, data)

    def _packed(self) -> dict[str, typing.Any]:
        data = {f.name: pack(getattr(self, f.name)) for f in dataclasses.fields(Store)}
        data["conflicts"] = [{"type": type(c).__name__, **pack(c)} for c in self.conflicts]
        return data

    def in_its_types(self) -> dict[str, typing.Any]:
        """The fields as they are meant to be, for a store that was kept where a tuple comes back as a list."""
        return _unpacked(self._packed())

    @staticmethod
    def read(path: Path) -> tuple[dict[str, typing.Any], int]:
        """
        The fields of a store that was saved, and how often that was done if it is in a database.

        :raises FileError: if the file is damaged, or from another version.
        """
        data, revision = read_database(path) if is_database(path) else (read_json(path), 0)
        form = data.pop("format", 1)
        if form in (STEPS_IN_WORDS, EVERY_STATE, ABILITIES):
            data = _with_applicable_states(_with_steps(data) if form == STEPS_IN_WORDS else data)
        elif form != FORMAT:
            raise FileError(f"{path} has format {form}, and this version reads format {FORMAT}.")
        with reading(path):
            return _unpacked(data), revision


@contextlib.contextmanager
def reading(path: Path) -> Iterator[None]:
    """
    While something is made of what a file says.

    :raises FileError: if that does not work.
    """
    try:
        yield
    except (KeyError, TypeError, ValueError, AttributeError, RecursionError) as error:
        raise FileError(f"{path} is no knowledge base, or a damaged one: {error!r}.") from error


def _unpacked(data: dict[str, typing.Any]) -> dict[str, typing.Any]:
    conflicts = [unpack(CONFLICTS[c.pop("type")], c) for c in data.pop("conflicts")]
    fields = [f.name for f in dataclasses.fields(Store)]
    return {"conflicts": conflicts} | {name: unpack(SAVED_TYPES[name], data[name]) for name in fields if name in data}


def _with_steps(data: typing.Any) -> typing.Any:
    """What the format before this one said, where the steps of an action were nothing but words."""
    if isinstance(data, list):
        return [_with_steps(value) for value in data]
    if not isinstance(data, dict):
        return data
    return {
        name: [pack(DescribedStep(action=None, roles=(), until=None, repeats=False, words=step)) for step in value]
        if name == "steps" and isinstance(value, list) and all(isinstance(step, str) for step in value)
        else _with_steps(value)
        for name, value in data.items()
    }


def _with_applicable_states(data: typing.Any) -> typing.Any:
    """What an older format called abilities, by the names of today."""
    if isinstance(data, list):
        return [_with_applicable_states(value) for value in data]
    if not isinstance(data, dict):
        return data
    data = {name: _with_applicable_states(value) for name, value in data.items()}
    if isinstance(said := data.pop("abilities", None), list):
        data["applicable_states"] = [FORMERLY.get(name, name) for name in said]
    if isinstance(learned := data.pop("learned_abilities", None), dict):
        data["learned_applicable_states"] = {
            kind: [FORMERLY.get(name, name) for name in names] for kind, names in learned.items()
        }
    return data


FORMAT = 6
"""Of the file.  Up to the second one, actions also said how a body carries them out."""
ABILITIES = 5
"""The one before, where the states that apply to a thing were called what can be done to it.  It can still be read."""
EVERY_STATE = 4
"""The one before that, where things had every state and nobody said which make sense.  It can still be read as well."""
STEPS_IN_WORDS = 3
"""The third, which can still be read as well."""

FORMERLY = {
    "Openable": "HasOpenState",
    "Switchable": "HasSwitchedOnState",
    "Loadable": "HasLoadedState",
    "Makeable": "HasMadeState",
    "Cuttable": "HasCutState",
    "Peelable": "HasPeeledState",
    "Gratable": "HasGratedState",
    "Crackable": "HasCrackedState",
    "Squeezable": "HasSqueezedState",
    "Cookable": "HasCookedState",
    "Toastable": "HasToastedState",
    "Preparable": "HasReadyState",
    "Spreadable": "HasSpreadState",
    "Washable": "HasWashedState",
    "Foldable": "HasFoldedState",
    "Ironable": "HasSmoothState",
    "Stackable": "HasStackedState",
    "Shakeable": "HasShakenState",
    "Sortable": "HasSortedState",
    "Waterable": "HasWateredState",
}
"""What the classes in ``applicable_states.py`` were called up to the fifth format."""

SAVED_TYPES = {
    "learned_kinds": dict[str, Description],
    "learned_actions": dict[str, ActionDescription],
    "usual_fillers": list[Usual],
    "learned_events": dict[str, EventDescription],
    "learned_scenarios": dict[str, ScenarioDescription],
    "learned_states": dict[str, StateDescription],
    "learned_scenes": dict[str, SceneDescription],
    "learned_situations": dict[str, SituationDescription],
    "learned_stories": dict[str, StoryDescription],
    "chronicle": list[Happening],
    "similarities": list[Link],
    "odd_situations": list[OddSituation],
    "learned_cues": dict[str, Cue],
    "learned_advice": list[Advice],
    "learned_enquiries": list[Enquiry],
    "learned_uses": list[Use],
    "learned_purposes": dict[str, tuple[str, ...]],
    "learned_applicable_states": dict[str, tuple[str, ...]],
    "told": dict[str, tuple[str, ...]],
    "learned_slots": dict[str, list[Slot]],
    "authors": dict[str, str],
    "aliases": dict[str, str],
    "distinct": list[Distinct],
    "cases": list[Case],
    "history": list[Entry],
    "evidence": list[Evidence],
    "claims": dict[str, list[Claim]],
    "trials": dict[str, int],
}
