"""
Different ways to describe what no frame describes yet.
"""

from __future__ import annotations

import dataclasses
import json
import typing
from dataclasses import dataclass
from pathlib import Path

from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.background import Trait
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Surface
from kr_systems.knowledge_systems.frames.frame_classes.events import EventDescription
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import DescriberError, OutsideError, UnreachableError
from kr_systems.knowledge_systems.frames.frame_classes.generated import ActionDescription, Goal, NewSlot
from kr_systems.knowledge_systems.frames.frame_classes.parts import PartOf
from kr_systems.knowledge_systems.frames.frame_classes.records import unpack
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import ScenarioDescription
from kr_systems.knowledge_systems.frames.frame_classes.scenes import SceneDescription
from kr_systems.knowledge_systems.frames.frame_classes.situations import SituationDescription
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value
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
    check_value,
    describable_slots,
    makes,
)
from kr_systems.knowledge_systems.frames.knowledge.defaults import OF_ITS_MATERIAL
from kr_systems.knowledge_systems.frames.knowledge.describer import Describer, Looks
from kr_systems.knowledge_systems.frames.knowledge.examining import Way
from kr_systems.knowledge_systems.frames.knowledge.placing import get_to_know_families
from kr_systems.knowledge_systems.frames.knowledge.storytelling import Happening
from kr_systems.knowledge_systems.frames.knowledge.topics import AT_ONCE, Told, Topic
from kr_systems.knowledge_systems.frames.knowledge.trust import Claim
from kr_systems.knowledge_systems.frames.knowledge.uses import Attribute, Misfit, Use
from kr_systems.knowledge_systems.frames.language.contracts import Answer, Contract, LanguageModel, Question, ask
from kr_systems.knowledge_systems.frames.writing.action_questions import STEPS, ActionSoFar
from kr_systems.knowledge_systems.frames.writing.doubts import (
    WAYS,
    AgainQuestion,
    HouseholdContract,
    HouseholdQuestion,
    RefuteContract,
    RefuteQuestion,
    can_be_asked,
)
from kr_systems.knowledge_systems.frames.writing.questions import (
    ActionContract,
    ActionQuestion,
    BackgroundContract,
    BackgroundQuestion,
    EventContract,
    EventQuestion,
    FillerContract,
    FillerQuestion,
    KindContract,
    KindQuestion,
    LooksContract,
    LooksQuestion,
    MeaningContract,
    MeaningQuestion,
    SameContract,
    SameQuestion,
    SceneContract,
    SceneQuestion,
    SituationContract,
    SituationQuestion,
    SlotContract,
    SlotQuestion,
    StateContract,
    StateQuestion,
    StoryContract,
    StoryQuestion,
    TableContract,
    TableQuestion,
)
from kr_systems.knowledge_systems.frames.writing.short_questions import (
    CONTRACTS,
    FamilyContract,
    FamilyQuestion,
    PlacesContract,
    PlacesQuestion,
    TopicQuestion,
    VesselsContract,
    VesselsQuestion,
)
from kr_systems.knowledge_systems.frames.writing.slot_questions import (
    AttributeContract,
    AttributeQuestion,
    MisfitContract,
    MisfitQuestion,
    RolesContract,
    RolesQuestion,
    ValueContract,
    ValueQuestion,
)

Example = typing.TypeVar("Example", Description, ActionDescription)


def with_parents(
    examples: dict[str, Example], name: str, is_known: typing.Callable[[str], bool]
) -> tuple[Example, ...]:
    """An example after those it inherits from, as far as they are new."""
    chain: list[Example] = []
    while name in examples and not is_known(name):
        chain.insert(0, examples[name])
        name = examples[name].parent
    return tuple(chain)


def get_to_know_places(knowledge: KnowledgeBase, defaults: dict[str, Default]) -> None:
    """Where something is kept has to have a frame before it can be said of the thing."""
    if place := defaults.get("location"):
        for name in (place.value, *(other for other, _ in place.others)):
            if not knowledge.knows(name):
                knowledge.kind_or_new(name, Surface)


@dataclass(kw_only=True)
class Lookalike(Describer):
    """Borrows the defaults of whatever known kind looks most alike, trusting them half."""

    def describe(
        self, knowledge: KnowledgeBase, name: str, parent: type[Entity], looks: Looks | None = None
    ) -> tuple[Description, ...]:
        if looks is None or (relative := self.nearest(knowledge, parent, looks)) is None:
            return ()
        # Where a similar thing is kept says little once this one was found, and what it is made of says nothing at all.
        defaults = {
            slot.name: Default(
                value=slot.typical,
                confidence=round(slot.confidence * knowledge.settings.borrowing.trust, 2),
                least=slot.usual_range[0] if slot.usual_range else None,
                most=slot.usual_range[1] if slot.usual_range else None,
            )
            for slot in knowledge.slots(relative, looks.context).values()
            if slot.typical is not None
            and not slot.transient
            and slot.name not in looks.features
            and slot.name not in ("location", "material", "colour", *OF_ITS_MATERIAL)
        }
        allowed = describable_slots(knowledge, relative)
        description = Description(
            name=name,
            parent=relative.__base__.__name__,
            summary=f"Looks like {relative.__name__}.",
            origin=Origin.BORROWED,
            defaults={n: d for n, d in defaults.items() if n in allowed},
            parts=tuple(
                PartOf(
                    name=slot.name,
                    kind=slot.typical,
                    confidence=round(slot.confidence * knowledge.settings.borrowing.trust, 2),
                )
                for name, slot in knowledge.slots(relative).items()
                if slot.is_part and name not in knowledge.parts(relative.__base__)
            ),
        )
        return (description,)

    def nearest(self, knowledge: KnowledgeBase, parent: type[Entity], looks: Looks) -> type[Entity] | None:
        """The established kind of ``parent`` that looks most alike."""
        generic = {kind.__base__ for kind in knowledge.kinds}
        candidates = []
        for kind in knowledge.kinds:
            if kind in generic or not issubclass(kind, parent) or knowledge.is_provisional(kind.__name__):
                continue
            distance = self.distance(
                looks.features, knowledge.slots(kind, looks.context), knowledge.settings.borrowing.mismatch
            )
            if distance is not None and distance <= knowledge.settings.borrowing.max_distance:
                candidates.append((distance, kind.__name__, kind))
        return min(candidates)[2] if candidates else None

    def distance(self, features: dict[str, Value], slots: dict[str, Slot], mismatch: float) -> float | None:
        """
        Mean relative difference in size, plus a penalty for every yes-or-no feature that
        differs.  None when no size can be compared.
        """
        differences, penalty = [], 0.0
        for name, value in features.items():
            typical = slots[name].typical if name in slots else None
            if typical is None:
                continue
            if isinstance(value, float) and isinstance(typical, float):
                largest = max(abs(value), abs(typical))
                differences.append(abs(value - typical) / largest if largest else 0.0)
            elif value != typical:
                penalty += mismatch
        return sum(differences) / len(differences) + penalty if differences else None


@dataclass(kw_only=True)
class ExampleDescriber(Lookalike):
    """
    Answers from files of hand-written descriptions, in place of a language model.  Things that
    are not in there are borrowed from lookalikes.
    """

    actions: Path = Path(__file__).with_name("example_actions.json")
    things: Path = Path(__file__).with_name("example_things.json")

    def __post_init__(self) -> None:
        self._actions: list[ActionDescription] = []
        self._events: dict[str, EventDescription] = {}
        self._kinds: dict[str, Description] = {}
        self._fillers = self.read(self.actions, self.things)["fillers"]
        data = json.loads(self.things.read_text())
        self._scenarios = {d.occasion: d for d in unpack(list[ScenarioDescription], data["scenarios"])}
        self._states = {d.word: d for d in unpack(list[StateDescription], data["states"])}
        self._situations = unpack(list[SituationDescription], data["situations"])
        self._scenes = unpack(list[SceneDescription], data["rooms"])
        self._slots = unpack(list[NewSlot], data["slots"])
        self._background = unpack(dict[str, tuple[Trait, ...]], data["background"])
        self._same = {frozenset(pair): True for pair in data["same"]}
        self._same |= {frozenset(pair): False for pair in data["different"]}

    def on_file(self, kind: str) -> Description | None:
        return self._kinds.get(kind)

    def read(self, actions: Path, things: Path) -> dict[str, typing.Any]:
        """
        Take in more actions, events and kinds of things, and what is different for kinds that an earlier file described.

        :return: What else the file of actions says.
        """
        data = json.loads(actions.read_text())
        self._actions += unpack(list[ActionDescription], data.pop("actions"))
        self._events |= {d.name: d for d in unpack(list[EventDescription], data.pop("events"))}
        described = json.loads(things.read_text())
        self._kinds |= {d.name: d for d in unpack(list[Description], described["kinds"])}
        for name, defaults in unpack(dict[str, dict[str, Default]], described.get("defaults", {})).items():
            kind = self._kinds[name]
            self._kinds[name] = dataclasses.replace(kind, defaults={**kind.defaults, **defaults})
        return data

    def describe(
        self, knowledge: KnowledgeBase, name: str, parent: type[Entity], looks: Looks | None = None
    ) -> tuple[Description, ...]:
        chain = with_parents(self._kinds, name, knowledge.knows)
        if not chain or not knowledge.is_kind_of(chain[0].parent, parent.__name__):
            return super().describe(knowledge, name, parent, looks)
        for description in chain:
            get_to_know_places(knowledge, description.defaults)
        if problems := check_kinds(knowledge, chain, name, parent):
            raise DescriberError(f"The example of {name} is not usable: {' '.join(problems)}")
        return chain

    @property
    def kind_names(self) -> typing.Collection[str]:
        return self._kinds.keys()

    @property
    def written_actions(self) -> dict[str, ActionDescription]:
        return {description.name: description for description in self._actions}

    def parent_of(self, kind: str) -> str | None:
        return self._kinds[kind].parent if kind in self._kinds else None

    @property
    def occasions(self) -> list[str]:
        return list(self._scenarios)

    def describe_scenario(self, knowledge: KnowledgeBase, occasion: str) -> ScenarioDescription | None:
        description = self._scenarios.get(occasion)
        if description and (problems := check_scenario(knowledge, description, occasion)):
            raise DescriberError(f"The example of {occasion} is not usable: {' '.join(problems)}")
        return description

    def describe_action(
        self, knowledge: KnowledgeBase, name: str | None, goal: Goal | None, instruction: str | None
    ) -> tuple[ActionDescription, ...]:
        name = name or next((d.name for d in self._actions if self._achieves(d, goal)), None)
        examples = {d.name: d for d in self._actions}
        chain = with_parents(examples, name, knowledge.knows_action)
        if not chain:
            return ()
        if not chain[-1].steps:  # only a general idea, which takes a special case to be of use
            special = next((d for d in self._actions if d.parent == name), None)
            chain = (*chain, special) if special else chain
        aim = None if name in examples else goal  # whoever asks for it by name knows what it is good for
        if problems := check_actions(knowledge, chain, chain[-1].name, aim):
            raise DescriberError(f"The example of {chain[-1].name} is not usable: {' '.join(problems)}")
        return chain

    def are_same(self, knowledge: KnowledgeBase, name: str, other: str) -> bool | None:
        return self._same.get(frozenset((name, other)))

    def describe_state(self, knowledge: KnowledgeBase, word: str) -> StateDescription | None:
        description = self._states.get(word)
        if description and (problems := check_state(knowledge, description, word)):
            raise DescriberError(f"The example of {word} is not usable: {' '.join(problems)}")
        return description

    def describe_situation(self, knowledge: KnowledgeBase, clues: tuple[str, ...]) -> tuple[SituationDescription, ...]:
        """All there are, since a file cannot tell which of them the clues are about."""
        new = tuple(d for d in self._situations if d.name not in knowledge.situations)
        for description in new:
            if problems := check_situation(knowledge, description):
                raise DescriberError(f"The example of {description.name} is not usable: {' '.join(problems)}")
        return new

    def describe_event(self, knowledge: KnowledgeBase, name: str, clause: str) -> EventDescription | None:
        description = self._events.get(name)
        if description and (problems := check_event(knowledge, description, name)):
            raise DescriberError(f"The example of {name} is not usable: {' '.join(problems)}")
        return description

    def describe_scene(
        self, knowledge: KnowledgeBase, name: str | None, surfaces: tuple[str, ...]
    ) -> SceneDescription | None:
        """The one of that name, or else the one that has most of the surfaces."""

        def shared(room: SceneDescription) -> int:
            return len({surface.kind for surface in room.surfaces} & set(surfaces))

        named = [room for room in self._scenes if name in (room.name, None) and (name or shared(room))]
        if not (description := max(named, key=shared, default=None)):
            return None
        if problems := check_scene(knowledge, description, name, surfaces):
            raise DescriberError(f"The example of {description.name} is not usable: {' '.join(problems)}")
        return description

    def describe_slot(self, knowledge: KnowledgeBase, name: str, kind: str) -> NewSlot | None:
        new = next((slot for slot in self._slots if slot.name == name), None)
        return new if new and not check_slot(knowledge, new, name, kind) else None

    def describe_attribute(
        self, knowledge: KnowledgeBase, name: str, frame: str, seen: Value | None = None
    ) -> Attribute | None:
        """What is on file of anything, even if nobody has asked about that yet."""
        on_file = (*self._background.values(), *(described.traits for described in self._kinds.values()))
        for trait in (trait for traits in on_file for trait in traits if trait.name == name):
            if seen is None or type(seen) is type(trait.value):
                slot = dataclasses.replace(trait.as_slot(self.origin), typical=None, confidence=0.0, span=None)
                return Attribute(kind=frame, slot=slot)
        return None

    def describe_background(self, knowledge: KnowledgeBase, frame: str) -> tuple[Trait, ...]:
        traits = self._background.get(frame, ())
        if problems := check_background(knowledge, frame, traits):
            raise DescriberError(f"The background of {frame} is not usable: {' '.join(problems)}")
        return traits

    def tell_value(self, knowledge: KnowledgeBase, frame: str, slot: Slot) -> Default | None:
        """What is on file of a thing that got its frame from somebody else."""
        described = self._kinds.get(frame)
        traits = (*self._background.get(frame, ()), *(described.traits if described else ()))
        said = {
            t.name: Default(value=t.value, confidence=t.confidence, because=t.because, least=t.least, most=t.most)
            for t in traits
        }
        found = (said | (described.defaults if described else {})).get(slot.name)
        if found and (problems := check_value(knowledge, frame, slot, found)):
            raise DescriberError(f"The example of {frame} is not usable: {' '.join(problems)}")
        return found

    def _achieves(self, description: ActionDescription, goal: Goal) -> bool:
        return makes(description.transition, goal)

    def name_filler(self, knowledge: KnowledgeBase, action: type[Action], role: str, instruction: str) -> str | None:
        words = instruction.split()
        for filler in self._fillers:
            if (filler["action"], filler["role"]) == (action.__name__, role) and filler["word"] in words:
                return filler["filler"]
        return None


@dataclass(kw_only=True)
class ModelDescriber(Describer):
    """Has a language model describe what no class describes.  What it is asked is in ``questions.py``."""

    origin: typing.ClassVar[str] = Origin.MODEL.value

    model: LanguageModel
    examines: bool = False
    """Whether it is asked again about what can do harm or is odd, and has to refute what it said."""

    @property
    def name(self) -> str:
        return self.model.name

    def ask_again(self, knowledge: KnowledgeBase, frame: str, claim: Claim, way: Way) -> Value | None:
        question = AgainQuestion(knowledge=knowledge, frame=frame, claim=claim)
        return ask(self.model, WAYS[way], question) if self.examines and can_be_asked(question, way) else None

    def object_to(self, knowledge: KnowledgeBase, frame: str, claims: tuple[Claim, ...]) -> dict[str, str] | None:
        question = RefuteQuestion(knowledge=knowledge, frame=frame, claims=claims)
        return ask(self.model, RefuteContract(), question) if self.examines else None

    def describe(
        self, knowledge: KnowledgeBase, name: str, parent: type[Entity], looks: Looks | None = None
    ) -> tuple[Description, ...]:
        get_to_know_families(knowledge, parent)
        return ask(self.model, KindContract(), KindQuestion(knowledge=knowledge, name=name, bound=parent))

    def describe_action(
        self, knowledge: KnowledgeBase, name: str | None, goal: Goal | None, instruction: str | None
    ) -> tuple[ActionDescription, ...]:
        question = ActionQuestion(knowledge=knowledge, name=name, goal=goal, instruction=instruction)
        return ask(self.model, ActionContract(), question)

    def describe_event(self, knowledge: KnowledgeBase, name: str, clause: str) -> EventDescription | None:
        return ask(self.model, EventContract(), EventQuestion(knowledge=knowledge, name=name, clause=clause))

    def name_filler(self, knowledge: KnowledgeBase, action: type[Action], role: str, instruction: str) -> str | None:
        question = FillerQuestion(knowledge=knowledge, action=action, role=role, instruction=instruction)
        return ask(self.model, FillerContract(), question)

    def describe_scenario(self, knowledge: KnowledgeBase, occasion: str) -> ScenarioDescription | None:
        return ask(self.model, TableContract(), TableQuestion(knowledge=knowledge, occasion=occasion))

    def are_same(self, knowledge: KnowledgeBase, name: str, other: str) -> bool | None:
        return ask(self.model, SameContract(), SameQuestion(knowledge=knowledge, name=name, other=other))

    def describe_state(self, knowledge: KnowledgeBase, word: str) -> StateDescription | None:
        return ask(self.model, StateContract(), StateQuestion(knowledge=knowledge, word=word))

    def describe_situation(self, knowledge: KnowledgeBase, clues: tuple[str, ...]) -> tuple[SituationDescription, ...]:
        return (ask(self.model, SituationContract(), SituationQuestion(knowledge=knowledge, clues=clues)),)

    def describe_story(self, knowledge: KnowledgeBase, run: tuple[Happening, ...]) -> StoryDescription | None:
        return ask(self.model, StoryContract(), StoryQuestion(knowledge=knowledge, run=run))

    def describe_scene(self, knowledge: KnowledgeBase, name: str | None, surfaces: tuple[str, ...]) -> SceneDescription:
        return ask(self.model, SceneContract(), SceneQuestion(knowledge=knowledge, name=name, surfaces=surfaces))

    def describe_slot(self, knowledge: KnowledgeBase, name: str, kind: str) -> NewSlot | None:
        return ask(self.model, SlotContract(), SlotQuestion(knowledge=knowledge, name=name, kind=kind))

    def describe_attribute(
        self, knowledge: KnowledgeBase, name: str, frame: str, seen: Value | None = None
    ) -> Attribute | None:
        question = AttributeQuestion(knowledge=knowledge, name=name, frame=frame, seen=seen)
        return ask(self.model, AttributeContract(), question)

    def describe_background(self, knowledge: KnowledgeBase, frame: str) -> tuple[Trait, ...]:
        return ask(self.model, BackgroundContract(), BackgroundQuestion(knowledge=knowledge, frame=frame))

    def meaning_of(self, knowledge: KnowledgeBase, word: str, names: tuple[str, ...]) -> str | None:
        return ask(self.model, MeaningContract(), MeaningQuestion(knowledge=knowledge, word=word, names=names))

    def suggest_kind(self, knowledge: KnowledgeBase, looks: Looks) -> str | None:
        return ask(self.model, LooksContract(), LooksQuestion(knowledge=knowledge, features=looks.features))

    def tell_value(self, knowledge: KnowledgeBase, frame: str, slot: Slot) -> Default | None:
        return ask(self.model, ValueContract(), ValueQuestion(knowledge=knowledge, frame=frame, slot=slot))

    def tell_uses(self, knowledge: KnowledgeBase, kind: str) -> tuple[Use, ...] | None:
        question = RolesQuestion(knowledge=knowledge, name=kind)
        # no action takes such a thing, as with a tap, so there is nothing to choose from
        return ask(self.model, RolesContract(), question) if question.roles else ()

    def explain_misfit(self, knowledge: KnowledgeBase, kind: str, seen: dict[str, Value]) -> Misfit | None:
        return ask(self.model, MisfitContract(), MisfitQuestion(knowledge=knowledge, name=kind, odd=seen))

    def other_places(
        self, knowledge: KnowledgeBase, kind: str, usual: tuple[str, ...]
    ) -> tuple[tuple[str, float], ...]:
        return ask(self.model, PlacesContract(), PlacesQuestion(knowledge=knowledge, name=kind, usual=usual))

    def other_vessels(
        self, knowledge: KnowledgeBase, substance: str, usual: tuple[str, ...]
    ) -> tuple[tuple[str, float], ...]:
        return ask(self.model, VesselsContract(), VesselsQuestion(knowledge=knowledge, name=substance, usual=usual))

    def tell_more(self, knowledge: KnowledgeBase, kind: str, topic: Topic) -> Told | None:
        if topic not in CONTRACTS:
            return None
        question = TopicQuestion(knowledge=knowledge, name=kind, frame=knowledge.kind(kind))
        return ask(self.model, CONTRACTS[topic], question)


@dataclass(kw_only=True)
class StepByStep(ModelDescriber):
    """
    Asks for a new thing or action in short questions, each of which builds on the answers before it, and leaves what nobody waits for for
    later.
    """

    def describe(
        self, knowledge: KnowledgeBase, name: str, parent: type[Entity], looks: Looks | None = None
    ) -> tuple[Description, ...]:
        get_to_know_families(knowledge, parent)
        question = FamilyQuestion(knowledge=knowledge, name=name, bound=parent)
        family = self._ask_what_may_be_outside(FamilyContract(), question)
        above = family.between.parent if family.between else family.parent
        question = TopicQuestion(
            knowledge=knowledge,
            name=name,
            frame=knowledge.kind(above),
            summary=family.summary,
            like=family.like,
            difference=family.difference,
        )
        slots = describable_slots(knowledge, question.frame)
        for topic in (topic for topic in AT_ONCE[1:] if any(slot in slots for slot in topic.slots)):
            told = question.told + ask(self.model, CONTRACTS[topic], question)
            question = dataclasses.replace(question, told=told)
        description = Description(
            name=name,
            parent=family.parent,
            summary=family.summary,
            origin=Origin.MODEL,
            defaults=question.told.defaults,
            parts=question.told.parts,
            topics=tuple(topic.value for topic in AT_ONCE),
            why_here=family.why_here,
        )
        return (family.between, description) if family.between else (description,)

    def _ask_what_may_be_outside(self, contract: Contract[Question, Answer], question: Question) -> Answer:
        """
        Whoever says that something has no place in a household is asked just that once more, since the reason that was given is
        sometimes one why it has.
        """
        try:
            return ask(self.model, contract, question)
        except OutsideError as error:
            again = HouseholdQuestion(what=contract.subject(question), said=str(error))
            try:
                is_inside = ask(self.model, HouseholdContract(), again, attempts=1)
            except DescriberError:
                is_inside = False
            if not is_inside:
                raise
            return ask(self.model, contract, question, is_inside=True)

    def describe_action(
        self, knowledge: KnowledgeBase, name: str | None, goal: Goal | None, instruction: str | None
    ) -> tuple[ActionDescription, ...]:
        so_far = ActionSoFar.begin(knowledge, name, goal, instruction)
        for step in STEPS:
            if not step.applies(so_far):
                continue
            try:
                so_far = so_far.but(self._ask_what_may_be_outside(step, so_far))
            except UnreachableError:
                raise
            except DescriberError:
                if step.is_needed:
                    raise  # what is merely good to know can stay open
        return (so_far.told,)
