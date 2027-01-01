"""
The knowledge base: the hand-written classes, plus everything learned on top of them.

The classes are the reviewed part and are never changed at run time.  What is learned is data that can be saved: see
:class:`~kr_systems.knowledge_systems.frames.knowledge.store.Store`.  A new kind or action becomes a real class that inherits from an existing
one, a new slot or rule is attached to an existing class, for this knowledge base only, and evidence shifts the
defaults of slots.

Everybody else deals with :class:`KnowledgeBase`.  It does nothing itself, but passes everything on to the part
that is there for it.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path

from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.background import Trait
from kr_systems.knowledge_systems.frames.frame_classes.elsewhere import ELSEWHERE, OF_MATERIALS, without_what_is_elsewhere
from kr_systems.knowledge_systems.frames.frame_classes.entities import ENTITIES, Entity, Item, Substance, Surface
from kr_systems.knowledge_systems.frames.frame_classes.events import Event, EventDescription
from kr_systems.knowledge_systems.frames.frame_classes.expectations import Expectation
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.generated import ActionDescription, Goal, NewSlot
from kr_systems.knowledge_systems.frames.frame_classes.hints import ADVICE, ENQUIRIES, Advice, Enquiry
from kr_systems.knowledge_systems.frames.frame_classes.looks import CUES, Cue
from kr_systems.knowledge_systems.frames.frame_classes.materials import MATERIALS
from kr_systems.knowledge_systems.frames.frame_classes.parts import Part, PartOf
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import Scenario, ScenarioDescription
from kr_systems.knowledge_systems.frames.frame_classes.scenes import Scene, SceneDescription
from kr_systems.knowledge_systems.frames.frame_classes.sides import seen_in
from kr_systems.knowledge_systems.frames.frame_classes.situations import Situation, SituationDescription
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value
from kr_systems.knowledge_systems.frames.frame_classes.states import RoomState, StateDescription
from kr_systems.knowledge_systems.frames.frame_classes.stories import Story, StoryDescription
from kr_systems.knowledge_systems.frames.frame_classes.transitions import Transition
from kr_systems.knowledge_systems.frames.knowledge.adapting import OddSituation
from kr_systems.knowledge_systems.frames.knowledge.advice import Adviser
from kr_systems.knowledge_systems.frames.knowledge.classes import Classes
from kr_systems.knowledge_systems.frames.knowledge.conflicts import Conflict
from kr_systems.knowledge_systems.frames.knowledge.defaults import Defaults
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Default, Description, Origin, Usual
from kr_systems.knowledge_systems.frames.knowledge.evidence import Episode, Evidence, Reasoned
from kr_systems.knowledge_systems.frames.knowledge.experience import Experience
from kr_systems.knowledge_systems.frames.knowledge.growth import Growth
from kr_systems.knowledge_systems.frames.knowledge.history import Case
from kr_systems.knowledge_systems.frames.knowledge.procedures import Procedures
from kr_systems.knowledge_systems.frames.knowledge.reshaping import Reshaping
from kr_systems.knowledge_systems.frames.knowledge.settings import Settings
from kr_systems.knowledge_systems.frames.knowledge.specific import general_name, generalised
from kr_systems.knowledge_systems.frames.knowledge.store import Store, reading
from kr_systems.knowledge_systems.frames.knowledge.storytelling import Happening
from kr_systems.knowledge_systems.frames.knowledge.topics import Told, Topic
from kr_systems.knowledge_systems.frames.knowledge.trust import Claim, Trust
from kr_systems.knowledge_systems.frames.knowledge.uses import Use
from kr_systems.knowledge_systems.frames.knowledge.viewing import Viewing

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.comparing import Peers
    from kr_systems.knowledge_systems.frames.knowledge.describer import Describer

__all__ = ["Default", "Description", "KnowledgeBase", "Origin", "Usual"]

SAID_LATER = ("washing_care", "single_use")
"""What the library did not say of things at first."""


WRITTEN_DOWN = Origin.HANDWRITTEN.value
WRITTEN = {kind.__name__ for kind in ENTITIES}
MADE_UP = (Origin.BORROWED, Origin.WORLD_MODEL)
"""Said of what nobody could describe, going by its looks, its name or its annotation."""


def _leave_out_what_is_elsewhere(saved: dict[str, typing.Any], describer: Describer) -> None:
    """
    Stores from before say of things whether they break or burn, and what materials are like.  Frames no longer do.  What
    a person has added of things that are not in the library stays, and so does what was seen.
    """
    kinds, slots, claims = saved["learned_kinds"], saved["learned_slots"], saved.get("claims", {})
    for name in {*kinds, *slots}:
        said_by = {Origin.MODEL.value, Origin.WORLD_MODEL.value}
        if name in WRITTEN or describer.on_file(name):
            said_by.add(WRITTEN_DOWN)
        kind = kinds.get(name)
        if kind and kind.origin.value in said_by:
            not_here = OF_MATERIALS if _is_material(kind.parent, kinds) else ()
            defaults = {slot: default for slot, default in kind.defaults.items() if slot not in not_here}
            kinds[name] = dataclasses.replace(kind, defaults=defaults, traits=without_what_is_elsewhere(kind.traits))
        if name in slots:
            slots[name] = [slot for slot in slots[name] if slot.name not in ELSEWHERE or slot.origin not in said_by]
        if name in claims:
            claims[name] = [claim for claim in claims[name] if claim.slot not in ELSEWHERE]


def _is_material(name: str, kinds: dict[str, Description]) -> bool:
    while name in kinds:
        name = kinds[name].parent
    return any(material.__name__ == name for material in MATERIALS)


def _correct(saved: dict[str, typing.Any], describer: Describer) -> set[str]:
    """
    What was copied from the library is as the library has it now, with the families that things have got since, and
    what a person has written down by now takes the place of what a model said.  Anything on file takes the place of a guess, such as
    milk that was once taken for a fruit by its looks.  What was seen of things is kept apart
    from that, and what somebody put into another family stays there.

    :return: the names of those that are to get their background from the library again.
    """
    renewed: set[str] = set()
    kinds, slots = saved["learned_kinds"], saved["learned_slots"]
    for name, kind in list(kinds.items()):
        written = describer.on_file(name)
        if written is not None and kind.origin in MADE_UP and not kind.formerly:
            kinds[name] = written
            slots[name] = [slot for slot in slots.get(name, ()) if slot.origin != Origin.BORROWED.value]
            for said in (saved.get("claims", {}), saved.get("trials", {})):
                said.pop(name, None)
            renewed.add(name)
            _add_with_families(kinds, written.parent, describer)
            continue
        if kind.origin not in (Origin.HANDWRITTEN, Origin.MODEL) or written is None:
            continue
        if written.origin is not Origin.HANDWRITTEN:
            if kind.origin is Origin.MODEL and not kind.formerly:  # its family is another one by now
                kinds[name] = dataclasses.replace(kind, parent=written.parent, why_here=written.why_here)
                _add_with_families(kinds, written.parent, describer)
            continue
        if kind.origin is Origin.MODEL:
            kind = dataclasses.replace(kind, defaults={}, traits=(), topics=())
            saved.get("claims", {}).pop(name, None)
            slots[name] = [slot for slot in slots.get(name, ()) if slot.origin != Origin.MODEL.value]
        parent = kind.parent if kind.formerly else written.parent
        is_same_sort = _sort(parent, kinds, describer) is _sort(kind.parent, kinds, describer)
        is_moved = parent != written.parent  # then it may lack what its usual family has
        before = {slot: d for slot, d in kind.defaults.items() if is_same_sort and (is_moved or d.because)}
        if name in slots:
            slots[name] = _as_on_file(slots[name], kind, written)
        by_others = {slot.name for slot in slots.get(name, ()) if slot.origin != WRITTEN_DOWN}
        kinds[name] = dataclasses.replace(
            written,
            parent=parent,
            formerly=kind.formerly,
            topics=kind.topics,
            defaults=before | written.defaults,
            parts=(*written.parts, *(part for part in kind.parts if part.name not in {p.name for p in written.parts})),
            traits=(*written.traits, *(trait for trait in kind.traits if trait.name in by_others)),
        )
        renewed.add(name)
        _add_with_families(kinds, parent, describer)
    return renewed


def _as_on_file(slots: typing.Iterable[Slot], kind: Description, written: Description) -> list[Slot]:
    """The background of a kind with what the library says of it now, instead of what was copied from there before."""
    copied, now = {trait.name for trait in kind.traits}, {trait.name: trait for trait in written.traits}
    return [
        now[slot.name].as_slot(WRITTEN_DOWN) if slot.origin == WRITTEN_DOWN and slot.name in now else slot
        for slot in slots
        if slot.origin != WRITTEN_DOWN or slot.name in now or slot.name not in copied
    ]


def _sort(name: str, kinds: dict[str, Description], describer: Describer) -> type[Entity] | None:
    """Whether something is a thing, a place or a substance."""
    seen = set()
    while name not in WRITTEN and name not in seen:
        seen.add(name)
        name = kinds[name].parent if name in kinds else describer.parent_of(name) or name
    kind = next((each for each in ENTITIES if each.__name__ == name), Entity)
    return next((sort for sort in (Item, Surface, Substance) if issubclass(kind, sort)), None)


def _add_with_families(kinds: dict[str, Description], name: str, describer: Describer) -> None:
    """What the library has under that name, and everything above it."""
    while name not in kinds and name not in WRITTEN and (found := describer.on_file(name)):
        kinds[name], name = found, found.parent


def _add_what_fits(actions: dict[str, ActionDescription], describer: Describer) -> None:
    """What is really of use for a role was not said of actions at first."""
    for name in actions.keys() & describer.written_actions.keys():
        written = {(role.name, role.kind): role.fits for role in describer.written_actions[name].roles}
        roles = (dataclasses.replace(r, fits=r.fits or written.get((r.name, r.kind))) for r in actions[name].roles)
        actions[name] = dataclasses.replace(actions[name], roles=tuple(roles))


def _bring_up_to_date(saved: dict[str, typing.Any], describer: Describer, settings: Settings) -> None:
    """Add to a store that was saved some time ago what was not said of its things then, as far as it is on file."""
    _add_what_fits(saved.get("learned_actions", {}), describer)
    kinds, slots = saved.setdefault("learned_kinds", {}), saved.setdefault("learned_slots", {})
    for name in WRITTEN & kinds.keys():  # there is a class for it by now
        del kinds[name]
    _leave_out_what_is_elsewhere(saved, describer)
    before = set(kinds)
    renewed = _correct(saved, describer) | (set(kinds) - before)
    for name, kind in kinds.items():
        if (written := describer.on_file(name)) is None:
            continue
        new = {slot: default for slot, default in written.defaults.items() if slot in SAID_LATER}
        kinds[name] = dataclasses.replace(
            kind, applicable_states=kind.applicable_states or written.applicable_states, defaults=new | kind.defaults
        )
        known = {slot.name for slot in slots.get(name, ())}
        most = settings.trusting.at_most if written.origin is Origin.MODEL else 1.0  # as if it was examined
        traits = [
            dataclasses.replace(each, confidence=min(each.confidence, most))
            for each in written.traits
            if (each.name in SAID_LATER or name in renewed) and each.name not in known
        ]
        if traits:
            slots[name] = [*slots.get(name, ()), *(trait.as_slot(written.origin.value) for trait in traits)]


@dataclass(kw_only=True)
class KnowledgeBase(Store):
    describer: Describer
    """Whoever is asked about things no class describes."""
    settings: Settings = field(default_factory=Settings)
    """Every number that is a matter of judgement.  They are not saved with what was learned."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.viewing = Viewing(self)
        """What kinds of things look like from each side."""
        self.peers: Peers | None = None
        """What new facts are held against while a whole library is taken in, which is the same for all of it."""
        self.adviser = Adviser(self)
        """Asks the describer about what nobody waits for."""
        self._classes = Classes(self)
        self._defaults = Defaults(self, self._classes, self.settings)
        self._experience = Experience(self, self._classes, self._defaults, self.settings)
        self._growth = Growth(self, self._classes, self._defaults)
        """What things would do if."""
        self._reshaping = Reshaping(self, self._classes, self._defaults, self._experience)

    @classmethod
    def load(
        cls,
        path: Path,
        describer: Describer,
        settings: Settings | None = None,
    ) -> KnowledgeBase:
        """
        :raises FileError: if the file is damaged, or from another version.
        """
        saved, revision = cls.read(path)
        with reading(path):
            knowledge = cls.of(saved, describer, settings)
        knowledge.revisions[path] = revision
        return knowledge

    @classmethod
    def of(cls, saved: dict[str, typing.Any], describer: Describer, settings: Settings | None = None) -> KnowledgeBase:
        """What was saved some time ago, with the frames as the library has them now."""
        settings, named = settings or Settings(), tuple(saved.get("learned_kinds", ()))
        saved = generalised(saved)
        for name in named:
            if (general := general_name(name)) != name:
                _add_with_families(saved["learned_kinds"], general, describer)
        _bring_up_to_date(saved, describer, settings)
        return cls(describer=describer, settings=settings, **saved)

    # Classes ---------------------------------------------------------------------------------------------

    @property
    def kinds(self) -> list[type[Entity]]:
        return self._classes.kinds

    def knows(self, name: str) -> bool:
        return self._classes.knows(name)

    def kind(self, name: str) -> type[Entity]:
        return self._classes.kind(name)

    def origin(self, kind: type[Frame]) -> Origin:
        return self._classes.origin(kind)

    def frame_class(self, name: str) -> type[Frame]:
        found = seen_in(name)
        if found and self.knows(found[0]):
            return self.viewing.view(*found)
        return self._classes.frame_class(name)

    def any_frame(self, name: str) -> type[Frame]:
        return self._classes.any_frame(name)

    def is_kind_of(self, name: str, ancestor: str) -> bool:
        return self._classes.is_kind_of(name, ancestor)

    def is_a_on_file(self, name: str, ancestor: str) -> bool:
        return self._classes.is_a_on_file(name, ancestor, self.describer.parent_of)

    @property
    def actions(self) -> list[type[Action]]:
        return self._classes.actions

    def knows_action(self, name: str) -> bool:
        return self._classes.knows_action(name)

    def action(self, name: str) -> type[Action]:
        return self._classes.action(name)

    def ways_to_do(self, action: type[Action]) -> list[type[Action]]:
        return self._classes.ways_to_do(action)

    @property
    def events(self) -> dict[str, EventDescription]:
        return self._classes.events

    def scene(self, name: str | None) -> type[Scene]:
        return self._classes.scene(name)

    @property
    def scenes(self) -> dict[str, type[Scene]]:
        return self._classes.scenes

    @property
    def scenarios(self) -> list[type[Scenario]]:
        return self._classes.scenarios

    @property
    def states(self) -> dict[str, StateDescription]:
        return self._classes.states

    @property
    def situations(self) -> dict[str, SituationDescription]:
        return self._classes.situations

    def situation(self, name: str) -> type[Situation]:
        return self._classes.situation(name)

    @property
    def stories(self) -> dict[str, StoryDescription]:
        return self._classes.stories

    def story(self, name: str) -> type[Story]:
        return self._classes.story(name)

    def is_case_of(self, name: str, general: str) -> bool:
        return self._classes.is_case_of(name, general)

    # What is typical -------------------------------------------------------------------------------------

    def parts(self, kind: type[Entity]) -> dict[str, type[Part]]:
        return self._defaults.parts(kind)

    def sharing(self, kind: type[Entity], slot: str) -> tuple[str, type[Part]] | None:
        return self._defaults.sharing(kind, slot)

    def expected_surfaces(self, scene: type[Scene], context: str | None = None) -> dict[str, Slot]:
        return self._defaults.expected_surfaces(scene, context)

    def usual_contents(self, surface: str, context: str | None = None) -> dict[str, float]:
        return self._defaults.usual_contents(surface, context)

    def purposes(self, kind: type[Entity]) -> tuple[str, ...]:
        return self._defaults.purposes(kind)

    def applicable_states(self, kind: type[Entity]) -> tuple[str, ...]:
        return self._defaults.applicable_states(kind)

    def if_made_of(self, kind: type[Entity], material: str, context: str | None = None) -> dict[str, Slot]:
        return self._defaults.if_made_of(kind, material, context)

    def is_declared(self, slot: str, kind: type[Frame]) -> bool:
        return self._defaults.is_declared(slot, kind)

    def substitutes(self, name: str) -> list[str]:
        return self._defaults.substitutes(name)

    def slots(self, kind: type[Frame], context: str | None = None) -> dict[str, Slot]:
        return self._defaults.slots(kind, context)

    def reasoned_slots(self, kind: type[Frame], context: str | None = None) -> dict[str, Reasoned]:
        return self._defaults.reasoned_slots(kind, context)

    def value_type(self, kind: type[Frame], slot_name: str) -> type:
        return self._defaults.value_type(kind, slot_name)

    def claim(self, frame: str, slot: str) -> Claim | None:
        return self._defaults.claim(frame, slot)

    def trust(self, kind: type[Frame], slot: str) -> Trust | None:
        return self._defaults.trust(kind, slot)

    def basis(self, kind: type[Frame], slot: str) -> tuple[Claim | None, list[Evidence]]:
        return self._defaults.basis(kind, slot)

    def said_before_looking(self, *, kind: type[Frame], slot: str) -> Claim | Slot | None:
        """What the default of a slot was before anything was observed.  None if nobody said anything."""
        return self._defaults.said_before_looking(kind=kind, slot=slot)

    def is_of_its_own(self, kind: type[Frame], slot: str) -> bool:
        return self._defaults.is_of_its_own(kind, slot)

    def signs(self) -> tuple[str, ...]:
        return self._defaults.signs()

    def slots_to_come(self) -> list[NewSlot]:
        return self._defaults.slots_to_come()

    def new_slot(self, name: str) -> NewSlot | None:
        return self._defaults.new_slot(name)

    def described_slot(self, name: str, kind: str) -> NewSlot | None:
        return self._defaults.described_slot(name, kind)

    def has_slot(self, name: str, kind: str) -> bool:
        return self._defaults.has_slot(name, kind)

    def expectations(self, action: type[Action]) -> list[Expectation]:
        return self._defaults.expectations(action)

    def transition(self, action: type[Action]) -> Transition:
        return self._defaults.transition(action)

    def looks(self, kind: str, side: str | None, context: str | None = None) -> dict[str, Slot]:
        return self.viewing.looks(kind, side, context)

    def noted(self, name: str) -> list[Evidence]:
        return self._defaults.noted(name)

    def sightings(self, name: str, slot: str) -> list[Evidence]:
        return self._defaults.sightings(name, slot)

    def observed_slots(self, name: str) -> set[str]:
        return self._defaults.observed_slots(name)

    def roles_of(self, name: str) -> list[type[Frame]]:
        return self._defaults.roles_of(name)

    # Who said it -----------------------------------------------------------------------------------------

    def note(self, frame: str, change: str, before: typing.Any = None) -> None:
        """Add to the history, and remember which model it was if a model said it."""
        super().note(frame, change, before)
        if change.endswith("(model)"):
            self.authors.setdefault(frame, self.describer.name)

    def author(self, frame: str, origin: str) -> str:
        """Where a frame comes from, in words, with the name of the model if it was one."""
        return f"{origin}: {self.authors[frame]}" if origin == "model" and frame in self.authors else origin

    # What was observed -----------------------------------------------------------------------------------

    def record(self, evidence: Evidence, varies: bool = False) -> None:
        self._experience.record(evidence, varies)

    def record_now(self, evidence: Evidence) -> None:
        self._experience.record_now(evidence)

    def absorb(self, episode: Episode) -> list[Conflict]:
        return self._experience.absorb(episode)

    def raise_conflict(self, conflict: Conflict) -> None:
        self._experience.raise_conflict(conflict)

    def has_happened(self, happening: Happening) -> None:
        self._experience.has_happened(happening)

    def remember_odd(self, odd: OddSituation) -> None:
        self._experience.remember_odd(odd)

    # New frames ------------------------------------------------------------------------------------------

    def kind_or_new(self, name: str, parent: type[Entity]) -> type[Entity]:
        return self._growth.kind_or_new(name, parent)

    def closest(self, name: str, parent: type[Entity]) -> str | None:
        return self._growth.closest(name, parent)

    def nearest_by_name(self, *, name: str, parent: type[Entity]) -> str | None:
        """The frame that a name itself points to, without getting to know it."""
        return self._growth.nearest_by_name(name=name, parent=parent)

    def learn_kind(self, description: Description) -> None:
        self._growth.learn_kind(description)

    def learn_part(self, kind: str, part: PartOf) -> bool:
        return self._growth.learn_part(kind, part)

    def action_or_new(self, name: str, goal: Goal | None = None, instruction: str | None = None) -> type[Action]:
        return self._growth.action_or_new(name, goal, instruction)

    def learn_action(self, description: ActionDescription) -> None:
        self._growth.learn_action(description)

    def action_for(self, goal: Goal) -> str | None:
        return self._growth.action_for(goal)

    def usual_filler(
        self, action: type[Action], role: str, given: dict[str, str], instruction: str, is_needed: bool = True
    ) -> str | None:
        return self._growth.usual_filler(action, role, given, instruction, is_needed)

    def event_or_new(self, name: str, clause: str) -> type[Event]:
        return self._growth.event_or_new(name, clause)

    def learn_event(self, description: EventDescription) -> EventDescription:
        return self._growth.learn_event(description)

    def new_scene(self, name: str | None, surfaces: tuple[str, ...]) -> type[Scene] | None:
        return self._growth.new_scene(name, surfaces)

    def learn_scene(self, description: SceneDescription) -> type[Scene]:
        return self._growth.learn_scene(description)

    def scenario(self, general: type[Scenario], occasion: str | None) -> type[Scenario]:
        return self._growth.scenario(general, occasion)

    def state_or_new(self, word: str) -> type[RoomState]:
        return self._growth.state_or_new(word)

    def learn_situation(self, description: SituationDescription) -> type[Situation]:
        return self._growth.learn_situation(description)

    def get_ready_to_see(self, slots: typing.Collection[str]) -> None:
        self._growth.get_ready_to_see(slots)

    def learn_scenario(self, description: ScenarioDescription) -> type[Scenario]:
        return self._growth.learn_scenario(description)

    @property
    def cues(self) -> dict[str, Cue]:
        """What can be concluded from what is seen."""
        return {f"{cue.sign}: {cue.slot}": cue for cue in CUES} | self.learned_cues

    @property
    def advice(self) -> list[Advice]:
        """What to try if something is not what it seemed to be, what was learned last first."""
        return [*reversed(self.learned_advice), *ADVICE]

    def enquiries_about(self, kind: str) -> list[Enquiry]:
        """What to find out about such a thing before it is used."""
        return [e for e in (*self.learned_enquiries, *ENQUIRIES) if self.is_kind_of(kind, e.kind)]

    def learn_applicable_state(self, state: str, kind: str) -> None:
        self._growth.learn_applicable_state(state, kind)

    def learn_more(self, kind: str, told: Told, topic: Topic) -> None:
        self._growth.learn_more(kind, told, topic)

    def lacks(self, kind: str, slot: str) -> bool:
        return self._defaults.lacks(self.any_frame(kind), slot)

    def slot_like(self, name: str, kind: type[Frame]) -> Slot | None:
        return self._defaults.slot_like(name, kind)

    def is_about_a_moment(self, slot: Slot) -> bool:
        return self._defaults.is_about_a_moment(slot)

    def learn_value(self, frame: str, slot: Slot, default: Default) -> None:
        self._growth.learn_value(frame, slot, default)

    def learn_uses(self, kind: str, uses: typing.Iterable[Use]) -> None:
        self._growth.learn_uses(kind, uses)

    def learn_advice(self, advice: Advice) -> None:
        self._growth.learn_advice(advice)

    @property
    def procedures(self) -> Procedures:
        """What the frames do by themselves if something is needed, unknown, new or does not fit."""
        return Procedures(self)

    def fill(self, kind: str, topic: Topic) -> bool:
        return self._growth.fill(kind, topic)

    def learn_cue(self, cue: Cue) -> None:
        self._growth.learn_cue(cue)

    def make_room_for(self, slot: str, kind: str) -> None:
        self._growth.make_room_for(slot, kind)

    def learn_story(self, description: StoryDescription) -> type[Story]:
        return self._growth.learn_story(description)

    def learn_slot(self, kind: type[Frame], slot: Slot) -> None:
        self._growth.learn_slot(kind, slot)

    def learn_background(self, frame: str, traits: typing.Iterable[Trait], origin: str) -> None:
        self._growth.learn_background(frame, traits, origin)

    def enrich(self, frame: str) -> list[str]:
        return self._growth.enrich(frame)

    def get_to_know_slot(self, name: str, kind: str) -> None:
        self._growth.get_to_know_slot(name, kind)

    # Changing frames -------------------------------------------------------------------------------------

    def move_kind(self, name: str, parent: str) -> None:
        self._reshaping.move_kind(name, parent)

    def settle(self, conflict: Conflict, value: Value, everywhere: bool = False) -> None:
        self._reshaping.settle(conflict, value, everywhere)

    def merge(self, name: str, into: str) -> None:
        self._reshaping.merge(name, into)

    def merge_all(self, names: dict[str, str]) -> None:
        self._reshaping.merge_all(names)

    def set_distinct(self, one: str, other: str) -> None:
        self._reshaping.set_distinct(one, other)

    def add_case(self, case: Case) -> None:
        self._reshaping.add_case(case)
