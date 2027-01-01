"""
New frames: asking for a description of what nobody knows, and taking over one that passed the checks.
"""

from __future__ import annotations

import dataclasses
import typing

from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.applicable_states import APPLICABLE_STATES, NEEDED_FOR
from kr_systems.knowledge_systems.frames.frame_classes.attached import Trigger
from kr_systems.knowledge_systems.frames.frame_classes.background import Trait
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity
from kr_systems.knowledge_systems.frames.frame_classes.events import Event, EventDescription
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import UnknownActionError, UnknownFrameError
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.generated import ActionDescription, Goal, NewSlot
from kr_systems.knowledge_systems.frames.frame_classes.hints import Advice
from kr_systems.knowledge_systems.frames.frame_classes.looks import Cue
from kr_systems.knowledge_systems.frames.frame_classes.parts import Part, PartOf
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import Scenario, ScenarioDescription, SetTable
from kr_systems.knowledge_systems.frames.frame_classes.scenes import Scene, SceneDescription
from kr_systems.knowledge_systems.frames.frame_classes.situations import Situation, SituationDescription
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value
from kr_systems.knowledge_systems.frames.frame_classes.states import RoomState
from kr_systems.knowledge_systems.frames.frame_classes.stories import Story, StoryDescription
from kr_systems.knowledge_systems.frames.knowledge.checks import brings_about
from kr_systems.knowledge_systems.frames.knowledge.classes import Classes
from kr_systems.knowledge_systems.frames.knowledge.conflicts import DisputedFact
from kr_systems.knowledge_systems.frames.knowledge.defaults import Defaults
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Default, Description, Origin, Usual
from kr_systems.knowledge_systems.frames.knowledge.examining import Examination, claims_of
from kr_systems.knowledge_systems.frames.knowledge.placing import only_what_differs
from kr_systems.knowledge_systems.frames.knowledge.renaming import renamed
from kr_systems.knowledge_systems.frames.knowledge.store import Store
from kr_systems.knowledge_systems.frames.knowledge.topics import Told, Topic
from kr_systems.knowledge_systems.frames.knowledge.trust import Trust
from kr_systems.knowledge_systems.frames.knowledge.uses import USES, Use
from kr_systems.knowledge_systems.frames.knowledge.wording import Wording

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase


class Growth:
    def __init__(self, knowledge: KnowledgeBase, classes: Classes, defaults: Defaults):
        """
        :param knowledge: what a describer is shown, and where what it says is kept.
        """
        self._knowledge = knowledge
        self._store: Store = knowledge
        self._classes = classes
        self._defaults = defaults

    def kind_or_new(self, name: str, parent: type[Entity]) -> type[Entity]:
        """The class for a name, made up on the spot if nobody can describe it."""
        name = self._store.canonical(name)
        if not self._classes.knows(name):
            parent = self._family_on_file(name, parent)
            described = self._knowledge.adviser.describe(name, parent) or (self._closest(name, parent),)
            for description in described:
                self._learn_kind(description)
            for description in described:  # not before, for somebody else may be asked about them
                self._get_to_know_parts(description)
        return self._classes.kind(name)

    def _family_on_file(self, name: str, parent: type[Entity]) -> type[Entity]:
        """
        The family that a kind has where it is written down, also if somebody expects another one.  Otherwise a model would be asked to
        make up what is known, such as a door or milk that can be picked up.
        """
        above = self._knowledge.describer.parent_of(name)
        while above and not self._classes.knows(above):
            above = self._knowledge.describer.parent_of(above)
        if not above:
            return parent
        family = self._classes.kind(above)
        is_related = issubclass(parent, family) or issubclass(family, parent)
        return parent if is_related else family

    def closest(self, name: str, parent: type[Entity]) -> str | None:
        """The frame that a name itself points to: a carafe is a jug, and a fish knife a knife."""
        if found := self.nearest_by_name(name=name, parent=parent):
            Wording(knowledge=self._knowledge).get_to_know(found)
        return found

    def nearest_by_name(self, *, name: str, parent: type[Entity]) -> str | None:
        """The same as :meth:`closest`, which may be a frame that is only on file.  Nothing is learned from asking."""
        found = Wording(knowledge=self._knowledge).nearest(name, parent)
        return found.frame if found and found.frame != name else None

    def _closest(self, name: str, parent: type[Entity]) -> Description:
        """For something that nobody can describe: what its name says that it is a sort of, or nothing but the role."""
        if general := self.closest(name, parent):
            summary = f"Never seen. By its name it is a sort of {general}, or another word for it."
            return Description(name=name, parent=general, summary=summary, origin=Origin.BORROWED)
        return Description(name=name, parent=parent.__name__, summary="Never seen.", origin=Origin.BORROWED)

    def learn_kind(self, description: Description) -> None:
        self._learn_kind(description)
        self._get_to_know_parts(description)

    def _get_to_know_parts(self, description: Description) -> None:
        for part in description.parts:
            self.kind_or_new(part.kind, Part)

    def _learn_kind(self, description: Description) -> None:
        description = only_what_differs(self._knowledge, renamed(description, self._store.aliases))
        before = self._store.learned_kinds.get(description.name)
        change = "described anew as" if before else "new,"
        self._store.note(
            description.name, f"{change} a kind of {description.parent} ({description.origin.value})", before
        )
        self._classes.add_kind(description)
        self._store.version += 1
        self._store.learned_kinds[description.name] = description
        self._forget_claims(description.name, description.defaults)
        if description.origin is Origin.MODEL:
            units = {
                name: slot.unit for name, slot in self._defaults.slots(self._classes.kind(description.name)).items()
            }
            told = {name: (d.value, units.get(name), d.because) for name, d in description.defaults.items()}
            self._examine(description.name, told, "what it is like")
        self.learn_background(description.name, description.traits, description.origin.value)
        if description.topics:
            self._store.told[description.name] = description.topics
        if description.origin in (Origin.BORROWED, Origin.WORLD_MODEL):
            self._store.trials.setdefault(description.name, 0)

    def learn_part(self, kind: str, part: PartOf) -> bool:
        """Things of a kind have a part that nobody mentioned.  False if that says too much about too many things."""
        if kind not in self._store.learned_kinds:
            return False
        self.learn_slot(self._classes.kind(kind), part.slot)
        return True

    def action_or_new(self, name: str, goal: Goal | None = None, instruction: str | None = None) -> type[Action]:
        """
        The class for an action, described and made now if it is unknown.  Of an action that is
        known only in general, the first way to do it.
        """
        if not self._classes.knows_action(name):
            descriptions = self._knowledge.describer.describe_action(self._knowledge, name, goal, instruction)
            if not descriptions:
                raise UnknownActionError(f"I do not know how to do {name}, and nobody could describe it.")
            for description in descriptions:
                self.learn_action(description)
        ways = self._classes.ways_to_do(self._classes.action(name))
        if not ways:
            raise UnknownActionError(f"I know {name} only in general, and no way to do it.")
        return ways[0]

    def learn_action(self, description: ActionDescription) -> None:
        """Take over a description that passed the checks, with the slots it relies on."""
        description = renamed(description, self._store.aliases)
        family = f", a kind of {description.parent}" if description.parent else ""
        self._store.note(
            description.name,
            f"new action{family} ({description.origin})",
            self._store.learned_actions.get(description.name),
        )
        self._learn_slots(description.new_slots)
        self._classes.add_action(description)
        self._store.learned_actions[description.name] = description
        if description.origin == Origin.MODEL.value:
            told = {p.name: (p.typical, p.unit, "") for p in description.parameters}
            self._examine(description.name, told, "how it is done")
        self.learn_background(description.name, description.traits, description.origin)
        self._store.trials.setdefault(description.name, 0)

    def _learn_slots(self, slots: tuple[NewSlot, ...]) -> None:
        for new in slots:
            if not self._defaults.is_declared(new.name, self._classes.kind(new.kind)):
                self.learn_slot(self._classes.kind(new.kind), new.as_slot())

    def action_for(self, goal: Goal) -> str | None:
        """An action that brings something about, asking for a new one if none is known."""
        kind = self._classes.kind(goal.kind)
        for action in self._classes.actions:
            if not action.is_general and brings_about(action, goal, kind):
                return action.__name__
        descriptions = self._knowledge.adviser.describe_way_to(goal)
        for description in descriptions:
            self.learn_action(description)
        return descriptions[-1].name if descriptions else None

    def usual_filler(
        self, action: type[Action], role: str, given: dict[str, str], instruction: str, is_needed: bool = True
    ) -> str | None:
        """
        What plays a role that the instruction does not mention.

        :param is_needed: whether nothing can be done without an answer.
        """
        for usual in self._store.usual_fillers:
            if (usual.action, usual.role, usual.given) == (action.__name__, role, given):
                return usual.filler
        if is_needed:
            filler = self._knowledge.describer.name_filler(self._knowledge, action, role, instruction)
        else:
            filler = self._knowledge.adviser.name_filler(action, role, instruction)
        if filler:
            self._store.usual_fillers.append(Usual(action=action.__name__, role=role, given=given, filler=filler))
        return filler

    def event_or_new(self, name: str, clause: str) -> type[Event]:
        """
        The frame for a sort of event, described now if it is unknown.  If it is something the robot
        can do as well, somebody else did it, with the same effects.
        """
        name = self._store.canonical(name)
        if name in self._classes.events:
            description = self._classes.events[name]
        elif name not in self._store.learned_actions and (
            new := self._knowledge.describer.describe_event(self._knowledge, name, clause)
        ):
            description = self.learn_event(new)
        else:
            try:
                self.action_or_new(name, None, clause)
                description = EventDescription.of_action(self._classes.action(name).described_by)
            except (UnknownActionError, AttributeError) as error:
                raise UnknownActionError(f"I do not know what it means when this happens: {clause!r}.") from error
        self._learn_slots(description.new_slots)
        return description.make_class(self._classes.kind)

    def learn_event(self, description: EventDescription) -> EventDescription:
        description = renamed(description, self._store.aliases)
        before = self._store.learned_events.get(description.name)
        self._store.learned_events[description.name] = description
        change = "described anew" if before else "new event"
        self._store.note(description.name, f"{change} ({description.origin})", before)
        self.learn_background(description.name, description.traits, description.origin)
        return description

    def new_scene(self, name: str | None, surfaces: tuple[str, ...]) -> type[Scene] | None:
        """
        Have a sort of room described that there is no frame for.

        :param name: what somebody called it, or None if only its surfaces are known.
        """
        description = self._knowledge.adviser.describe_scene(name, surfaces)
        return self.learn_scene(description) if description else None

    def learn_scene(self, description: SceneDescription) -> type[Scene]:
        description = renamed(description, self._store.aliases)
        self._store.note(description.name, f"new sort of room ({description.origin})")
        self._store.learned_scenes[description.name] = description
        made = self._classes.add_scene(description)
        self.learn_background(description.name, description.traits, description.origin)
        self._store.version += 1
        return made

    def scenario(self, general: type[Scenario], occasion: str | None) -> type[Scenario]:
        """The frame for an occasion, described now if it is unknown.  Without one, the first there is."""
        if issubclass(general, RoomState):
            return self.state_or_new(occasion)
        for scenario in self._classes.scenarios:
            if issubclass(scenario, general) and occasion in (None, scenario.occasion):
                return scenario
        description = (
            self._knowledge.describer.describe_scenario(self._knowledge, occasion)
            if issubclass(SetTable, general)
            else None
        )
        if description is None:
            known = ", ".join(s.occasion for s in self._classes.scenarios if issubclass(s, general))
            raise UnknownActionError(f"I do not know {general.__name__} for {occasion}. I know it for: {known}.")
        return self.learn_scenario(description)

    def state_or_new(self, word: str) -> type[RoomState]:
        """The frame for how a room should be, described now if it is unknown."""
        if word not in self._classes.states:
            description = self._knowledge.describer.describe_state(self._knowledge, word)
            if description is None:
                raise UnknownActionError(f"I do not know what it takes for a room to be {word}.")
            self._store.learned_states[word] = renamed(description, self._store.aliases)
            family = f", a kind of {self._classes.states[description.parent].class_name}" if description.parent else ""
            self._store.note(description.class_name, f"new end state{family} ({description.origin})")
            self._classes.add_state(description)
            self.learn_background(description.class_name, description.traits, description.origin)
        self._learn_slots(self._classes.state(word).described_by.new_slots)
        return self._classes.state(word)

    def learn_situation(self, description: SituationDescription) -> type[Situation]:
        description = renamed(description, self._store.aliases)
        family = f", a kind of {description.parent}" if description.parent else ""
        self._store.note(description.name, f"new situation{family} ({description.origin})")
        self._store.learned_situations[description.name] = description
        self._classes.add_situation(description)
        self.learn_background(description.name, description.traits, description.origin)
        self._store.version += 1
        return self._classes.situation(description.name)

    def get_ready_to_see(self, slots: typing.Collection[str]) -> None:
        """Make room for properties that somebody observes, as far as they tell one situation from another."""
        for situation in self._classes.situations.values():
            self._learn_slots(tuple(new for new in situation.new_slots if new.name in slots))

    def learn_scenario(self, description: ScenarioDescription) -> type[Scenario]:
        description = renamed(description, self._store.aliases)
        self._store.note(f"{description.occasion.capitalize()}Table", f"new end state ({description.origin})")
        self._store.learned_scenarios[description.occasion] = description
        made = self._classes.add_scenario(description)
        self.learn_background(made.__name__, description.traits, description.origin)
        return made

    def learn_story(self, description: StoryDescription) -> type[Story]:
        description = renamed(description, self._store.aliases)
        family = f", a kind of {description.parent}" if description.parent else ""
        self._store.note(description.name, f"new story{family} ({description.origin})")
        self._store.learned_stories[description.name] = description
        self._classes.add_story(description)
        self.learn_background(description.name, description.traits, description.origin)
        self._store.version += 1
        return self._classes.story(description.name)

    def learn_cue(self, cue: Cue) -> None:
        self._store.note(cue.kind, f"{cue.sign} now tells about {cue.slot} ({cue.origin})")
        self._store.learned_cues[f"{cue.sign}: {cue.slot}"] = cue

    def make_room_for(self, slot: str, kind: str) -> None:
        """Things of that kind get a slot for a truth value that somebody asks about, or concludes."""
        about = NewSlot(kind=kind, name=slot, yes_or_no=True, transient=kind != "Surface")
        self._learn_slots((about,))
        self.learn_applicable_state(slot, kind)

    def learn_applicable_state(self, state: str, kind: str) -> None:
        """A state turns out to apply to things of that kind, although nobody expected it."""
        needed, known = NEEDED_FOR.get(state), self._defaults.applicable_states(self._classes.kind(kind))
        if needed is None or needed in known:
            return
        before = self._store.learned_applicable_states.get(kind, ())
        self._store.learned_applicable_states[kind] = (*before, needed)
        self._store.note(kind, f"{needed}, as it turned out")
        self._store.version += 1

    def fill(self, kind: str, topic: Topic) -> bool:
        """Ask about one topic that nothing waits for.  False if nobody has anything to say."""
        told = self._knowledge.adviser.tell_more(kind, topic)
        if told is None:
            return False
        self.learn_more(kind, told, topic)
        return True

    def learn_more(self, kind: str, told: Told, topic: Topic) -> None:
        """Take over what somebody says of a kind of thing.  It fills gaps, and replaces nothing that a person wrote."""
        origin, frame = self._knowledge.describer.origin, self._classes.kind(kind)
        self._fill_gaps(frame, told.defaults, topic.value)
        self.learn_background(kind, told.traits, origin)
        for part in told.parts:
            self.kind_or_new(part.kind, Part)
            self.learn_slot(frame, part.slot)
        self._learn_hints(kind, told)
        self._store.told[kind] = tuple(dict.fromkeys([*self._store.told.get(kind, ()), topic.value]))

    def _fill_gaps(self, frame: type[Frame], defaults: dict[str, Default], question: str) -> None:
        """Slots that nobody has said anything about get what somebody says now.  Everything else stays as it is."""
        origin, name = self._knowledge.describer.origin, frame.__name__
        known = self._defaults.slots(frame)
        new = {
            slot: default.in_slot(known[slot], origin=origin)
            for slot, default in defaults.items()
            if slot in known and self._defaults.lacks(frame, slot)
        }
        if new:
            kept = [slot for slot in self._store.learned_slots.get(name, []) if slot.name not in new]
            self._store.learned_slots[name] = [*kept, *new.values()]
            self._store.version += 1
        self._store.note(name, f"{question}: {', '.join(new) or 'told'} ({origin})")
        if origin == Origin.MODEL.value:
            claimed = {n: (defaults[n].value, slot.unit, defaults[n].because) for n, slot in new.items()}
            self._examine(name, claimed, question)

    def learn_value(self, frame: str, slot: Slot, default: Default) -> None:
        """
        Take over what somebody says of one slot, if nobody has said anything of it yet.  A slot that only other frames have
        becomes background of this one.
        """
        kind = self._classes.any_frame(frame)
        if slot.name in self._defaults.slots(kind):
            self._fill_gaps(kind, {slot.name: default}, Trigger.IF_NEEDED.value)
            return
        trait = Trait(
            name=slot.name,
            value=default.value,
            confidence=default.confidence,
            unit=slot.unit,
            because=default.because,
            least=default.least,
            most=default.most,
        )
        self.learn_background(frame, (trait,), self._knowledge.describer.origin)

    def learn_uses(self, kind: str, uses: typing.Iterable[Use]) -> None:
        """Link a thing to the actions that it is used for.  What was said before stays."""
        known = {(use.thing, use.action, use.role) for use in self._store.learned_uses}
        if new := [use for use in uses if (use.thing, use.action, use.role) not in known]:
            self._store.learned_uses += new
            self._store.version += 1
        self._store.note(kind, f"{USES}: {', '.join(f'{use.action}.{use.role}' for use in new) or 'told'}")
        self._store.told[kind] = tuple(dict.fromkeys([*self._store.told.get(kind, ()), USES]))

    def learn_advice(self, advice: Advice) -> None:
        if advice not in self._store.learned_advice:
            self._store.learned_advice.append(advice)
            self._store.note(advice.kind, f"{advice} ({advice.origin})")
            self._store.version += 1

    def _learn_hints(self, kind: str, told: Told) -> None:
        for name in told.applicable_states:
            self.learn_applicable_state(APPLICABLE_STATES[name].states[0], kind)
        if told.serves:
            before = self._store.learned_purposes.get(kind, ())
            self._store.learned_purposes[kind] = tuple(dict.fromkeys([*before, *told.serves]))
        for cue in told.cues:
            self.learn_cue(cue)
        self._store.learned_advice += [a for a in told.advice if a not in self._store.learned_advice]
        for enquiry in told.enquiries:
            self.make_room_for(enquiry.slot, kind)
        self._store.learned_enquiries += [e for e in told.enquiries if e not in self._store.learned_enquiries]

    def learn_slot(self, kind: type[Frame], slot: Slot) -> None:
        self._store.note(kind.__name__, f"new slot {slot.name}")
        self._store.learned_slots.setdefault(kind.__name__, []).append(slot)
        self._store.version += 1

    def learn_background(self, frame: str, traits: typing.Iterable[Trait], origin: str) -> None:
        """What people know about something besides.  It takes the place of what was said of it under the same name."""
        if not (new := {trait.name: trait.as_slot(origin) for trait in traits}):
            return
        kept = [slot for slot in self._store.learned_slots.get(frame, []) if slot.name not in new]
        self._store.learned_slots[frame] = [*kept, *new.values()]
        self._store.note(frame, f"background: {', '.join(new)} ({origin})")
        self._forget_claims(frame, new)
        self._store.version += 1
        if origin == Origin.MODEL.value:
            told = {trait.name: (trait.value, trait.unit, trait.because) for trait in traits}
            self._examine(frame, told, "what else is known of it")

    def _forget_claims(self, frame: str, slots: typing.Collection[str]) -> None:
        """Somebody describes them anew."""
        if frame in self._store.claims:
            self._store.claims[frame] = [claim for claim in self._store.claims[frame] if claim.slot not in slots]

    def _examine(self, frame: str, told: dict[str, tuple[Value, str | None, str]], question: str) -> None:
        """Keep what a model said as claims, each with how far it can be relied on."""
        if not told:
            return
        self._forget_claims(frame, told)  # what is said now is not to be judged by what was said before
        self._store.version += 1
        before = self._store.claims.get(frame, [])
        claims = claims_of(told, by=self._knowledge.describer.name, question=question)
        examined = Examination(knowledge=self._knowledge).of(self._classes.any_frame(frame), claims)
        self._store.claims[frame] = [*before, *examined]
        self._store.version += 1
        for claim in examined:
            if claim.trust is not Trust.PLAUSIBLE:
                self._store.note(frame, f"{claim.slot} is not used: {claim}")
            if claim.trust is Trust.DISPUTED:
                conflict = DisputedFact(
                    kind=frame,
                    slot=claim.slot,
                    context="every room",
                    unit=claim.unit,
                    said=claim.value,
                    objection=claim.objection,
                )
                self._knowledge.raise_conflict(conflict)

    def enrich(self, frame: str) -> list[str]:
        """
        Ask what else people know about something that there is a frame for, whoever wrote that.

        :return: the names of the slots that are new.
        :raises UnknownFrameError: if there is no such frame.
        """
        frame = self._store.canonical(frame)
        try:
            known = self._defaults.slots(self._classes.any_frame(frame))
        except KeyError as error:
            raise UnknownFrameError(f"There is no frame {frame}.") from error
        new = [trait for trait in self._knowledge.adviser.describe_background(frame) if trait.name not in known]
        self.learn_background(frame, new, self._knowledge.describer.origin)
        return [trait.name for trait in new]

    def get_to_know_slot(self, name: str, kind: str) -> None:
        """Something is said of a thing that no frame mentions, so find out whether it means anything."""
        if (new := self._knowledge.adviser.describe_slot(name, kind)) is not None:
            self._learn_slots((dataclasses.replace(new, transient=True),))
