"""
Lays out what is stored as the objects in ``known.py``.  They are a copy of how things are at that moment, and do not follow what
is learned later.
"""

from __future__ import annotations

import typing
from collections.abc import Iterable

import kr_systems as core

from kr_systems.knowledge_systems.frames.frame_classes.applicable_states import NEEDED_FOR, ONLY_FOR
from kr_systems.knowledge_systems.frames.frame_classes.events import EventDescription
from kr_systems.knowledge_systems.frames.frame_classes.expectations import Expectation
from kr_systems.knowledge_systems.frames.frame_classes.expressions import Fixed, SlotOf, parse
from kr_systems.knowledge_systems.frames.frame_classes.fixed import fixed_facts
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.generated import GeneratedAction, Role, usual_repair
from kr_systems.knowledge_systems.frames.frame_classes.materials import Material
from kr_systems.knowledge_systems.frames.frame_classes.movements import MOVEMENTS
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import SetTable
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value, accepted_kind
from kr_systems.knowledge_systems.frames.frame_classes.states import StateDescription
from kr_systems.knowledge_systems.frames.frame_classes.transitions import Snapshot, Transition
from kr_systems.knowledge_systems.frames.frame_classes.values import FrameWord
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.checks import role_kinds
from kr_systems.knowledge_systems.frames.knowledge.describer import Describer
from kr_systems.knowledge_systems.frames.knowledge.doubting import Doubts
from kr_systems.knowledge_systems.frames.knowledge.evidence import Source, agree
from kr_systems.knowledge_systems.frames.knowledge.specific import GENERAL
from kr_systems.knowledge_systems.frames.knowledge.suitability import suited_for
from kr_systems.knowledge_systems.frames.knowledge.trust import Claim
from kr_systems.knowledge_systems.frames.knowledge.wording import Wording
from kr_systems.knowledge_systems.frames.asking.known import (
    NOT_KNOWN,
    Catalogue,
    KnownAction,
    KnownAspect,
    KnownChange,
    KnownClue,
    KnownCondition,
    KnownEndState,
    KnownEvent,
    KnownFrame,
    KnownMaterial,
    KnownMoment,
    KnownMovement,
    KnownRole,
    KnownRoom,
    KnownSituation,
    KnownSlot,
    KnownStage,
    KnownStep,
    KnownStory,
    KnownThing,
)


def lay_out(knowledge: KnowledgeBase, context: str | None = None, library: Describer | None = None) -> Catalogue:
    """
    Every frame that is known so far, each referring to the others.  The describer of the knowledge base is not asked for
    anything, since that may be a language model.

    :param context: the home whose own experience counts as well.
    :param library: who is asked for second-best places and vessels, which are not stored.  It has to know them by heart.
    """
    return Layout(knowledge, context, library).catalogue


class Layout:
    """First every frame is there, and then they are told about each other."""

    def __init__(self, knowledge: KnowledgeBase, context: str | None, library: Describer | None):
        self.knowledge = knowledge
        self.context = context
        self.library = library
        self._is_complete = False
        self.wording = Wording(knowledge=knowledge)
        self.catalogue = Catalogue(aliases=GENERAL | knowledge.aliases)
        self.catalogue.find_doubts = self._find_doubts
        self.catalogue.find_basis = self._find_basis
        self.catalogue.is_borrowed = self._is_borrowed
        self._add(self._add_frames())

    def _find_doubts(self) -> dict[tuple[str, str], str]:
        return {(doubt.frame, doubt.slot): doubt.why for doubt in Doubts(self.knowledge).all()}

    def _find_basis(self, slot: KnownSlot) -> tuple[str | None, tuple[core.Evidence, ...]]:
        """The model that said so, if one did, and what was seen, held against what was said before anybody looked."""
        kind = self._kind(slot.frame)
        claim, seen = self.knowledge.basis(kind, slot.name)
        if any(each.source is Source.PERSON for each in seen):  # what a person said takes the place of it
            return None, ()
        said = claim or self.knowledge.said_before_looking(kind=kind, slot=slot.name)
        tolerance = self.knowledge.settings.learning.tolerance
        evidence = tuple(
            core.Evidence(
                agrees=_bears_out(seen=each.value, said=said, now=slot.typical, tolerance=tolerance),
                what=f"{slot.name} {each.value}",
                source=each.source.value,
                is_simulation=each.source is Source.SIMULATION,
            )
            for each in seen
        )
        return said.by if isinstance(said, Claim) else None, evidence

    def _is_borrowed(self, slot: KnownSlot) -> bool:
        """Whether it rests on nothing but a guessed family: nobody said it of the thing, and it was not seen."""
        claim, seen = self.knowledge.basis(self._kind(slot.frame), slot.name)
        return slot.typical is not None and slot.frame.has_guessed_family and claim is None and not seen

    def _add_frames(self) -> list[KnownFrame]:
        """A frame for everything that has none here yet, still empty."""
        knowledge, new = self.knowledge, []
        things, actions = ({kind.__name__: kind for kind in kinds} for kinds in (knowledge.kinds, knowledge.actions))
        events = {name: knowledge.any_frame(name) for name in knowledge.events}
        self.end_states = {state.class_name: state for state in knowledge.states.values()}
        for sort, kinds, record in (
            ("movement", MOVEMENTS, KnownMovement),
            ("end state", {name: knowledge.any_frame(name) for name in self._end_state_names()}, KnownEndState),
            ("story", {name: knowledge.story(name) for name in knowledge.stories}, KnownStory),
            ("situation", {name: knowledge.situation(name) for name in knowledge.situations}, KnownSituation),
            ("room", knowledge.scenes, KnownRoom),
            ("event", events, KnownEvent),
            ("action", actions, KnownAction),
            ("thing", things, KnownThing),
        ):
            for name, kind in kinds.items():
                known = self.catalogue.frames.get(name)
                if known is None or known.sort != sort and not self._is_complete:
                    self.catalogue.frames[name] = self._frame(name, kind, sort, record)
                    new.append(self.catalogue.frames[name])
        return [frame for frame in new if self.catalogue.frames[frame.name] is frame]

    def _add(self, frames: list[KnownFrame]) -> None:
        """What new frames say, once all of them are there."""
        for frame in frames:
            self._add_slots(frame, self._kind(frame))
        self.catalogue.slots |= {*NEEDED_FOR}
        for frame in frames:
            LAID_OUT.get(type(frame), lambda *_: None)(self, frame)
        self._add_uses()
        self._is_complete = True

    def take_in_what_is_new(self) -> None:
        """
        Everything that was learned since then: new frames, and what is usual by now for the others.  The frames that somebody has
        already stay the same objects, and say the new values.
        """
        asking, self.catalogue.asking = self.catalogue.asking, None  # nobody needs a value for this
        before = list(self.catalogue.frames.values())
        new = self._add_frames()
        for frame in before:
            if frame.sort in ("thing", "action"):
                frame.slots.clear()
                self._add_slots(frame, self._kind(frame))
                if frame.sort == "thing":
                    self.thing(frame)
        self._add(new)
        self.catalogue.forget_what_follows()
        self.catalogue.asking = asking

    def _add_uses(self) -> None:
        """What plays a role in an action although the frame of the action does not say so."""
        for frame in self.catalogue.frames.values():
            if isinstance(frame, KnownAction):
                frame.also_used.clear()
        for use in self.knowledge.learned_uses:
            action, thing = self.catalogue.find(use.action), self.catalogue.find(use.thing)
            if isinstance(action, KnownAction) and thing:
                action.also_used.setdefault(use.role, []).append(thing)

    def _end_state_names(self) -> list[str]:
        return [*self.end_states, *(kind.__name__ for kind in self.knowledge.scenarios)]

    def _kind(self, frame: KnownFrame) -> type[Frame]:
        return MOVEMENTS[frame.name] if frame.sort == "movement" else self.knowledge.any_frame(frame.name)

    def _frame(self, name: str, kind: type[Frame], sort: str, record: type[KnownFrame]) -> KnownFrame:
        said = dict(
            name=name,
            sort=sort,
            lineage=tuple(general.__name__ for general in kind.lineage()),
            origin=self.knowledge.origin(kind).value,
            summary=kind.description(),
            catalogue=self.catalogue,
            frame_class=kind,
        )
        if record is KnownThing and issubclass(kind, Material):
            return KnownMaterial(word=kind.word(), **said)
        if record in (KnownAction, KnownEvent):  # both frames follow once everything is there
            said |= {"before": NOT_KNOWN, "after": NOT_KNOWN}
        return record(**said)

    def _add_slots(self, frame: KnownFrame, kind: type[Frame]) -> None:
        fixed = fixed_facts(kind)
        for slot in self.knowledge.slots(kind, self.context).values():
            self.catalogue.slots.add(slot.name)
            least, most = slot.usual_range or (None, None)
            frame.slots.append(
                KnownSlot(
                    frame=frame,
                    name=slot.name,
                    typical=slot.typical,
                    confidence=slot.confidence,
                    unit=slot.unit,
                    others=tuple(value for value, _ in slot.alternatives),
                    chances=tuple(slot.usual.items()),
                    least=least,
                    most=most,
                    is_fixed=slot.name in fixed,
                    links=self._links(slot),
                )
            )

    def _links(self, slot: Slot) -> tuple[KnownFrame, ...]:
        """The frames that the usual values are, if they are frames."""
        words = [value for value in slot.usual if isinstance(value, str)]
        if any(isinstance(word, FrameWord) for word in words):
            return tuple(self.catalogue.find(word.frame_name) for word in words)
        found = [self.catalogue.find(word) for word in words]
        return tuple(found) if found and all(found) and not slot.is_text else ()

    # Things ----------------------------------------------------------------------------------

    def thing(self, frame: KnownThing) -> None:
        knowledge, kind = self.knowledge, self.knowledge.kind(frame.name)
        frame.purposes = knowledge.purposes(kind)
        applicable = knowledge.applicable_states(kind)
        frame.applicable_slots = tuple(slot for slot, needed in ONLY_FOR.items() if needed in applicable)
        frame.parts = self._all(part.__name__ for part in knowledge.parts(kind).values())
        if knowledge.is_kind_of(frame.name, "Substance") and frame.name not in ("Substance", "Liquid"):
            if knowledge.slots(kind)["kept_in"].typical:
                frame.vessels = self._all([self.wording.container_of(frame.name)])
            if self.library:
                others = self.library.other_vessels(knowledge, frame.name, tuple(map(str, frame.vessels)))
                frame.second_best_vessels = self._all(name for name, _ in others)
        elif self.library:
            others = self.library.other_places(knowledge, frame.name, tuple(map(str, frame.places)))
            frame.second_best_places = self._all(name for name, _ in others)

    def _all(self, names: Iterable[str]) -> list[KnownFrame]:
        return [frame for frame in map(self.catalogue.find, names) if frame]

    # Actions and events ----------------------------------------------------------------------

    def action(self, frame: KnownAction) -> None:
        kind = self.knowledge.action(frame.name)
        slots = self.knowledge.slots(kind, self.context)
        suited = suited_for(self.knowledge, kind)
        kinds = role_kinds(kind) | {part: accepted_kind(kind, part) for part in kind.part_roles}
        for name, accepted in kinds.items():
            usual = slots.get(name)
            frame.roles.append(
                KnownRole(
                    of=frame,
                    name=name,
                    kind=self.catalogue.find(accepted.__name__),
                    usual=self.catalogue.find(usual.typical) if usual else None,
                    confidence=usual.confidence if usual and usual.typical else 0.0,
                    part_of=kind.part_roles.get(name),
                    families=suited[name].families if name in suited else (),
                    state=suited[name].state if name in suited else None,
                )
            )
        self._add_moments(frame, self.knowledge.transition(kind))
        frame.is_general = kind.is_general
        frame.needs = [self._condition(frame, expected) for expected in self.knowledge.expectations(kind)]
        for number, step in enumerate(kind.described_by.steps if issubclass(kind, GeneratedAction) else (), start=1):
            fillers = {role.name: role.value for role in step.roles}
            things = (self._played_by(frame, value) for value in fillers.values())
            frame.steps.append(
                KnownStep(
                    of=frame,
                    number=number,
                    does=self.catalogue.find(step.action),
                    fillers=fillers,
                    things=tuple(thing for thing in things if thing),
                    until=step.goes_on_until,
                    repeats=step.repeats,
                    words=step.words,
                )
            )

    @staticmethod
    def _role(frame: KnownAction | KnownEvent, name: str) -> KnownRole | None:
        return next((role for role in frame.roles if role.name == name), None)

    def _played_by(self, frame: KnownAction, value: str) -> KnownFrame | None:
        """What takes part in a step: whatever plays that role of the whole action, or a thing of its own."""
        role = self._role(frame, value)
        return role.is_fit_for if role else self.catalogue.find(value)

    def event(self, frame: KnownEvent) -> None:
        event: EventDescription = self.knowledge.events[frame.name]
        for role in (*event.roles, Role(name="origin", kind="Surface", prepositions=())):
            kind, usual = self.catalogue.find(role.kind), self.catalogue.find(role.typical)
            sure = role.confidence if role.typical else 0.0
            frame.roles.append(KnownRole(of=frame, name=role.name, kind=kind, usual=usual, confidence=sure))
        self._add_moments(frame, event.transition)
        frame.wishes = [self._condition(frame, expected) for expected in event.expectations]
        for possible in event.possible:
            slot = parse(possible.slot)
            chances = ((self.catalogue.find(chance.kind), chance.confidence) for chance in possible.chances)
            self.catalogue.slots.add(slot.slot)
            frame.may_change.append(
                KnownChange(
                    of=frame,
                    role=slot.role,
                    slot=slot.slot,
                    was=NOT_KNOWN,
                    becomes=possible.becomes,
                    holds=Fixed(possible.becomes),
                    chances=tuple((kind, chance) for kind, chance in chances if kind),
                    given=parse(possible.given) if possible.given else None,
                )
            )

    def _add_moments(self, frame: KnownAction | KnownEvent, transition: Transition) -> None:
        self.catalogue.slots |= {role.name for role in frame.roles}
        frame.before, frame.after = (self._moment(frame, each) for each in (transition.before, transition.after))
        was = {(aspect.role, aspect.slot): aspect.value for aspect in frame.before.aspects}
        now = {(aspect.role, aspect.slot): aspect for aspect in frame.after.aspects}
        for effect in transition.changes:
            slot = parse(effect.slot)
            key = slot.role, slot.slot
            frame.changes.append(
                KnownChange(
                    of=frame,
                    role=slot.role,
                    slot=slot.slot,
                    was=was[key],
                    becomes=now[key].value,
                    holds=now[key].holds,
                )
            )

    def _moment(self, frame: KnownFrame, snapshot: Snapshot) -> KnownMoment:
        aspects = []
        for aspect in snapshot.aspects:
            slot: SlotOf = aspect.terminal
            self.catalogue.slots |= {slot.role, slot.slot}
            as_before = aspect.holds == aspect.slot
            holds = None if as_before else aspect.value
            aspects.append(KnownAspect(of=frame, role=slot.role, slot=slot.slot, holds=holds))
        return KnownMoment(of=frame, name=snapshot.name, aspects=tuple(aspects))

    def _condition(self, frame: KnownFrame, expected: Expectation, **more: typing.Any) -> KnownCondition:
        action, fillers = usual_repair(expected) or (None, {})
        return KnownCondition(
            of=frame,
            condition=expected.formula,
            words=str(expected),
            brought_about_by=self.catalogue.find(action),
            fillers=fillers,
            **more,
        )

    # Rooms, and what goes on in them -----------------------------------------------------------

    def room(self, frame: KnownRoom) -> None:
        surfaces = self.knowledge.expected_surfaces(self.knowledge.scene(frame.name), self.context)
        chances = {name: slot.confidence for name, slot in surfaces.items() if slot.typical}
        frame.chances = dict(sorted(chances.items(), key=lambda entry: -entry[1]))
        frame.places = self._all(frame.chances)

    def situation(self, frame: KnownSituation) -> None:
        described, slots = self.knowledge.situations[frame.name], {slot.name: slot for slot in frame.slots}
        for name, terminal in self.knowledge.situation(frame.name).terminals.items():
            usual = slots.get(name)
            is_expected = usual.typical if usual and usual.typical is not None else terminal.expected
            frame.clues.append(
                KnownClue(
                    of=frame,
                    name=name,
                    kind=self.catalogue.find(terminal.kind),
                    place=self.catalogue.find(terminal.place),
                    given=parse(terminal.given) if terminal.given else None,
                    is_expected=is_expected,
                    confidence=usual.confidence if usual else terminal.confidence,
                    words=terminal.in_words(is_expected),
                )
            )
        frame.followed_by = self.catalogue.find(described.next)
        states = self.knowledge.states
        frame.wishes = self._all(states[word].class_name for word in described.aims if word in states)

    def story(self, frame: KnownStory) -> None:
        for number, stage in enumerate(self.knowledge.story(frame.name).described_by.stages, start=1):
            is_when = self.catalogue.find(stage.frame)
            sure = frame.usual(stage.name).confidence
            frame.stages.append(KnownStage(of=frame, number=number, name=stage.name, is_when=is_when, confidence=sure))

    def end_state(self, frame: KnownEndState) -> None:
        kind = self.knowledge.any_frame(frame.name)
        if issubclass(kind, SetTable):
            frame.things = self._all(dict.fromkeys([*kind.setting.layout.values(), *kind.shared]))
            return
        described: StateDescription = kind.described_by
        for rule in described.rules:
            holds_for = self.catalogue.find(rule.kind)
            given = parse(rule.given) if rule.given else None
            frame.rules.append(self._condition(frame, rule.expectation, holds_for=holds_for, given=given))


LAID_OUT: dict[type[KnownFrame], typing.Callable[[Layout, typing.Any], None]] = {
    KnownThing: Layout.thing,
    KnownMaterial: Layout.thing,
    KnownAction: Layout.action,
    KnownEvent: Layout.event,
    KnownRoom: Layout.room,
    KnownSituation: Layout.situation,
    KnownStory: Layout.story,
    KnownEndState: Layout.end_state,
}
"""What each sort of frame says besides its slots."""


def _bears_out(*, seen: Value, said: Claim | Slot | None, now: Value | None, tolerance: float) -> bool:
    """
    :param said: What was said before anybody looked, if anything was.
    :param now: What counts as typical by now.
    :return: Whether an observation agrees with what was said, or with what is typical if that only comes from observations.
    """
    if not isinstance(said, Slot):
        return agree(seen, now if said is None else said.value, tolerance)
    least, most = said.usual_range or (said.typical, said.typical)
    if isinstance(seen, float) and isinstance(least, float) and least <= seen <= most:
        return True
    return any(agree(seen, usual, tolerance) for usual in said.usual)
