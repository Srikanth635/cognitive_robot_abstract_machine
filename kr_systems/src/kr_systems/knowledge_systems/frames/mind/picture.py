"""
Works out the picture of an input: which frames take part, what fills them, and how they hang together.  Nothing in the
mind changes by it, except that frames that turn out to be needed are made, and kept.
"""

from __future__ import annotations

import contextlib
import dataclasses
import typing
from collections.abc import Iterator
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.boundary.inputs import WorldInput
from kr_systems.knowledge_systems.frames.boundary.representation import (
    ExpectationState,
    FilledSlot,
    GoalFit,
    GoingOn,
    Grounded,
    MayBe,
    Moment,
    Representation,
    RunnerUp,
    StageShown,
    StepRole,
    StepShown,
    Unfolding,
    Word,
)
from kr_systems.knowledge_systems.frames.frame_classes.actions import Action, Placing
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item, Person, Robot, Surface
from kr_systems.knowledge_systems.frames.frame_classes.events import Event
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import FrameError
from kr_systems.knowledge_systems.frames.frame_classes.expectations import Expectation, Verdict
from kr_systems.knowledge_systems.frames.frame_classes.expressions import evaluate
from kr_systems.knowledge_systems.frames.frame_classes.frame import Belief, Frame, Status, UnknownValue
from kr_systems.knowledge_systems.frames.frame_classes.generated import GeneratedAction
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import Scenario
from kr_systems.knowledge_systems.frames.frame_classes.scenes import Scene
from kr_systems.knowledge_systems.frames.frame_classes.states import RoomState
from kr_systems.knowledge_systems.frames.frame_classes.stories import Stage
from kr_systems.knowledge_systems.frames.frame_classes.transitions import Snapshot, Transition
from kr_systems.knowledge_systems.frames.frame_classes.views import NOTHING, View
from kr_systems.knowledge_systems.frames.knowledge.imagination import Imagination
from kr_systems.knowledge_systems.frames.knowledge.situating import SituationMatch, TerminalState
from kr_systems.knowledge_systems.frames.knowledge.storytelling import Happening, StoryFit
from kr_systems.knowledge_systems.frames.reading.requests import Request
from kr_systems.knowledge_systems.frames.mind.caretaker import Caretaker
from kr_systems.knowledge_systems.frames.mind.casting import cast
from kr_systems.knowledge_systems.frames.mind.gallery import Gallery
from kr_systems.knowledge_systems.frames.mind.grounding import Certainty
from kr_systems.knowledge_systems.frames.mind.inventory import Inventory
from kr_systems.knowledge_systems.frames.mind.news import Occurrence
from kr_systems.knowledge_systems.frames.mind.surroundings import Surroundings

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.mind.mind import Mind

TRUTH_VALUES = {"True": True, "False": False}


def represent(mind: Mind, everything: bool = False) -> Representation:
    """
    The picture of what a mind was given, as things are believed to be now.

    :param everything: whether it also has what is in view and has nothing to do with it.
    """
    return Picture(mind=mind, everything=everything).representation()


UNDECIDED = (Certainty.AMBIGUOUS.value, Certainty.OPEN.value)
"""It is not known, or not for the frames to say, which thing it is."""


@dataclass(kw_only=True)
class Picture:
    mind: Mind
    everything: bool = False
    _actions: list[tuple[Action, str]] = field(default_factory=list)
    """Every action that is shown, with the id of its frame."""
    _questions: list[str] = field(default_factory=list)
    _may_be: list[MayBe] = field(default_factory=list)
    _remarks: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.knowledge = self.mind.knowledge
        self.settings = self.knowledge.settings
        self.context = self.mind.world.context
        self.imagination = Imagination(knowledge=self.knowledge, context=self.context)
        self.is_about_world = isinstance(self.mind.given, WorldInput)
        self.everything = self.everything or self.is_about_world  # nobody said what matters
        self.gallery = Gallery(mind=self.mind, imagination=self.imagination, questions=self._questions)
        self.surroundings = Surroundings(mind=self.mind, gallery=self.gallery)

    def representation(self) -> Representation:
        mind = self.mind
        problem = mind.report.reason or None
        if self.is_about_world and problem:  # everything in it can be told all the same
            self._remarks.append(problem)
            problem = None
        goals: list[str] = []
        fits: list[GoalFit] = []
        going_on: GoingOn | None = None
        story: Unfolding | None = None
        with mind.grounder.trying_out():
            try:
                mind.perception.look()
                self._show_scene()
                if self.everything:
                    self.surroundings.show_places()
                going_on = self._show_situation()
                self._show_robot()
                for occurrence in mind.news_desk.occurrences:
                    self._show_event(occurrence)
                for subject, kind in mind.news_desk.subjects.items():
                    self.gallery.show(self.imagination.thing(subject, kind))
                for goal in mind.goals:
                    if isinstance(goal, Scenario) and (fit := mind.goal_keeper.fit(goal, goal.kind)):
                        fits.append(fit)
                    goals.append(self._show_goal(goal))
                    self._link_response(goal, goals[-1])
                story = self._show_story()
            except FrameError as error:
                problem = problem or str(error)
            if self.everything:
                self.surroundings.show_things()
                self.surroundings.show_components()
                self.surroundings.say_uses()
            self.surroundings.link_scene()
            self._questions += filter(None, map(mind.perception.how_to_tell, mind.perception.recognised))
        return Representation(
            input=mind.given.name,
            text=mind.given.text,
            problem=problem,
            context=self.context,
            frames=tuple(self.gallery.nodes.values()),
            going_on=going_on,
            goals=tuple(goals),
            goal_fits=tuple(fits),
            story=story,
            may_be=tuple(self._may_be),
            questions=tuple(dict.fromkeys(self._questions)),
            assumptions=tuple(mind.report.assumptions),
            remarks=(*mind.report.surprises, *mind.report.excuses, *mind.believer.doubts.values(), *self._remarks),
            new=tuple(mind.novelties.told()),
            words=tuple(
                Word(said=w.word, frame=w.frame, how=w.how, confidence=w.confidence, having=dict(w.having))
                for w in mind.resolver.wording.noted.values()
            ),
            choices=tuple(mind.report.choices),
        )

    # What is wanted --------------------------------------------------------------------

    def _show_goal(self, goal: Request | Scenario) -> str:
        match goal:
            case RoomState():
                return self._show_room_state(goal)
            case Scenario():
                return self._show_end_state(goal)
            case _:
                action = cast(self.mind, goal, self.imagination)
                self.gallery.catch_up()
                return self._show_action(action)

    def _show_room_state(self, goal: RoomState) -> str:
        """Which rules hold for what, and which action usually puts the others right."""
        slots = self.gallery.slots(goal)
        name = self.gallery.new_id(goal, goal.kind)
        caretaker, usual = Caretaker(mind=self.mind, goal=goal), {}
        for fault in caretaker.faults():
            if fault.request:
                with caretaker.about(fault):
                    usual[str(fault)] = self._show_goal(fault.request)
        for place in caretaker.unseen:
            self._questions.append(f"What is on {self.mind.world.entity_of(place)}? Nobody has looked yet.")
        self._questions += caretaker.unknown()
        self._remarks += caretaker.impossible
        states = []
        for case in caretaker.cases():
            sentence = f"{self.mind.world.entity_of(case.target.label)}: {case.rule.expectation}"
            states.append(ExpectationState(sentence=sentence, verdict=case.verdict.value, repair=usual.get(sentence)))
        self.gallery.add(goal, name, "end state", slots, expectations=tuple(states))
        return name

    def _show_end_state(self, goal: Scenario) -> str:
        """How it should be, and which action usually puts a thing where it belongs."""
        name = self.gallery.new_id(goal, goal.kind)
        slots = self.gallery.slots(goal)
        fillers = self.mind.goal_keeper.fillers(goal)
        self.mind.grounder.claim(fillers)
        fit = self.mind.goal_keeper.fit(goal, name)
        for want in goal.wanted:
            thing = self.imagination.thing(want.what, Item)
            slots.append(FilledSlot(name=want.spot, frame=self.gallery.show(thing), status="wanted"))
        in_place = ExpectationState(
            sentence="everything is where it belongs",
            verdict=(Verdict.VIOLATED if fit and fit.missing else Verdict.SATISFIED).value,
            repair=self.surroundings.show_action(Placing),
        )
        self.gallery.add(goal, name, "end state", slots, expectations=(in_place,))
        return name

    def _show_action(self, action: Action, serves: str | None = None) -> str:
        """
        An action with what it expects, and with the actions that usually bring about what is not so yet.  Two that
        would do the same to the same things are one frame.
        """
        for other, shown in self._actions:
            if action.is_same_as(other):
                return shown
        name = self.gallery.new_id(action, action.kind)
        self._actions.append((action, name))
        self.gallery.catch_up()
        slots = self.gallery.slots(action)
        self.gallery.add(action, name, "action", slots, steps=self._steps(action, slots), serves=serves)
        self._show_transition(action)
        expected = self.knowledge.expectations(type(action))
        self.gallery.change(name, expectations=tuple(self._state(x, action, name) for x in expected))
        return name

    def _steps(self, action: Action, slots: list[FilledSlot]) -> tuple[StepShown, ...]:
        """What it usually consists of, done to the things that take part in it."""
        shown = {slot.name: slot.frame for slot in slots}
        return tuple(
            StepShown(
                action=step.action,
                roles=tuple(StepRole(name=r.name, of=r.value, frame=shown.get(r.value)) for r in step.roles),
                until=step.until,
                repeats=step.repeats,
                words=step.words,
            )
            for step in (action.described_by.steps if isinstance(action, GeneratedAction) else ())
        )

    def _show_transition(self, action: Action) -> None:
        """What such an action starts from and what it leads to.  The things themselves stay as they are believed to be."""
        transition = self.knowledge.transition(type(action))
        things = list(self.imagination.things.values())
        as_believed = View.of(things)
        for aspect in transition.before.aspects:
            role, _, slot = aspect.slot.partition(".")
            thing = getattr(action, role)
            with contextlib.suppress(UnknownValue):
                if not aspect.holds or not hasattr(thing, slot):  # a guess of what plays the role need not have it
                    continue
                if getattr(thing, slot) != (value := evaluate(aspect.holds, action)):
                    thing.infer(slot, value)
        before = View.of(things)
        for thing, slot, value in transition.carried_out_on(action):
            thing.infer(slot, value)
        self._show_both(action, transition, before, View.of(things))
        as_believed.restore()

    def _show_both(self, frame: Action | Event, transition: Transition, before: View, after: View) -> None:
        """The frame before an action or event and the one after it, filled with what its things are like."""
        name = self.gallery.ids[id(frame)]
        self.gallery.change(
            name,
            starts_as=self._moment(frame, transition.before, before, is_after=False),
            ends_as=self._moment(frame, transition.after, after, is_after=True),
            changes=tuple(
                change.in_words(self.gallery.word) for change in before.changes_to(after) if not change.is_guess
            ),
        )

    def _moment(self, frame: Action | Event, snapshot: Snapshot, view: View, is_after: bool) -> Moment:
        slots = []
        expected = {aspect.slot: aspect.holds for aspect in snapshot.aspects}
        unforeseeable = {slot for slot, holds in expected.items() if holds is None} if is_after else ()
        for path in dict.fromkeys([*expected, *(possibility.slot for possibility in snapshot.possible)]):
            role, _, slot = path.partition(".")
            held = view.held.get((getattr(frame, role), slot), NOTHING)
            if path in unforeseeable:
                slots.append(FilledSlot(name=path, status="unknown"))
            elif held.value is not None:
                status, sure = held.belief.status.value, held.belief.confidence
                slots.append(
                    FilledSlot(name=path, value=self.gallery.plain(held.value), status=status, confidence=sure)
                )
            elif expected.get(path) in TRUTH_VALUES:
                value = TRUTH_VALUES[expected[path]]
                slots.append(
                    FilledSlot(name=path, value=value, status="default", confidence=self.settings.believing.unseen)
                )
            else:
                slots.append(FilledSlot(name=path, status="unknown"))
        return Moment(name=snapshot.name, lineage=snapshot.lineage, slots=tuple(slots))

    # Showing ---------------------------------------------------------------------------

    def _show_robot(self) -> None:
        """Whoever is told to do something is there.  Without an instruction, only a robot that the world has is shown."""
        world = self.mind.world
        if self.is_about_world and not (world.robot or world.robot_at or world.held):
            return
        found = Grounded(entity=world.robot, certainty="given", reason="it is the robot") if world.robot else None
        self.gallery.show(self.imagination.the(Robot.__name__, Robot), found)

    def _show_scene(self) -> None:
        scene = self.mind.scene
        entity_of = self.mind.world.entity_of
        slots = [self._surface_in(scene, s) for s in self.mind.world.surfaces]
        for name, where in scene.things.items():
            place = f"in the hand, {where.kind}" if where.place is None else f"{where.kind} on {entity_of(where.place)}"
            status = Status.STATED if where.is_hearsay else Status.OBSERVED
            slots.append(FilledSlot(name=name, value=place, status=status.value))
        self.gallery.add(scene, scene.kind, "scene", slots)

    def _surface_in(self, scene: Scene, surface: str) -> FilledSlot:
        """That it is there was seen, or else it is only what such a room usually has."""
        world, sure = self.mind.world, type(scene).usual_surfaces
        name, kind = world.entity_of(surface), world.kinds[surface]
        if not world.is_assumed:
            return FilledSlot(name=name, value=kind, status=Status.OBSERVED.value)
        return FilledSlot(name=name, value=kind, status=Status.DEFAULT.value, confidence=sure.get(kind, 0.0))

    def _show_situation(self) -> GoingOn | None:
        """What is going on, with what fills the frame and what does not."""
        match = self.mind.onlooker.look(is_asked=self.is_about_world)
        if match is None:
            return None
        return dataclasses.replace(
            self._going_on(match), besides=tuple(self._going_on(other) for other in match.besides)
        )

    def _going_on(self, match: SituationMatch) -> GoingOn:
        onlooker = self.mind.onlooker
        frame = self.knowledge.situation(match.kind)
        situation, usual = frame(), self.knowledge.slots(frame, self.context)
        name = self.gallery.new_id(situation, match.kind)
        slots = [slot for state in match.fit.states for slot in self._terminal_slots(state)]
        after = onlooker.next(match.kind)
        if after:
            slots.append(FilledSlot(name="next", value=after, status="default", confidence=usual["next"].confidence))
        self.gallery.add(situation, name, "situation", slots)
        states = match.fit.states
        return GoingOn(
            frame=name,
            fit=match.fit.goodness,
            because=("somebody said so",) * match.is_given + tuple(str(s) for s in states if s.holds),
            against=tuple(str(s) for s in states if s.holds is False and s.weight),
            unexplained=tuple(clue.sentence for clue in match.fit.unexplained),
            runners_up=tuple(
                RunnerUp(kind=other.kind, fit=other.goodness, why_not=onlooker.why_not(match, other))
                for other in match.runners_up[: self.settings.picturing.most_runners_up]
            ),
            tried=match.tried,
            to_find=tuple(onlooker.to_find(match)),
            before=onlooker.change(match),
            next=after,
            usually_wanted=tuple(self._wanted(aim) for aim in frame.described_by.aims),
        )

    def _show_story(self) -> Unfolding | None:
        """What this is a part of, with the stages that were seen, those that were not, and those to come."""
        match, asked_for = self.mind.storyteller.unfolding()
        if match is None:
            return None
        fit = match.fit
        frame = self.knowledge.story(fit.kind)
        story, present = frame(), self.mind.storyteller.situation()
        name = self.gallery.new_id(story, fit.kind)
        shown, slots = [], []
        for stage in fit.stages:
            happening, sure = fit.seen.get(stage.name), round(fit.likelihoods[stage.name], 2)
            if any(happening is goal for goal in asked_for):
                status = "asked for"
            elif happening is None:
                status = "not seen" if stage in fit.before else "to come"
            else:
                is_now = present is not None and happening.frame == present.frame and stage not in fit.ahead
                status = "now" if is_now and stage is self._latest(fit, asked_for) else "seen"
            what = happening.frame if happening else stage.frame
            shown.append(StageShown(name=stage.name, frame=what, status=status, likelihood=sure))
            slots.append(self._stage_slot(shown[-1], happening is not None))
        for role, participants in fit.fillers.items():
            for number, participant in enumerate(participants, start=1):
                title = role if number == 1 else f"{role} #{number}"
                node = self.gallery.showing(participant.name)
                value = None if node else participant.name
                status = Status.STATED if self.mind.world.is_assumed else Status.OBSERVED
                slots.append(FilledSlot(name=title, frame=node.id if node else None, value=value, status=status.value))
        self.gallery.add(story, name, "story", slots)
        return Unfolding(
            frame=name,
            stages=tuple(shown),
            fit=fit.goodness,
            rather_than=tuple(str(other) for other in match.runners_up),
        )

    @staticmethod
    def _latest(fit: StoryFit, asked_for: list[Happening]) -> Stage | None:
        """The last stage that is not merely asked for."""
        there = [s for s in fit.stages if s.name in fit.seen and not any(fit.seen[s.name] is g for g in asked_for)]
        return there[-1] if there else None

    def _stage_slot(self, stage: StageShown, is_known: bool) -> FilledSlot:
        node = next((n for n in self.gallery.nodes.values() if n.kind == stage.frame), None)
        if is_known and node:
            return FilledSlot(name=stage.name, frame=node.id, status=stage.status)
        status = "default" if not is_known else stage.status
        sure = stage.likelihood if not is_known else 1.0
        return FilledSlot(name=stage.name, value=stage.frame, status=status, confidence=sure)

    def _wanted(self, aim: str) -> str:
        fit = self.mind.goal_keeper.fit_of(aim)
        return f"make the room {aim}" + (f", which is {fit.fit:.0%} there" if fit else "")

    def _terminal_slots(self, state: TerminalState) -> Iterator[FilledSlot]:
        """One slot for each thing that fills a terminal, or a single one that says that nothing does."""
        name, filling = state.terminal.name, state.filling
        for number, filler in enumerate(filling.by, start=1):
            title = name if number == 1 else f"{name} #{number}"
            shown = self._show_filler(filler.thing)
            yield FilledSlot(name=title, frame=shown, status="observed", confidence=round(filler.sure, 2))
        if not filling.by:
            is_known = filling.is_filled is not None
            yield FilledSlot(
                name=name,
                value=filling.is_filled if is_known else state.expected,
                status="observed" if is_known else "default",
                confidence=round(filling.sure if is_known else state.confidence, 2),
            )

    def _show_filler(self, thing: Entity) -> str:
        """The same thing, in the imagination that everything else here is shown from."""
        shown = self.imagination.thing(thing.designator, Entity)
        if isinstance(thing, Item):
            with Inventory(mind=self.mind).meaning(thing.designator, thing.label):
                name = self.gallery.show(shown)
            node = self.gallery.nodes[name]
            if node.grounding and node.grounding.certainty not in UNDECIDED:
                part = Grounded(entity=thing.label, certainty="found", reason="it is part of what is going on")
                self.gallery.change(name, grounding=part)
            return name
        if isinstance(thing, Person):
            shown.individual = thing.individual
            if thing.location:
                place = self.imagination.the(thing.location.kind, Surface)
                shown.believe("location", place, Status.OBSERVED, thing.beliefs["location"].confidence)
        return self.gallery.show(shown)

    def _show_event(self, occurrence: Occurrence) -> None:
        event = occurrence.event
        name = self.gallery.new_id(event, event.kind)
        described = event.described_by
        slots = []
        for role in dict.fromkeys(["target", "origin", *(role.name for role in described.roles)]):
            thing = getattr(event, role)
            if thing is None:
                slots.append(FilledSlot(name=role, status="unknown"))
                continue
            shown = self.imagination.thing(thing.designator, type(thing))
            slots.append(FilledSlot(name=role, frame=self.gallery.show(shown), status="given"))
        self._may_be += self.mind.aftermath.may_be(occurrence)
        expectations = tuple(self._state(x, event) for x in described.expectations)
        self.gallery.add(event, name, "event", slots, expectations=expectations)
        self._show_both(event, described.transition, occurrence.before, occurrence.after)

    def _state(self, expectation: Expectation, action: Frame, name: str | None = None) -> ExpectationState:
        """
        :param name: the id of the action, to show what usually brings about what it expects.
        """
        check = expectation.check(action)
        guesses = [
            f"{self.gallery.name(reading.frame)}.{reading.name}"
            for reading in check.readings
            if reading.belief and self._is_unsure(reading.belief) and isinstance(reading.frame, Entity)
        ]
        repair = None
        if name and check.verdict is Verdict.VIOLATED and expectation.is_repairable:
            repair = self._show_action(expectation.repair(action, self.imagination), serves=name)
        return ExpectationState(
            sentence=str(expectation),
            verdict=check.verdict.value,
            repair=repair,
            rests_on=tuple(dict.fromkeys(guesses)),
        )

    def _is_unsure(self, belief: Belief) -> bool:
        """Whether something is only a default, or was not seen well."""
        return (
            belief.status is Status.DEFAULT
            or belief.status is not Status.UNKNOWN
            and belief.confidence < self.settings.believing.well_seen
        )

    def _link_response(self, goal: Request | Scenario, name: str) -> None:
        """If a goal is there because of an event, the event names it."""
        for occurrence in self.mind.news_desk.occurrences:
            node = self.gallery.nodes[self.gallery.ids[id(occurrence.event)]]
            answered = {sentence for sentence, request in occurrence.responses.items() if request is goal}
            states = tuple(
                dataclasses.replace(x, repair=name) if x.sentence in answered else x for x in node.expectations
            )
            self.gallery.change(node.id, expectations=states)
