"""
Keeps track of what happens one after another in a room, finds the story in it, and learns from how it
went: which stages such stories have here, and new stories.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item, Person, Surface
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import Scenario
from kr_systems.knowledge_systems.frames.frame_classes.slots import accepted_kind
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence
from kr_systems.knowledge_systems.frames.knowledge.storytelling import (
    Happening,
    Participant,
    StoryMaker,
    StoryMatch,
    StoryMatcher,
    add_to,
)
from kr_systems.knowledge_systems.frames.reading.requests import Request

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.mind.mind import Mind


@dataclass(kw_only=True)
class Storyteller:
    mind: Mind
    _events_told: int = 0

    def __post_init__(self) -> None:
        self._matcher = StoryMatcher(knowledge=self.mind.knowledge, context=self.mind.world.context)

    # What happens ----------------------------------------------------------------------

    def start_over(self) -> None:
        self._events_told = 0

    def now(self) -> list[Happening]:
        """What was told, and what is going on."""
        going_on = self.situation()
        return [*self._events(), *([going_on] if going_on else [])]

    def situation(self) -> Happening | None:
        match = self.mind.onlooker.match
        if match is None or not match.is_certain:
            return None
        fillers: dict[str, tuple[Participant, ...]] = {}
        for state in match.fit.states:
            things = [filler.thing for filler in state.filling.by]
            if things:
                fillers[state.terminal.name] = tuple(Participant(name=t.label, kind=t.kind) for t in things)
            if places := dict.fromkeys(place for thing in things if (place := self._place_of(thing))):
                fillers[f"{state.terminal.name}.location"] = tuple(places)
        return self._happening(match.kind, fillers, lasts=True)

    def goal(self, goal: Request | Scenario) -> Happening:
        """Something to be done, as if it had happened."""
        if isinstance(goal, Scenario):
            return self._happening(goal.kind, {})
        fillers = {}
        for role, designator in goal.roles.items():
            if filled := self._played_by(designator, issubclass(accepted_kind(goal.action, role), Surface)):
                fillers[role] = (filled,)
        return self._happening(goal.action.__name__, fillers)

    def _events(self) -> list[Happening]:
        found = []
        for occurrence in self.mind.news_desk.occurrences:
            event = occurrence.event
            named = {role: thing for role, thing in vars(event).items() if isinstance(thing, Entity)}
            fillers = {
                role: (
                    Participant(
                        name=occurrence.entities.get(thing) or self.mind.believer.entity_name(thing), kind=thing.kind
                    ),
                )
                for role, thing in named.items()
            }
            found.append(self._happening(event.kind, fillers))
        return found

    def _happening(self, frame: str, fillers: dict[str, tuple[Participant, ...]], lasts: bool = False) -> Happening:
        world = self.mind.world
        return Happening(frame=frame, context=world.context, visit=world.visit, fillers=fillers, lasts=lasts)

    def _played_by(self, designator: Designator, is_place: bool) -> Participant | None:
        mind = self.mind
        if is_place:
            places = mind.world.meant_by(designator.kind)
            return self._place(places[0]) if len(places) == 1 else None
        name = mind.grounder.grounding(designator).entity
        if name is None:  # nobody knows which one it will be, but what it is
            return Participant(name=str(designator), kind=mind.knowledge.canonical(designator.kind))
        return Participant(name=name, kind=mind.memory.kind_of(name))

    def _place(self, place: str) -> Participant:
        world = self.mind.world
        return Participant(name=world.entity_of(place), kind=world.kinds.get(place, place))

    def _place_of(self, thing: Entity) -> Participant | None:
        if isinstance(thing, Person):
            return self._place(thing.location.kind) if thing.location else None
        place = self.mind.scene.place_of(thing.label) if isinstance(thing, Item) else None
        return self._place(place) if place else None

    # The story -------------------------------------------------------------------------

    def so_far(self) -> list[Happening]:
        """Everything that is known to have happened here, the present included."""
        mind = self.mind
        happened = [h for h in mind.knowledge.chronicle if h.context == mind.world.context]
        for happening in [*self._events()[self._events_told :], *self._present()]:
            add_to(happened, happening, mind.knowledge)
        return happened

    def _present(self) -> list[Happening]:
        return [happening] if (happening := self.situation()) else []

    def story(self) -> StoryMatch | None:
        """What the present is a part of."""
        return self._matcher.recognise(self.so_far()) if self.now() else None

    def unfolding(self) -> tuple[StoryMatch | None, list[Happening]]:
        """The story that the present and the goals are stages of, or else that of the present, and those goals."""
        wanted = [self.goal(goal) for goal in self.mind.goals]
        match = self._matcher.recognise([*self.so_far(), *wanted]) if wanted else None
        if match and (len(match.fit.seen) > 1 or not self.now()):
            return match, wanted
        return self.story(), []

    def expected(self) -> list[str]:
        """The situations that are still to come, going by what happened here before."""
        mind = self.mind
        happened = [h for h in mind.knowledge.chronicle if h.context == mind.world.context]
        match = self._matcher.recognise(happened) if happened else None
        ahead = match.fit.ahead if match else ()
        return [stage.frame for stage in ahead if stage.frame in mind.knowledge.situations]

    # Learning --------------------------------------------------------------------------

    def learn(self) -> None:
        """Add what is new to the chronicle, and see what can be learned from it."""
        knowledge, events = self.mind.knowledge, self._events()
        new = [*events[self._events_told :], *self._present()]
        self._events_told = len(events)
        for happening in new:
            here = [h for h in knowledge.chronicle if h.context == happening.context]
            is_same = bool(here) and here[-1].followed_by(happening, knowledge) is not None
            knowledge.has_happened(happening)
            if not is_same:
                self._learn_stages([*here, happening])
                self._make_story()

    def _learn_stages(self, happened: list[Happening]) -> None:
        """The present stage is one that such stories have, and those that nobody saw before it perhaps not."""
        match = self._matcher.recognise(happened)
        if match is None:
            return
        fit = match.fit
        self._record(fit.kind, fit.now.name, True, 1.0)
        for stage in reversed(fit.before):
            if stage.name in fit.seen:
                break
            if len(fit.seen) > 1:
                self._record(fit.kind, stage.name, False, self.mind.knowledge.settings.stories.nobody_saw)

    def _make_story(self) -> None:
        maker, knowledge = StoryMaker(knowledge=self.mind.knowledge), self.mind.knowledge
        run = maker.look_for_one()
        if not run:
            return
        described = knowledge.adviser.describe_story(run)
        if described is None or not maker.covers(described, run):
            described = maker.describe(run)
        if described.name in knowledge.stories:
            return
        knowledge.learn_story(described)
        self.mind.report.learned.append(f"{described.name} is a new story ({described.origin}): {described.summary}")

    def _record(self, story: str, stage: str, value: bool, sure: float) -> None:
        world = self.mind.world
        evidence = Evidence(
            kind=story,
            slot=stage,
            value=value,
            source=self.mind.source_of_evidence,
            context=world.context,
            individual=world.context,
            visit=world.visit,
            confidence=sure,
        )
        self.mind.knowledge.record(evidence, varies=True)
