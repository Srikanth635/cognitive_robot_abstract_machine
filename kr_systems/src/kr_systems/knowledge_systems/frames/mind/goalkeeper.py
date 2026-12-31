"""
Looks after the end states among the goals: which one is meant, given what is going on, what fills its
slots, how far the room is from it, and whether another one fits better after a look around.
"""

from __future__ import annotations

import collections
import dataclasses
import typing
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.boundary.representation import GoalFit
from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item, Surface
from kr_systems.knowledge_systems.frames.frame_classes.expectations import Verdict
from kr_systems.knowledge_systems.frames.frame_classes.frame import Status
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import Scenario
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value, accepted_kind, own_slots
from kr_systems.knowledge_systems.frames.frame_classes.states import GoalSlot, RoomState
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence, Source
from kr_systems.knowledge_systems.frames.knowledge.imagination import Imagination
from kr_systems.knowledge_systems.frames.reading.requests import OR, Wish

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.mind.mind import Mind


@dataclass(kw_only=True)
class GoalKeeper:
    mind: Mind
    # Which one is meant ----------------------------------------------------------------

    def take_on(self, wish: Wish) -> RoomState:
        """The end state that is meant, with its slots filled by what is going on."""
        words = wish.occasion.split(OR)
        word = words[0]
        if len(words) > 1:
            word, reason = self._choose(words)
            self.mind.report.assumptions.append(f"I took it to mean that the room should be {word}, {reason}.")
        goal = self.mind.interpreter.interpret(dataclasses.replace(wish, occasion=word))
        self._fill(goal)
        return goal

    def _choose(self, words: list[str]) -> tuple[str, str]:
        """What people usually want in such a situation, or else the most general."""
        self.mind.perception.look()
        self.mind.onlooker.look()
        for match in self.mind.onlooker.matches:
            for aim in self.mind.knowledge.situation(match.kind).described_by.aims:
                if aim in words:
                    return aim, f"because of what is going on: {match.kind} ({match.fit.goodness:.2f})"
        return words[0], "because nothing is known to be going on that says otherwise"

    # Its slots -------------------------------------------------------------------------

    def _fill(self, goal: RoomState) -> None:
        for slot in goal.described_by.slots:
            if goal.beliefs[slot.name].status is Status.STATED:
                continue
            if place := self._place_in_situation(slot):
                imagination = Imagination(knowledge=self.mind.knowledge, context=self.mind.world.context)
                goal.believe(slot.name, imagination.the(place, Surface), Status.INFERRED)
        if goal.place and goal.place.kind not in self.mind.world.surfaces:
            goal.believe("place", None, Status.UNKNOWN)  # there is none, so it is about the whole room

    def _place_in_situation(self, slot: GoalSlot) -> str | None:
        """A goal shares what fills it with the situation it belongs to."""
        if slot.filled_by is None:
            return None
        states = [state for match in self.mind.onlooker.matches for state in match.fit.states]
        fillers = [f.thing.label for s in states if s.terminal.name == slot.filled_by for f in s.filling.by]
        places = collections.Counter(place for name in fillers if (place := self.mind.scene.place_of(name)))
        return places.most_common(1)[0][0] if places else None

    def fill(self, slot: str, value: Value) -> bool:
        """Somebody says what fills a slot of a goal.  That is learned for this room.  False if no goal has it."""
        mind = self.mind
        for goal in mind.goals:
            if not isinstance(goal, Scenario) or slot not in goal.beliefs:
                continue
            accepted = accepted_kind(type(goal), slot)
            filler = value
            if issubclass(accepted, Surface):
                value = mind.interpreter.on_map(mind.world.name_of(value))
                imagination = Imagination(knowledge=mind.knowledge, context=mind.world.context)
                filler = imagination.the(value, accepted)
            goal.believe(slot, filler, Status.STATED)
            owner = next(kind for kind in goal.lineage() if slot in own_slots(kind))
            mind.knowledge.note(owner.__name__, f"a person said that {slot} is {value}")
            mind.knowledge.record_now(
                Evidence(kind=owner.__name__, slot=slot, value=value, source=Source.PERSON, context=mind.world.context)
            )
            return True
        return False

    def assumptions(self, goal: RoomState) -> list[str]:
        """What was filled without anybody's saying so, as far as it makes a difference."""
        entity_of, found = self.mind.world.entity_of, []
        if goal.place and goal.beliefs["place"].status is not Status.STATED:
            found.append(f"I assumed that it is about {entity_of(goal.place.kind)}.")
        for slot in goal.described_by.slots:
            value = getattr(goal, slot.name)
            if slot.name != "place" and value and goal.is_assumed(slot.name) and self._matters(goal, slot):
                found.append(f"I assumed {slot.name} = {entity_of(value.kind)}.")
        return found

    def _matters(self, goal: RoomState, slot: GoalSlot) -> bool:
        """Whether a rule that speaks of it is about anything here."""
        return any(slot.name in str(case.rule.expectation.condition) and case.applies for case in self._cases(goal))

    # How far it is ---------------------------------------------------------------------

    def fit(self, goal: Scenario, name: str) -> GoalFit | None:
        """Hold an end state against the room as it is, or None if nothing can be told yet."""
        if isinstance(goal, RoomState):
            cases = [(case, case.verdict) for case in self._cases(goal) if case.applies]
            met = sum(verdict is Verdict.SATISFIED for _, verdict in cases)
            entity_of = self.mind.world.entity_of
            missing = [
                f"{entity_of(case.target.label)}: {case.rule.expectation}"
                for case, verdict in cases
                if verdict is Verdict.VIOLATED
            ]
        else:
            things = self.mind.scene.things.values()
            fits = self.mind.knowledge.is_kind_of
            missing = [str(w) for w in goal.wanted if not any(w.is_met_by(where, fits) for where in things)]
            met = len(goal.wanted) - len(missing)
        if not met and not missing:
            return None
        return GoalFit(frame=name, fit=round(met / (met + len(missing)), 2), missing=tuple(missing))

    def fillers(self, goal: Scenario) -> dict[Designator, str]:
        """Which of the things that were seen could be what an end state wants, those that are in place already first."""
        fits, free = self.mind.knowledge.is_kind_of, dict(self.mind.scene.things)
        for want in goal.wanted:
            self.mind.knowledge.kind_or_new(want.what.kind, Item)
        found: dict[Designator, str] = {}
        for is_enough in (
            lambda want, where: want.is_met_by(where, fits),
            lambda want, where: fits(where.kind, want.what.kind),
        ):
            for want in goal.wanted:
                suitable = [name for name, where in free.items() if not where.is_broken and is_enough(want, where)]
                if want.what not in found and suitable:
                    found[want.what] = min(suitable, key=lambda name: free[name].is_doubtful)
                    del free[found[want.what]]
        return found

    def fit_of(self, word: str) -> GoalFit | None:
        """The same for a state that nobody has asked for."""
        goal = self.mind.interpreter.interpret(Wish(scenario=RoomState, occasion=word))
        self._fill(goal)
        return self.fit(goal, word)

    def _cases(self, goal: RoomState) -> list:
        from kr_systems.knowledge_systems.frames.mind.caretaker import (
            Caretaker,  # which asks this module when it has looked around
        )

        return Caretaker(mind=self.mind, goal=goal).cases()
