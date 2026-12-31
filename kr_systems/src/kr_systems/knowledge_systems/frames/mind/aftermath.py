"""
What usually is to be done about an event: what people want to be so again, and what it may have done as well.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.boundary.representation import MayBe
from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator
from kr_systems.knowledge_systems.frames.frame_classes.entities import Surface
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import FrameError
from kr_systems.knowledge_systems.frames.frame_classes.expectations import Verdict
from kr_systems.knowledge_systems.frames.frame_classes.generated import GeneratedExpectation
from kr_systems.knowledge_systems.frames.reading.requests import Request
from kr_systems.knowledge_systems.frames.mind.news import Occurrence

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.mind.mind import Mind


@dataclass(kw_only=True)
class Aftermath:
    mind: Mind
    _hopeless: set[str] = field(default_factory=set)
    """What nothing can be done about, as far as is known."""

    def start_over(self) -> None:
        self._hopeless = set()

    def response(self, occurrence: Occurrence) -> list[Request]:
        """What is to be done now that was not before.  Nobody is asked to describe an action on a mere guess."""
        new = []
        for expectation in self._violated(occurrence):
            sentence = str(expectation)
            if sentence in occurrence.responses or sentence in self._hopeless or not expectation.is_repairable:
                continue
            action = expectation.otherwise.action
            if self._is_guess(occurrence, expectation) and not self.mind.knowledge.knows_action(action):
                continue
            try:
                kind = self.mind.knowledge.action_or_new(action, expectation.goal(occurrence.event))
            except FrameError as problem:
                self._hopeless.add(sentence)
                self.mind.report.excuses.append(f"I cannot see to it that {sentence}. {problem}")
                continue
            roles = {
                role: Designator(kind=thing.kind, is_fixed=True) if isinstance(thing, Surface) else thing.designator
                for role, thing in expectation.repair_roles(occurrence.event).items()
            }
            occurrence.responses[sentence] = Request(action=kind, roles=roles)
            new.append(occurrence.responses[sentence])
        return new

    def _violated(self, occurrence: Occurrence) -> list[GeneratedExpectation]:
        event = occurrence.event
        return [x for x in event.described_by.expectations if x.check(event).verdict is Verdict.VIOLATED]

    def _is_guess(self, occurrence: Occurrence, expectation: GeneratedExpectation) -> bool:
        read = {(id(reading.frame), reading.name) for reading in expectation.check(occurrence.event).readings}
        return any((id(s.thing), s.slot) in read for s in occurrence.suspicions)

    def may_be(self, occurrence: Occurrence) -> list[MayBe]:
        """What it may have done as well."""
        return [
            MayBe(
                thing=self.mind.world.entity_of(suspicion.thing.label),
                slot=suspicion.slot,
                suspected=suspicion.possibility.becomes,
                likelihood=suspicion.likelihood,
                because=occurrence.event.kind,
            )
            for suspicion in occurrence.suspicions
        ]
