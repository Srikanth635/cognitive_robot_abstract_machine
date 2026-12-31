"""
Turns what was seen while an input was dealt with into changes of the knowledge base.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.parts import part_label
from kr_systems.knowledge_systems.frames.frame_classes.sides import OUTLINE, view_name
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.conflicts import Conflict
from kr_systems.knowledge_systems.frames.knowledge.evidence import Episode, Evidence, Observation, Source
from kr_systems.knowledge_systems.frames.knowledge.kinship import Kinship
from kr_systems.knowledge_systems.frames.mind.memory import Memory


@dataclass(kw_only=True)
class Learner:
    knowledge: KnowledgeBase
    memory: Memory
    context: str
    visit: str | None = None
    enabled: bool = True
    source: Source = Source.SIMULATION
    lessons: list[str] = field(default_factory=list)
    """What was learned, in words."""

    def absorb(self) -> list[Conflict]:
        """Hand over what is new since the last time.  Returns questions that came up."""
        if not self.enabled:
            return []
        observations = [
            seen
            for seen in map(self._about_the_part, self.memory.take_new())
            if self._is_worth_learning(seen.kind, seen.slot)
        ]
        found = [seen.kind for seen in observations if seen.slot == "location"]
        before = self._usual_places(found)
        conflicts = self.knowledge.absorb(
            Episode(
                context=self.context,
                source=self.source,
                visit=self.visit,
                observations=observations,
                confirmed=list(dict.fromkeys(seen.kind for seen in observations if seen.individual)),
            )
        )
        for name, place in self._usual_places(found).items():
            if place != before[name]:
                instead = f", not {before[name]}" if before[name] else ""
                self.lessons.append(f"{name} is usually on {place} here{instead}.")
        return conflicts

    def learn_outlines(self, seen: Iterable[tuple[str, str, Value]]) -> None:
        """What such things look like from one side, which is noted in the frame for that side."""
        for name, side, outline in seen if self.enabled else ():
            kind = self.memory.kind_of(name)
            if self.knowledge.knows(kind):
                self.knowledge.record(
                    Evidence(
                        kind=view_name(kind, side),
                        slot=OUTLINE,
                        value=outline,
                        source=self.source,
                        context=self.context,
                        individual=name,
                        visit=self.visit,
                        confidence=self.memory.kind_confidence.get(name, 1.0),
                    )
                )

    def _about_the_part(self, seen: Observation) -> Observation:
        """That a jar is shut says something about its cap, and so about everything else with such a cap."""
        if not self.knowledge.knows(seen.kind):
            return seen
        found = self.knowledge.sharing(self.knowledge.kind(seen.kind), seen.slot)
        if found is None:
            return seen
        name, part = found
        individual = seen.individual and self.memory.parts.get(
            (seen.individual, name), part_label(seen.individual, name)
        )
        return dataclasses.replace(seen, kind=part.__name__, individual=individual)

    def reconsider_families(self) -> None:
        """Move the kinds just seen that turn out to have been put under the wrong parent."""
        if not self.enabled:
            return
        kinship = Kinship(knowledge=self.knowledge)
        for name in dict.fromkeys(self.memory.kind_of(owner) for owner, _ in self.memory.first):
            if move := kinship.better_family(name, self.context):
                self.knowledge.move_kind(name, move.after.family)
                self.lessons.append(f"{move}.")

    def _usual_places(self, kinds: list[str]) -> dict[str, Value | None]:
        return {n: self.knowledge.slots(self.knowledge.kind(n), self.context)["location"].typical for n in kinds}

    def _is_worth_learning(self, kind: str, slot: str) -> bool:
        if not self.knowledge.knows(kind) and not self.knowledge.knows_action(kind):
            return False
        slots = self.knowledge.slots(self.knowledge.frame_class(kind))
        return slot in slots and not slots[slot].transient
