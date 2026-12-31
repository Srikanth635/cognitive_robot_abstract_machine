"""
Taking in what was observed, done and noticed.
"""

from __future__ import annotations

from kr_systems.knowledge_systems.frames.frame_classes.fixed import contradicted
from kr_systems.knowledge_systems.frames.frame_classes.slots import own_slots
from kr_systems.knowledge_systems.frames.knowledge.adapting import OddSituation
from kr_systems.knowledge_systems.frames.knowledge.classes import Classes
from kr_systems.knowledge_systems.frames.knowledge.conflicts import Conflict, ContradictsPerson, InconsistentReadings
from kr_systems.knowledge_systems.frames.knowledge.defaults import Defaults
from kr_systems.knowledge_systems.frames.knowledge.evidence import Episode, Evidence, Source, agree
from kr_systems.knowledge_systems.frames.knowledge.settings import Settings
from kr_systems.knowledge_systems.frames.knowledge.store import Store
from kr_systems.knowledge_systems.frames.knowledge.storytelling import Happening, add_to


class Experience:
    def __init__(self, store: Store, classes: Classes, defaults: Defaults, settings: Settings):
        self._store = store
        self._classes = classes
        self._defaults = defaults
        self._settings = settings

    def record(self, evidence: Evidence, varies: bool = False) -> None:
        """
        Add an observation, unless the same thing told the same before.  Of two such, the surer one counts.
        What contradicts something that is always so was seen of something else, and says nothing about such things.
        """
        if self._is_of_something_else(evidence):
            return
        self._store.recorded += 1
        known = self._defaults.evidence_for(evidence.kind, evidence.slot)
        earlier = [e for e in known if evidence.is_about_same_as(e)]
        if earlier and varies:
            in_this_visit = [e for e in earlier if e.visit == evidence.visit]
            if evidence.visit is None:  # nobody says when this was, so it only counts if something is different
                in_this_visit = [
                    e for e in in_this_visit[-1:] if agree(e.value, evidence.value, self._settings.learning.tolerance)
                ]
            earlier = in_this_visit
        elif evidence.visit is not None:  # another day, the same name may be given to something else
            earlier = [
                e
                for e in earlier
                if e.visit == evidence.visit or agree(e.value, evidence.value, self._settings.learning.tolerance)
            ]
        if earlier:
            if evidence.confidence < earlier[-1].confidence or varies and evidence.visit is not None:
                return
            for items in (self._store.evidence, known):
                items[next(i for i, e in enumerate(items) if e is earlier[-1])] = evidence
            return
        self._store.evidence.append(evidence)
        known.append(evidence)
        self._forget_oldest(known, evidence)

    def _is_of_something_else(self, evidence: Evidence) -> bool:
        if not self._classes.knows(evidence.kind):
            return False
        return bool(contradicted(self._classes.kind(evidence.kind), {evidence.slot: evidence.value}))

    def _forget_oldest(self, known: list[Evidence], newest: Evidence) -> None:
        """
        More of the same teaches nothing, but would make every thought slower.  Without the oldest, habits that
        change are noticed sooner as well.  What a person said is never forgotten.
        """
        if newest.source is Source.PERSON:
            return
        alike = [e for e in known if e.context == newest.context and e.source is newest.source]
        if len(alike) > self._settings.learning.most_seen:
            for items in (self._store.evidence, known):
                del items[next(i for i, e in enumerate(items) if e is alike[0])]

    def _varies(self, name: str, slot: str) -> bool:
        return any(
            own.varies for kind in self._classes.frame_class(name).lineage() if (own := own_slots(kind).get(slot))
        )

    def record_now(self, evidence: Evidence) -> None:
        """For what cannot wait until the task is over: things already imagined take it in too."""
        self.record(evidence)
        self._store.version += 1

    def absorb(self, episode: Episode) -> list[Conflict]:
        """Learn from one task, and return the conflicts that it brought to light."""
        for seen in episode.observations:
            self.record(
                Evidence(
                    kind=seen.kind,
                    slot=seen.slot,
                    value=seen.value,
                    source=episode.source,
                    context=episode.context,
                    individual=seen.individual,
                    visit=episode.visit,
                    confidence=seen.confidence,
                ),
                varies=seen.varies or self._varies(seen.kind, seen.slot),
            )
        for name in episode.confirmed:
            if name in self._store.trials:
                self._store.trials[name] += 1
                if self._store.trials[name] >= self._settings.learning.trusted_after:
                    del self._store.trials[name]
                    self._store.note(
                        name, f"established, after it fitted {self._settings.learning.trusted_after} times"
                    )
        touched = dict.fromkeys((seen.kind, seen.slot) for seen in episode.observations)
        found = [c for kind, slot in touched if (c := self._find_conflict(kind, slot, episode.context))]
        for conflict in found:
            self.raise_conflict(conflict)
        return found

    def _find_conflict(self, name: str, slot_name: str, context: str) -> Conflict | None:
        slot = self._defaults.slots(self._classes.frame_class(name), context)[slot_name]
        evidence = [e for e in self._defaults.sightings(name, slot_name) if e.context in (context, None)]
        return ContradictsPerson.find(slot, evidence, context, self._settings) or InconsistentReadings.find(
            slot, evidence, context, self._settings
        )

    def raise_conflict(self, conflict: Conflict) -> None:
        """Keep a question until it is settled, replacing an older one about the same slot."""
        self._store.conflicts = [c for c in self._store.conflicts if not c.concerns_same_slot_as(conflict)]
        self._store.conflicts.append(conflict)

    def has_happened(self, happening: Happening) -> None:
        add_to(self._store.chronicle, happening, self._classes)
        del self._store.chronicle[: -self._settings.learning.most_happenings]

    def remember_odd(self, odd: OddSituation) -> None:
        """Keep something that nothing explains, once for every occasion.  The oldest are forgotten first."""
        remembered = self._store.odd_situations
        if isinstance(odd, OddSituation):
            remembered[:] = [known for known in remembered if known.occasion != odd.occasion]
        if odd not in remembered:
            remembered.append(odd)
        del remembered[: -self._settings.learning.most_happenings]
