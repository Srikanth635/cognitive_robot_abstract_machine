"""
Changing what is known already: another parent, one frame instead of two, or two instead of one.
"""

from __future__ import annotations

import dataclasses

from kr_systems.knowledge_systems.frames.frame_classes.sides import SIDES, view_name
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value
from kr_systems.knowledge_systems.frames.knowledge.classes import Classes
from kr_systems.knowledge_systems.frames.knowledge.conflicts import Conflict, DisputedFact, SameFrame
from kr_systems.knowledge_systems.frames.knowledge.defaults import Defaults
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence, Source
from kr_systems.knowledge_systems.frames.knowledge.experience import Experience
from kr_systems.knowledge_systems.frames.knowledge.history import Case, Distinct
from kr_systems.knowledge_systems.frames.knowledge.renaming import renamed
from kr_systems.knowledge_systems.frames.knowledge.store import Store


class Reshaping:
    def __init__(self, store: Store, classes: Classes, defaults: Defaults, experience: Experience):
        self._store = store
        self._classes = classes
        self._defaults = defaults
        self._experience = experience

    def _make_anew(self) -> None:
        """Everything that is derived from what was learned."""
        self._classes.make_all()
        self._defaults.sort_evidence()

    def move_kind(self, name: str, parent: str) -> None:
        """
        Put a learned kind, with everything below it, under another parent.  Classes cannot do
        that, so new ones take their place.  Not to be used while a task is in progress.
        """
        old = self._store.learned_kinds[name]
        if self._classes.is_kind_of(parent, name):
            raise ValueError(f"{parent} is itself a {name}.")
        self._store.note(name, f"now a kind of {parent}, not of {old.parent}", old)
        self._store.learned_kinds[name] = dataclasses.replace(old, parent=parent, formerly=(*old.formerly, old.parent))
        self._classes.make_all()
        self._store.version += 1

    def settle(self, conflict: Conflict, value: Value, everywhere: bool = False) -> None:
        """Apply a person's answer.  It holds until robots contradict it repeatedly."""
        if isinstance(conflict, SameFrame):
            self._store.conflicts = [c for c in self._store.conflicts if not c.concerns_same_slot_as(conflict)]
            if value:
                self.merge(conflict.kind, conflict.other)
            else:
                self.set_distinct(conflict.kind, conflict.other)
            return
        self._store.note(conflict.kind, f"a person said that {conflict.slot} is {value}")
        context = None if everywhere or isinstance(conflict, DisputedFact) else conflict.context
        self._experience.record(
            Evidence(kind=conflict.kind, slot=conflict.slot, value=value, source=Source.PERSON, context=context)
        )
        self._store.conflicts = [c for c in self._store.conflicts if not c.concerns_same_slot_as(conflict)]

    def merge(self, name: str, into: str) -> None:
        """
        Give up a learned frame for another one that says the same.  Everything that referred to it,
        and everything seen of it, goes to the other.  Not to be used while a task is in progress.

        :raises ValueError: if that is not possible.
        """
        self.merge_all({name: into})

    def merge_all(self, names: dict[str, str]) -> None:
        """Several at once.  None of those that stay may be given up as well."""
        for name, into in names.items():
            if into in names or not self._can_become(name, into):
                raise ValueError(f"{name} cannot become {into}.")
        for name, into in names.items():
            learned = next(
                d
                for d in (self._store.learned_kinds, self._store.learned_actions, self._store.learned_events)
                if name in d
            )
            self._store.note(name, f"merged into {into}", learned.pop(name))
            self._store.claims.pop(name, None)
        history, aliases = self._store.history, self._store.aliases
        views = {view_name(old, side): view_name(new, side) for old, new in names.items() for side in SIDES}
        for f in dataclasses.fields(Store):
            if f.name not in ("history", "aliases"):
                setattr(self._store, f.name, renamed(getattr(self._store, f.name), names | views))
        self._store.history = history
        self._store.aliases = {old: names.get(new, new) for old, new in aliases.items()} | names
        self._store.similarities = [link for link in self._store.similarities if link.kind != link.instead]
        self._store.distinct = [d for d in self._store.distinct if d.one != d.other]
        self._store.conflicts = [
            c for c in self._store.conflicts if not (isinstance(c, SameFrame) and c.kind == c.other)
        ]
        for name in names.values():
            if name in self._store.trials and not any(
                name in learned
                for learned in (self._store.learned_kinds, self._store.learned_actions, self._store.learned_events)
            ):
                del self._store.trials[name]  # what is written by hand needs no trial
        self._store.version += 1
        self._make_anew()

    def _can_become(self, name: str, into: str) -> bool:
        """Only what was learned can be given up, and only for something of the same sort."""
        if name in self._store.learned_kinds:
            return self._classes.knows(into) and not self._classes.is_kind_of(into, name)
        if name in self._store.learned_actions:
            return into in self._store.learned_actions
        return name in self._store.learned_events and into in self._classes.events

    def set_distinct(self, one: str, other: str) -> None:
        """They are two things, however alike they look."""
        self._store.distinct.append(Distinct(one=one, other=other))
        self._store.note(one, f"not the same as {other}")

    def add_case(self, case: Case) -> None:
        """Hand what was seen of a frame that was split over to the two special ones."""
        self._store.note(case.general, f"split by {case.slot} into {case.below} and {case.above}")
        self._store.cases.append(case)
        self._store.evidence = [
            dataclasses.replace(e, kind=case.of(e.value))
            if (e.kind, e.slot) == (case.general, case.slot) and isinstance(e.value, float)
            else e
            for e in self._store.evidence
        ]
        self._store.version += 1
        self._make_anew()
