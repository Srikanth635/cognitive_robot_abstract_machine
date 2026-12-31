"""
Looks after a knowledge base that has grown: finds frames that say the same, frames that cover two
sorts of things, and references that lead nowhere.
"""

from __future__ import annotations

import collections
import itertools
import statistics
import typing
from collections.abc import Iterator
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import FrameError
from kr_systems.knowledge_systems.frames.frame_classes.generated import ActionDescription
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import SetTable
from kr_systems.knowledge_systems.frames.frame_classes.sides import seen_in
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot
from kr_systems.knowledge_systems.frames.frame_classes.states import RoomState
from kr_systems.knowledge_systems.frames.knowledge.base import Default, Description, KnowledgeBase, Origin
from kr_systems.knowledge_systems.frames.knowledge.conflicts import SameFrame
from kr_systems.knowledge_systems.frames.knowledge.evidence import Source, agree
from kr_systems.knowledge_systems.frames.knowledge.history import Case

LOOKS = ("width", "height")
"""Slots in which a frame can be split.  They can be seen, so it can be told which case a thing is."""


@dataclass(kw_only=True)
class Upkeep:
    """
    Code finds what may need a change, and checks that it is possible.  Whether two frames mean the
    same is a question of words, so the describer decides that, or a person if it cannot.
    """

    knowledge: KnowledgeBase
    context: str = "everywhere"
    _seen: collections.Counter[str] = field(default_factory=collections.Counter, init=False)
    """How much was observed of every frame."""

    def look_after(self) -> list[str]:
        """Do what can be done now.  Returns what was done, in words."""
        first = len(self.knowledge.history)
        while same := self._same():
            self.knowledge.merge_all(same)
        while case := next(self.cases(), None):
            self.split(case)
        return [f"{entry.frame}: {entry.change}." for entry in self.knowledge.history[first:]]

    # Frames that say the same ------------------------------------------------------------

    def _same(self) -> dict[str, str]:
        """What is to be given up, and for what.  Merging can make others alike, so this is asked again after it."""
        given_up: dict[str, str] = {}
        for name, other in self.duplicates():
            if name not in given_up and other not in given_up and self._judge(name, other):
                given_up[name] = other

        def last(name: str) -> str:
            return last(given_up[name]) if name in given_up else name

        return {name: last(name) for name in given_up}

    def duplicates(self) -> Iterator[tuple[str, str]]:
        """Pairs that may be the same, each with the one that would be given up first."""
        knowledge = self.knowledge
        kinds = [k for k in knowledge.kinds if issubclass(k, Item) and k is not Item]
        parents = {kind.__base__ for kind in kinds}
        leaves = [kind for kind in kinds if kind not in parents]
        self._seen = collections.Counter(evidence.kind for evidence in knowledge.evidence)
        slots = {kind: knowledge.slots(kind) for kind in leaves}
        for one, other in itertools.combinations(leaves, 2):
            if one.__base__ is other.__base__ and self._look_the_same(one, other, slots[one], slots[other]):
                yield from self._pair(one.__name__, other.__name__, knowledge.learned_kinds)
        for learned, form in ((knowledge.learned_actions, _form), (knowledge.events, _form)):
            for one, other in itertools.combinations(learned.values(), 2):
                if form(one) == form(other):
                    given_up = (
                        knowledge.learned_actions if learned is knowledge.learned_actions else knowledge.learned_events
                    )
                    yield from self._pair(one.name, other.name, given_up)

    def _pair(self, one: str, other: str, learned: dict[str, typing.Any]) -> Iterator[tuple[str, str]]:
        """A hand-written frame always stays, and of two learned ones the one that is known better."""
        if self.knowledge.are_distinct(one, other) or not (one in learned or other in learned):
            return
        if one in learned and other in learned:
            yield (one, other) if self._seen[one] < self._seen[other] else (other, one)
        else:
            yield (one, other) if one in learned else (other, one)

    def _look_the_same(
        self, one: type[Entity], other: type[Entity], mine: dict[str, Slot], its: dict[str, Slot]
    ) -> bool:
        """Whether nothing that is known of both tells them apart, and enough is known."""
        serves = [set(self.knowledge.purposes(kind)) for kind in (one, other)]
        if all(serves) and not serves[0] & serves[1]:
            return False
        shared = [
            name
            for name, slot in mine.items()
            if name in its
            and name != "location"
            and not slot.transient
            and slot.typical is not None
            and its[name].typical is not None
        ]
        tolerance = self.knowledge.settings.learning.tolerance
        return set(LOOKS) <= set(shared) and all(agree(mine[n].typical, its[n].typical, tolerance) for n in shared)

    def _judge(self, name: str, other: str) -> bool:
        knowledge = self.knowledge
        is_same = knowledge.adviser.are_same(name, other)
        if is_same is None:
            knowledge.raise_conflict(SameFrame(kind=name, slot="name", context=self.context, other=other))
        elif not is_same:
            knowledge.set_distinct(name, other)
        return is_same is True

    # Frames that cover two cases ---------------------------------------------------------

    def cases(self) -> Iterator[Case]:
        """Kinds whose things come in two clearly different sizes."""
        for kind in self.knowledge.kinds:
            name = kind.__name__
            if not issubclass(kind, Item) or any(case.general == name for case in self.knowledge.cases):
                continue
            found = [case for slot in LOOKS if (case := self._two_sizes(name, slot))]
            if found:
                yield max(found, key=lambda entry: entry[0])[1]

    def _two_sizes(self, name: str, slot: str) -> tuple[float, Case] | None:
        """The case, after how far the two sizes are apart."""
        values = sorted(e.value for e in self.knowledge.sightings(name, slot) if e.source is not Source.PERSON)
        if len(values) < 2 * self.knowledge.settings.caring.enough:
            return None
        at = max(range(1, len(values)), key=lambda i: values[i] / values[i - 1])
        small, large = values[:at], values[at:]
        gap = large[0] / small[-1]
        is_clear = all(
            len(g) >= self.knowledge.settings.caring.enough and g[-1] / g[0] <= self.knowledge.settings.caring.together
            for g in (small, large)
        )
        below, above = (f"{word}{name}" for word in WORDS[slot])
        if (
            not is_clear
            or gap < self.knowledge.settings.caring.apart
            or self.knowledge.knows(below)
            or self.knowledge.knows(above)
        ):
            return None
        limit = round((small[-1] * large[0]) ** 0.5, 1)
        return gap, Case(general=name, slot=slot, limit=limit, below=below, above=above)

    def split(self, case: Case) -> None:
        """Make a special frame for each of the cases.  What does not differ stays with the general one."""
        knowledge = self.knowledge
        seen = [e.value for e in knowledge.sightings(case.general, case.slot) if e.source is not Source.PERSON]
        unit = knowledge.slots(knowledge.kind(case.general))[case.slot].unit
        for name in (case.below, case.above):
            typical = statistics.mean(value for value in seen if case.of(value) == name)
            side = "below" if name == case.below else "from"
            knowledge.learn_kind(
                Description(
                    name=name,
                    parent=case.general,
                    summary=f"A {case.general} with a {case.slot} {side} {case.limit:g} {unit}.",
                    origin=Origin.DERIVED,
                    defaults={case.slot: Default(value=round(typical, 1), confidence=0.5)},
                )
            )
        knowledge.add_case(case)

    # Consistency -------------------------------------------------------------------------

    def problems(self) -> list[str]:
        """References that lead nowhere, and descriptions that no class can be made of."""
        return list(self._problems())

    def _problems(self) -> Iterator[str]:
        knowledge = self.knowledge
        frames = {*(k.__name__ for k in knowledge.kinds), *(a.__name__ for a in knowledge.actions)}

        others = {
            *knowledge.events,
            *knowledge.situations,
            *knowledge.stories,
            *knowledge.scenes,
            RoomState.__name__,
            SetTable.__name__,
        }
        others |= {*(s.class_name for s in knowledge.states.values()), *(s.__name__ for s in knowledge.scenarios)}

        def missing(what: str, names: typing.Iterable[str], known: typing.Container[str]) -> Iterator[str]:
            yield from (f"{what} refers to {name}, which does not exist." for name in names if name not in known)

        for name, kind in knowledge.learned_kinds.items():
            yield from missing(name, [kind.parent, *(part.kind for part in kind.parts)], frames)
        for name, action in knowledge.learned_actions.items():
            general = [action.parent] if action.parent else []
            yield from missing(name, [*general, *(role.kind for role in action.roles)], frames)
        for name, event in knowledge.learned_events.items():
            yield from missing(name, [role.kind for role in event.roles], frames)
        for name, scene in knowledge.learned_scenes.items():
            yield from missing(name, [kept.kind for kept in scene.storage], frames)
        for word, state in knowledge.learned_states.items():
            yield from missing(word, [rule.kind for rule in state.rules], frames)
        for name, story in knowledge.learned_stories.items():
            yield from missing(name, [role.kind for role in story.roles], frames)
            yield from missing(name, [stage.frame for stage in story.stages], others | frames)
        seen = {(seen_in(e.kind) or (e.kind,))[0]: None for e in knowledge.evidence}  # a side is one of a thing
        yield from missing("Evidence", seen, others | frames)
        yield from missing("A new slot", knowledge.learned_slots, others | frames)
        yield from missing("A trial", knowledge.trials, {*frames, *knowledge.events})
        yield from missing("A usual filler", (usual.action for usual in knowledge.usual_fillers), frames)
        yield from missing("A similarity", (link.kind for link in knowledge.similarities), frames)
        yield from missing("Something odd", (o.nearest for o in knowledge.odd_situations if o.nearest), others)
        yield from missing("A case", (n for c in knowledge.cases for n in (c.general, c.below, c.above)), frames)
        yield from missing("Another name", knowledge.aliases.values(), {*frames, *knowledge.events})
        for name in knowledge.aliases:
            if name in frames or name in knowledge.events:
                yield f"{name} is another name for {knowledge.aliases[name]}, and a frame of its own as well."
        for kind in knowledge.kinds:
            try:
                knowledge.reasoned_slots(kind)
            except (FrameError, TypeError, KeyError) as error:
                yield f"{kind.__name__} cannot be used: {error!r}."


WORDS = {"width": ("Narrow", "Wide"), "height": ("Low", "Tall")}
"""What the cases are called."""


def _form(described: ActionDescription | typing.Any) -> tuple:
    """What an action or event comes down to, without its name, words and numbers."""
    roles = frozenset((role.name, role.kind) for role in described.roles)
    effects = frozenset((effect.slot, effect.becomes) for effect in described.transition.changes)
    return (
        roles,
        effects,
        tuple(step.outline for step in getattr(described, "steps", ())),
        getattr(described, "parent", None),
    )
