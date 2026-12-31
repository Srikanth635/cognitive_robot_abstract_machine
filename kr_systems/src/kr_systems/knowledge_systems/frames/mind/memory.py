"""
What was observed while one input was dealt with, for the picture now and for learning later.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value
from kr_systems.knowledge_systems.frames.knowledge.evidence import Observation


@dataclass(kw_only=True)
class Memory:
    kinds: dict[str, str] = field(default_factory=dict)
    """What kind of thing each individual is.  Surfaces and actions go by their kind."""
    first: dict[tuple[str, str], Value] = field(default_factory=dict)
    """The first observation of every slot: things as they were found."""
    now: dict[tuple[str, str], Value] = field(default_factory=dict)
    """The latest observation of every slot."""
    suspected: dict[tuple[str, str], tuple[Value, float]] = field(default_factory=dict)
    """What an event may have changed, as the likelier value and how likely it is."""
    hearsay: set[tuple[str, str]] = field(default_factory=set)
    """What was only said, and not observed since."""
    confidence: dict[tuple[str, str], float] = field(default_factory=dict)
    """How sure the latest observation of a slot is, unless it is certain."""
    kind_confidence: dict[str, float] = field(default_factory=dict)
    """How sure it is what an individual is, unless it is certain."""
    states: set[str] = field(default_factory=set)
    """Slots that say how things are at the moment, unlike what they are like by nature."""
    doubtful: set[str] = field(default_factory=set)
    """Individuals of which it is not certain what they are, so nothing is learned from them."""
    parts: dict[tuple[str, str], str] = field(default_factory=dict)
    """What parts of things are called, by the name of the whole and that of its slot."""
    shared: dict[tuple[str, str], str] = field(default_factory=dict)
    """The whole, for every slot of a part that is the same as one of the whole."""
    wholes: dict[str, str] = field(default_factory=dict)
    """What every part belongs to."""
    _handed_over: set[tuple[str, str]] = field(default_factory=set)
    _first_confidence: dict[tuple[str, str], float] = field(default_factory=dict)

    def know_part(self, whole: str, name: str, part: str, kind: type[Entity]) -> None:
        """Something is a part of a thing, so what the two share is kept with the whole."""
        self.parts[whole, name], self.wholes[part], self.kinds[part] = part, whole, kind.__name__
        self.shared |= {(part, slot): whole for slot in kind.shares}

    def find(self, name: str, slot: str, value: Value, confidence: float = 1.0) -> None:
        name = self.shared.get((name, slot), name)
        if (name, slot) not in self.first:
            self.first[name, slot] = value
            self._first_confidence[name, slot] = confidence
        self.now[name, slot] = value
        self.confidence[name, slot] = confidence
        self.suspected.pop((name, slot), None)
        self.hearsay.discard((name, slot))

    def find_state(self, name: str, slot: str, value: Value, confidence: float = 1.0) -> None:
        self.states.add(slot)
        self.find(name, slot, value, confidence)

    def tell(self, name: str, slot: str, value: Value) -> None:
        """Somebody says so.  That counts until something else is observed, and nothing is learned from it."""
        self.states.add(slot)
        self.hearsay.add((name, slot))
        self.confidence.pop((name, slot), None)
        self.now[name, slot] = value
        self.suspected.pop((name, slot), None)

    def suspect(self, name: str, slot: str, value: Value, confidence: float) -> None:
        """An event may have changed it, so what was observed before does not count any more."""
        self.now.pop((name, slot), None)
        self.hearsay.discard((name, slot))
        self.suspected[name, slot] = (value, confidence)

    def kind_of(self, name: str) -> str:
        return self.kinds.get(name, name)

    def latest(self, name: str) -> dict[str, Value]:
        """Everything last observed of one individual."""
        return {slot: value for (owner, slot), value in self.now.items() if owner == name}

    def observed_states(self) -> Iterator[tuple[str, dict[str, Value]]]:
        """How things are at the moment, by individual."""
        for name in dict.fromkeys(owner for owner, slot in self.now if slot in self.states):
            yield name, {slot: value for slot, value in self.latest(name).items() if slot in self.states}

    def set_doubtful(self, name: str, doubtful: bool) -> None:
        if doubtful:
            self.doubtful.add(name)
        else:
            self.doubtful.discard(name)

    def _is_doubtful(self, name: str) -> bool:
        return name in self.doubtful or self.wholes.get(name) in self.doubtful

    def take_new(self) -> list[Observation]:
        """First observations that were not taken before."""
        new = [key for key in self.first if key not in self._handed_over and not self._is_doubtful(key[0])]
        self._handed_over.update(new)
        return [self._observation(name, slot) for name, slot in new]

    def _observation(self, name: str, slot: str) -> Observation:
        sure = self._first_confidence.get((name, slot), 1.0) * self.kind_confidence.get(name, 1.0)
        return Observation(
            kind=self.kind_of(name),
            slot=slot,
            value=self.first[name, slot],
            individual=name if name in self.kinds else None,
            confidence=sure,
            varies=slot in self.states,
        )
