"""
What was observed or said, and how it refines a default, layer by layer.
"""

from __future__ import annotations

import abc
import collections
import dataclasses
import enum
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Span, Value
from kr_systems.knowledge_systems.frames.knowledge.settings import Learning


class Source(enum.Enum):
    SIMULATION = "simulation"
    EXECUTION = "execution"
    PERSON = "person"

    @property
    def weight(self) -> float:
        """A real execution counts more than a simulated one.  A person is not outvoted."""
        return WEIGHTS[self]


WEIGHTS = {Source.SIMULATION: 1.0, Source.EXECUTION: 3.0, Source.PERSON: float("inf")}


@dataclass(frozen=True, kw_only=True)
class Evidence:
    """One observed or corrected slot value."""

    kind: str
    slot: str
    value: Value
    source: Source = Source.SIMULATION
    context: str | None = "default"
    """The kitchen it was seen in.  None, for a person only, means everywhere."""
    individual: str | None = None
    """The thing it was seen of, so that one thing does not count as many."""
    visit: str | None = None
    confidence: float = 1.0
    """How sure the observation is.  Half as sure counts half as much."""

    @property
    def weight(self) -> float:
        return self.source.weight * self.confidence

    def is_about_same_as(self, other: Evidence) -> bool:
        """Whether both tell the same slot of the same thing."""
        mine, its = ((e.individual, e.kind, e.slot, e.context, e.source) for e in (self, other))
        return self.individual is not None and mine == its


@dataclass(frozen=True, kw_only=True)
class Observation:
    kind: str
    slot: str
    value: Value
    individual: str | None = None
    confidence: float = 1.0
    varies: bool = False
    """Whether it may be otherwise the next day."""


@dataclass(kw_only=True)
class Episode:
    """
    What was seen on one occasion.  A reader for recorded robot episodes (NEEMs) only has to produce the same thing
    with ``Source.EXECUTION``.
    """

    context: str
    source: Source
    visit: str | None = None
    observations: list[Observation] = field(default_factory=list)
    """Things as they were found."""
    confirmed: list[str] = field(default_factory=list)
    """Frames that fitted what there was."""


def agree(left: Value, right: Value, tolerance: float) -> bool:
    """
    Whether two values say the same.

    :param tolerance: how far apart two numbers may be, as a share of the larger one.
    """
    if isinstance(left, float) and isinstance(right, float):
        return abs(left - right) <= tolerance * max(abs(left), abs(right))
    return left == right


def is_far_off(value: float, usual: Span, times: float) -> bool:
    """Whether a number is that many times beyond what is usual."""
    return value > usual[1] * times or value * times < usual[0]


def widened(span: Span | None, seen: list[float], times: int) -> Span | None:
    """
    A range that takes in what was seen beyond it, once that happened several times.  One odd thing stays an exception.

    :param times: how often something has to be seen beyond one end, for that end to move there.
    """
    if span is None:
        return None
    below = sorted((value for value in seen if value < span[0]), reverse=True)
    above = sorted(value for value in seen if value > span[1])
    least = below[-times] if len(below) >= times else span[0]
    most = above[-times] if len(above) >= times else span[1]
    return least, most


def combine(slot: Slot, weighted: list[tuple[Value, float]], settings: Learning) -> Slot:
    """
    Combine a slot's default with weighted values.

    What is far from the usual range is left out until it was seen several times.

    The default counts as ``prior_weight * confidence`` observations, so one surprise
    weakens it and repeated surprises replace it.
    """
    if slot.usual_range:
        far = [seen for seen in weighted if is_far_off(seen[0], slot.usual_range, settings.far_off)]
        if len(far) < settings.seen_beyond and not (weighted := [seen for seen in weighted if seen not in far]):
            return slot
    prior = settings.prior_weight * slot.confidence if slot.typical is not None else 0.0
    total = settings.prior_weight + sum(w for _, w in weighted)
    if isinstance(weighted[0][0], float):
        known = [*weighted, (slot.typical, prior)] if prior else weighted
        typical = sum(v * w for v, w in known) / sum(w for _, w in known)
        support = sum(w for v, w in known if agree(v, typical, settings.tolerance))
        slot = dataclasses.replace(slot, span=widened(slot.span, [v for v, _ in weighted], settings.seen_beyond))
    else:
        mass: dict[Value, float] = collections.defaultdict(float)
        if prior:
            mass[slot.typical] = prior
        for value, weight in weighted:
            mass[value] += weight
        if slot.is_text:
            for value, sure in slot.alternatives:
                mass[value] += settings.prior_weight * sure
            total = max(total, sum(mass.values()))
        typical = max(mass, key=mass.__getitem__)
        support = mass.pop(typical)
        if slot.is_text:
            others = sorted(((v, round(m / total, 2)) for v, m in mass.items()), key=lambda entry: -entry[1])
            slot = dataclasses.replace(slot, alternatives=tuple(entry for entry in others if entry[1] > 0))
    return dataclasses.replace(slot, typical=typical, confidence=round(support / total, 2))


@dataclass(frozen=True, kw_only=True)
class Reasoned:
    """A slot's default together with the reasons for it, strongest last."""

    slot: Slot
    reasons: tuple[str, ...]
    is_of_material: bool = False
    """It only follows from what such things are usually made of."""

    def refined(self, slot: Slot, reason: str) -> Reasoned:
        return Reasoned(slot=slot, reasons=(*self.reasons, f"{reason}: {slot}"))


@dataclass(frozen=True)
class Layer(abc.ABC):
    """One way in which evidence for a slot changes its default."""

    settings: Learning

    @abc.abstractmethod
    def refine(self, reasoned: Reasoned, evidence: list[Evidence], context: str | None) -> Reasoned: ...


class StereotypeLayer(Layer):
    """One vote per context, however often it was seen there.  An odd kitchen stays one vote."""

    def refine(self, reasoned: Reasoned, evidence: list[Evidence], context: str | None) -> Reasoned:
        by_context: dict[str | None, list[tuple[Value, float]]] = collections.defaultdict(list)
        for item in evidence:
            if item.source is not Source.PERSON and item.context != context:
                by_context[item.context].append((item.value, item.weight))
        if not by_context:
            return reasoned
        blank = dataclasses.replace(reasoned.slot, typical=None, confidence=0.0)
        votes = [(combine(blank, seen, self.settings).typical, max(w for _, w in seen)) for seen in by_context.values()]
        return reasoned.refined(combine(reasoned.slot, votes, self.settings), f"votes of {len(votes)} contexts")


class ContextLayer(Layer):
    """What was seen in this very kitchen."""

    def refine(self, reasoned: Reasoned, evidence: list[Evidence], context: str | None) -> Reasoned:
        seen = [(e.value, e.weight) for e in evidence if e.source is not Source.PERSON and e.context == context]
        if not seen:
            return reasoned
        return reasoned.refined(combine(reasoned.slot, seen, self.settings), f"{len(seen)} observations in {context}")


class PersonLayer(Layer):
    """What a person said last, about this kitchen or else about all of them."""

    def refine(self, reasoned: Reasoned, evidence: list[Evidence], context: str | None) -> Reasoned:
        said = [e for e in evidence if e.source is Source.PERSON]
        here = [e for e in said if context is not None and e.context == context]
        everywhere = [e for e in said if e.context is None]
        if not (told := here or everywhere):
            return reasoned
        slot = dataclasses.replace(reasoned.slot, typical=told[-1].value, confidence=self.settings.sure_of_a_person)
        return reasoned.refined(slot, f"a person said so, {f'in {context}' if here else 'everywhere'}")


def layers(settings: Learning) -> tuple[Layer, ...]:
    """Weakest first, so that each has the last word over those before."""
    return StereotypeLayer(settings), ContextLayer(settings), PersonLayer(settings)
