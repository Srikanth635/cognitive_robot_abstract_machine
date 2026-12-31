"""
What only a person can settle.
"""

from __future__ import annotations

import abc
import typing
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence, Source, agree
from kr_systems.knowledge_systems.frames.knowledge.settings import Settings


@dataclass(frozen=True, kw_only=True)
class Conflict(abc.ABC):
    """A question that is answered by the value of one slot."""

    kind: str
    slot: str
    context: str
    unit: str | None = None

    @property
    @abc.abstractmethod
    def question(self) -> str: ...

    @property
    def is_yes_or_no(self) -> bool:
        """Whether the answer is a truth value, whatever the slot holds."""
        return False

    def concerns_same_slot_as(self, other: Conflict) -> bool:
        return (self.kind, self.slot, self.context) == (other.kind, other.slot, other.context)

    def list_values(self, values: typing.Iterable[Value]) -> str:
        return ", ".join(Slot(unit=self.unit).describe(v) for v in values)


@dataclass(frozen=True, kw_only=True)
class ContradictsPerson(Conflict):
    """Robots keep seeing something other than what a person said."""

    answer: Value
    seen: tuple[Value, ...]

    @property
    def question(self) -> str:
        return (
            f"You said {self.kind}.{self.slot} is {self.list_values([self.answer])} in {self.context}, "
            f"but since then I saw {self.list_values(self.seen)}. What should I assume?"
        )

    @classmethod
    def find(cls, slot: Slot, evidence: list[Evidence], context: str, settings: Settings) -> ContradictsPerson | None:
        told = [i for i, e in enumerate(evidence) if e.source is Source.PERSON]
        if not told:
            return None
        answer, since = evidence[told[-1]], evidence[told[-1] + 1 :]
        against = [e.value for e in since if not agree(e.value, answer.value, settings.learning.tolerance)]
        if len(against) < settings.asking.patience or len(against) <= len(since) / 2:
            return None
        return cls(
            kind=answer.kind, slot=slot.name, context=context, unit=slot.unit, answer=answer.value, seen=tuple(against)
        )


@dataclass(frozen=True, kw_only=True)
class InconsistentReadings(Conflict):
    """Readings of a critical slot in one kitchen have no majority."""

    seen: tuple[Value, ...]

    @property
    def question(self) -> str:
        return (
            f"{self.kind}.{self.slot} keeps changing in {self.context}: {self.list_values(self.seen)}. "
            "A wrong guess could do damage. What should I assume?"
        )

    @classmethod
    def find(
        cls, slot: Slot, evidence: list[Evidence], context: str, settings: Settings
    ) -> InconsistentReadings | None:
        if (
            not slot.critical
            or len(evidence) < settings.asking.enough
            or any(e.source is Source.PERSON for e in evidence)
        ):
            return None
        seen = [e.value for e in evidence]
        if max(sum(agree(v, w, settings.learning.tolerance) for w in seen) for v in seen) > len(seen) / 2:
            return None
        return cls(kind=evidence[0].kind, slot=slot.name, context=context, unit=slot.unit, seen=tuple(seen))


@dataclass(frozen=True, kw_only=True)
class DisputedFact(Conflict):
    """A language model said something that did not stand up to a check."""

    said: Value
    objection: str

    @property
    def question(self) -> str:
        return (
            f"A language model said that {self.kind}.{self.slot} is {self.list_values([self.said])}, but "
            f"{self.objection.rstrip('.')}. Nobody uses it for now. What is right?"
        )


@dataclass(frozen=True, kw_only=True)
class SameFrame(Conflict):
    """Two frames look alike, and nobody could tell whether they are two names for the same."""

    other: str

    @property
    def is_yes_or_no(self) -> bool:
        return True

    @property
    def question(self) -> str:
        return f"Is {self.kind} just another name for {self.other}? Nothing I know tells them apart."

    def concerns_same_slot_as(self, other: Conflict) -> bool:
        return isinstance(other, SameFrame) and {self.kind, self.other} == {other.kind, other.other}


CONFLICTS: dict[str, type[Conflict]] = {
    c.__name__: c for c in (ContradictsPerson, InconsistentReadings, DisputedFact, SameFrame)
}


class Person(abc.ABC):
    """Whoever can be asked as a last resort."""

    @abc.abstractmethod
    def answer(self, conflict: Conflict) -> Value | None:
        """The value to assume, or None when unsure."""
