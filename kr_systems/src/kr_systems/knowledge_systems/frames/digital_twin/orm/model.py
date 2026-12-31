"""
How ORMatic is to store the records that it cannot store by itself.  A value of ours is a number, a word, or yes or no, and
ORMatic leaves such a field out without a word.  Here it becomes three columns of which one is filled, so that a query
can compare it.
"""

from __future__ import annotations

import json
import typing
from dataclasses import dataclass, fields, replace

from krrood.ormatic.data_access_objects.alternative_mappings import AlternativeMapping

from kr_systems.knowledge_systems.frames.frame_classes.background import Trait
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value
from kr_systems.knowledge_systems.frames.knowledge.conflicts import ContradictsPerson, DisputedFact
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Default
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence, Source
from kr_systems.knowledge_systems.frames.knowledge.history import Entry
from kr_systems.knowledge_systems.frames.knowledge.trust import Claim, Trust

Record = typing.TypeVar("Record")
COLUMNS = ("number", "word", "truth")


def columns_of(value: Value | None) -> dict[str, typing.Any]:
    """The value in the column that is meant for its type."""
    column = "truth" if isinstance(value, bool) else "word" if isinstance(value, str) else "number"
    return {column: value}


@dataclass(eq=False, kw_only=True)
class ValueColumns:
    """The columns of a value."""

    number: float | None = None
    word: str | None = None
    truth: bool | None = None

    IS_CALLED: typing.ClassVar[str] = "value"
    """The field of the record that holds the value."""

    @classmethod
    def from_domain_object(cls, *, obj: typing.Any) -> typing.Self:
        return cls(**cls._unchanged(obj), **columns_of(getattr(obj, cls.IS_CALLED)))

    def to_domain_object(self) -> typing.Any:
        filled = [value for value in (self.number, self.word, self.truth) if value is not None]
        value = {self.IS_CALLED: filled[0] if filled else None}
        return type(self).original_class()(**self._unchanged(self), **value)

    @classmethod
    def _unchanged(cls, record: typing.Any, but: tuple[str, ...] = COLUMNS) -> dict[str, typing.Any]:
        """The fields that are the same on both sides."""
        return {f.name: getattr(record, f.name) for f in fields(cls) if f.name not in but}


@dataclass(eq=False, kw_only=True)
class TraitMapping(ValueColumns, AlternativeMapping[Trait]):
    name: str
    confidence: float
    unit: str | None
    because: str
    least: float | None
    most: float | None


@dataclass(eq=False, kw_only=True)
class DefaultMapping(ValueColumns, AlternativeMapping[Default]):
    confidence: float
    because: str
    others: tuple[tuple[Value, float], ...]
    least: float | None
    most: float | None


@dataclass(eq=False, kw_only=True)
class EvidenceMapping(ValueColumns, AlternativeMapping[Evidence]):
    kind: str
    slot: str
    source: Source
    context: str | None
    individual: str | None
    visit: str | None
    confidence: float


@dataclass(eq=False, kw_only=True)
class ClaimMapping(ValueColumns, AlternativeMapping[Claim]):
    slot: str
    unit: str | None
    because: str
    by: str
    question: str
    at: str
    passed: tuple[str, ...]
    objection: str
    doubt: str
    trust: Trust


@dataclass(eq=False, kw_only=True)
class ContradictsPersonMapping(ValueColumns, AlternativeMapping[ContradictsPerson]):
    IS_CALLED: typing.ClassVar[str] = "answer"

    kind: str
    slot: str
    context: str
    unit: str | None
    seen: tuple[Value, ...]


@dataclass(eq=False, kw_only=True)
class DisputedFactMapping(ValueColumns, AlternativeMapping[DisputedFact]):
    IS_CALLED: typing.ClassVar[str] = "said"

    kind: str
    slot: str
    context: str
    unit: str | None
    objection: str


@dataclass(eq=False, kw_only=True)
class SlotMapping(ValueColumns, AlternativeMapping[Slot]):
    IS_CALLED: typing.ClassVar[str] = "typical"

    name: str
    confidence: float
    unit: str | None
    transient: bool
    critical: bool
    varies: bool
    yes_or_no: bool
    is_background: bool
    is_sign: bool
    is_text: bool
    origin: str
    is_a_part: bool
    """Not ``is_part``, since that means something to ORMatic, which then fails to save it."""
    aspect: str
    alternatives: tuple[tuple[Value, float], ...]
    least: float | None = None
    most: float | None = None

    @classmethod
    def from_domain_object(cls, *, obj: Slot) -> typing.Self:
        least, most = obj.span or (None, None)
        more = dict(is_a_part=obj.is_part, least=least, most=most)
        return cls(**cls._unchanged(obj), **columns_of(obj.typical), **more)

    def to_domain_object(self) -> Slot:
        span = None if self.least is None or self.most is None else (self.least, self.most)
        return replace(super().to_domain_object(), span=span, is_part=self.is_a_part)

    @classmethod
    def _unchanged(
        cls, record: typing.Any, but: tuple[str, ...] = (*COLUMNS, "is_a_part", "least", "most")
    ) -> dict[str, typing.Any]:
        return super()._unchanged(record, but)


@dataclass(eq=False, kw_only=True)
class EntryMapping(AlternativeMapping[Entry]):
    """A line of the history.  What was replaced can be any sort of record, so it is kept as JSON."""

    number: int
    frame: str
    change: str
    because: str
    before: str | None

    @classmethod
    def from_domain_object(cls, *, obj: Entry) -> typing.Self:
        before = None if obj.before is None else json.dumps(obj.before)
        return cls(number=obj.number, frame=obj.frame, change=obj.change, because=obj.because, before=before)

    def to_domain_object(self) -> Entry:
        before = None if self.before is None else json.loads(self.before)
        return Entry(number=self.number, frame=self.frame, change=self.change, because=self.because, before=before)
