"""
The values a subsystem answers with, each with the grade of its evidence and the setup
it was obtained in.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from enum import StrEnum

from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood.utils import T
from typing_extensions import Any, Generic

from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.units import Unit


# %% the setup
@dataclass(frozen=True, kw_only=True)
class ValueSetup:
    """
    How a value was obtained, so that it can be judged and obtained again.
    """

    method: str
    """
    The method that gave the value, in a sentence.
    """

    sources: tuple[str, ...] = ()
    """
    The IRIs of what the method read, such as the digests of the meshes it measured.
    """


# %% the graded value
class GradedValueKey(StrEnum):
    """
    The keys of a graded value as a tool states it to a model.
    """

    VALUE = "value"
    """
    The value.
    """

    GRADE = "grade"
    """
    How well the value is backed.
    """

    UNIT = "unit"
    """
    The unit of a quantity.
    """

    METHOD = "method"
    """
    The method that gave the value.
    """

    SOURCES = "sources"
    """
    What the method read.
    """


@dataclass(kw_only=True)
class GradedValue(Generic[T], SubClassSafeGeneric):
    """
    A value with how well it is backed and how it was obtained.
    """

    value: T
    """
    The value.
    """

    grade: EvidenceGrade
    """
    How well the value is backed.
    """

    setup: ValueSetup
    """
    How the value was obtained.
    """

    unit: Unit | None = None
    """
    The unit of a quantity; ``None`` for a value that is no quantity or whose unit its
    meaning fixes.
    """

    def to_statement(self) -> dict[str, Any]:
        """
        :return: The value as a tool states it to a model, as JSON data: a value with
            parts stated part by part, with its grade, how it was obtained, and its unit
            when it has one.
        """
        statement = {
            GradedValueKey.VALUE: (
                asdict(self.value) if is_dataclass(self.value) else self.value
            ),
            GradedValueKey.GRADE: self.grade,
            GradedValueKey.METHOD: self.setup.method,
            GradedValueKey.SOURCES: list(self.setup.sources),
        }
        if self.unit is not None:
            statement[GradedValueKey.UNIT] = self.unit
        return statement
