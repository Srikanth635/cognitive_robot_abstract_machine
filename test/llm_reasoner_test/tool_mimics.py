"""
Tools the tests offer to a model, each named for what it does, with the files defining
them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from typing_extensions import Any

from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.evidence.units import Unit
from llm_reasoner.tools import Tool, ToolDefinition, ToolOutcome


# %% definition files
class ToolDefinitionFile(StrEnum):
    """
    The files defining the tools of the tests, each named by its file.
    """

    ADD_NUMBERS = "add_numbers"
    COUNT_CALLS = "count_calls"
    WEIGH_CUP = "weigh_cup"
    LIST_BODIES = "list_bodies"
    ASK_ABOUT_BODIES = "ask_about_bodies"
    LOCATE_PLACE = "locate_place"

    @property
    def path(self) -> Path:
        """
        Where the definition is stored.
        """
        return Path(__file__).parent / "tool_cases" / f"{self}.json"


class AddNumbersKey(StrEnum):
    """
    The keys of the input and the answer of the tool adding numbers.
    """

    FIRST = "first"
    SECOND = "second"
    SUM = "sum"


class PlaceKey(StrEnum):
    """
    The keys of a place as the tool locating it answers it.
    """

    X = "x"
    Y = "y"


class CountCallsKey(StrEnum):
    """
    The keys of the answer of the tool counting its calls.
    """

    CALLS = "calls"


# %% tools
@dataclass(kw_only=True)
class ToolAddingNumbers(Tool):
    """
    A tool taking two numbers and answering their sum.
    """

    inputs_run_with: list[Mapping[str, Any]] = field(default_factory=list, init=False)
    """
    The input of every call that reached the tool, in order.
    """

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition.from_file(path=ToolDefinitionFile.ADD_NUMBERS.path)

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        self.inputs_run_with.append(arguments)
        return ToolOutcome(
            content={
                AddNumbersKey.SUM: arguments[AddNumbersKey.FIRST]
                + arguments[AddNumbersKey.SECOND]
            }
        )


@dataclass(kw_only=True)
class ToolCountingItsCalls(Tool):
    """
    A tool taking nothing and answering how often it was called.
    """

    calls_made: int = field(default=0, init=False)
    """
    How often the tool has run.
    """

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition.from_file(path=ToolDefinitionFile.COUNT_CALLS.path)

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        self.calls_made += 1
        return ToolOutcome(content={CountCallsKey.CALLS: self.calls_made})


@dataclass(kw_only=True)
class ToolWeighingACup(Tool):
    """
    A tool taking nothing and answering a mass as a graded value.
    """

    mass: float = 0.25
    """
    The mass answered, in kilograms.
    """

    grade: EvidenceGrade = EvidenceGrade.OBSERVED
    """
    How well the mass is said to be backed.
    """

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition.from_file(path=ToolDefinitionFile.WEIGH_CUP.path)

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        return ToolOutcome(
            content={
                GradedValueKey.VALUE: self.mass,
                GradedValueKey.GRADE: self.grade,
                GradedValueKey.UNIT: Unit.KILOGRAM,
            }
        )


@dataclass(kw_only=True)
class ToolLocatingAPlace(Tool):
    """
    A tool taking nothing and answering a place by its coordinates.
    """

    x: float = 1.2
    """
    The place's coordinate along the floor's x axis, in metres.
    """

    y: float = 2.3
    """
    The place's coordinate along the floor's y axis, in metres.
    """

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition.from_file(path=ToolDefinitionFile.LOCATE_PLACE.path)

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        return ToolOutcome(content={PlaceKey.X: self.x, PlaceKey.Y: self.y})
