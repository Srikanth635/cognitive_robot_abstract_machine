"""
The acceptance rules a description must pass, and the violations they report.

A rule names itself with a member of an enumeration whose documentation is the reason
the rule exists. A violation names the rule and the fragment at fault.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

from rdflib import URIRef
from typing_extensions import Any, Sequence

from llm_reasoner.ontology.vocabulary.terms import DescriptionEntity


# %% violations
class Severity(StrEnum):
    """
    How a violation bears on keeping the description.
    """

    ERROR = "error"
    """
    The description is not kept until the violation is repaired.
    """

    WARNING = "warning"
    """
    The description is kept, and the violation is recorded with it.
    """


@dataclass(frozen=True, kw_only=True)
class Violation:
    """
    One fragment failing one acceptance rule.
    """

    rule: str
    """
    The name of the rule the fragment fails: a rule's enumeration member, or the name
    of the shape stating it.
    """

    fragment: Any
    """
    The fragment at fault, or the IRI naming it in a description given as RDF.
    """

    reason: str
    """
    What the fragment fails to meet, in the ontology's vocabulary.
    """

    severity: Severity = Severity.ERROR
    """
    How the violation bears on keeping the description.
    """

    involved: tuple[Any, ...] = ()
    """
    The other fragments the violation concerns, such as the events a structure leaves
    unmonitored.
    """

    def __str__(self) -> str:
        """
        :return: The rule, the fragment at fault by its label or IRI, and the reason.
        """
        if isinstance(self.fragment, URIRef):
            return f"[{self.rule}] {self.fragment}: {self.reason}"
        label = self.fragment.label or type(self.fragment).__name__
        return f"[{self.rule}] {label}: {self.reason}"


# %% rules
class AcceptanceRule(ABC):
    """
    A check every kept description passes.
    """

    @property
    @abstractmethod
    def name(self) -> StrEnum:
        """
        The rule's name, whose documentation states why the rule exists.
        """

    @abstractmethod
    def violations(self, *, fragments: Sequence[DescriptionEntity]) -> list[Violation]:
        """
        :param fragments: The fragments of one description.
        :return: Every violation of the rule among them.
        """


@dataclass(kw_only=True)
class AcceptanceSuite:
    """
    Acceptance rules checked together.
    """

    rules: Sequence[AcceptanceRule]
    """
    The rules.
    """

    def violations(self, *, fragments: Sequence[DescriptionEntity]) -> list[Violation]:
        """
        :param fragments: The fragments of one description.
        :return: Every violation of every rule among them, in the order of the rules.
        """
        return [
            violation
            for rule in self.rules
            for violation in rule.violations(fragments=fragments)
        ]
