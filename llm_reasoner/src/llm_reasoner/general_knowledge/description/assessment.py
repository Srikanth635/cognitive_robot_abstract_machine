"""
Assessing a stereotype against what the ontologies require of a description: which
parts are still open, to be written by a model, and what it states wrongly.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from typing_extensions import Sequence

from llm_reasoner.general_knowledge.description.stereotype import ActionStereotype
from llm_reasoner.ontology.acceptance.derived import RestrictionViolation
from llm_reasoner.ontology.acceptance.rules import (
    AcceptanceRule,
    AcceptanceSuite,
    Violation,
)
from llm_reasoner.ontology.acceptance.suite import OntologyRulesSuite
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    DefinedParameter,
    ParameterSpecification,
)
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary
from llm_reasoner.ontology.vocabulary.terms import (
    DescriptionEntity,
    NamedClass,
    PropertyRestriction,
    TermName,
)


# %% the rules of a stereotype
class StereotypeRuleName(StrEnum):
    """
    The rules a stereotype passes beside the ones the ontologies state.
    """

    QUANTITIES_LEFT_OPEN = "quantities_left_open"
    """
    No named quantity has a value: a stereotype holds for every scene, and a value
    written into it would stand where a measurement or a simulation belongs.
    """


@dataclass(frozen=True, kw_only=True)
class QuantitiesLeftOpen(AcceptanceRule):
    """
    Refuses a parameter that names a quantity and gives it a value, bounds, a unit or
    evidence.
    """

    @property
    def name(self) -> StrEnum:
        return StereotypeRuleName.QUANTITIES_LEFT_OPEN

    def violations(self, *, fragments: Sequence[DescriptionEntity]) -> list[Violation]:
        return [
            Violation(
                rule=self.name,
                fragment=fragment,
                reason=(
                    f"names the quantity {fragment.has_parameter_definition.name} and "
                    "must give it no numeric_value, lower_bound, upper_bound, unit_iri "
                    "or has_value_evidence"
                ),
            )
            for fragment in fragments
            if isinstance(fragment, ParameterSpecification)
            and fragment.has_parameter_definition is not None
            and any(
                stated is not None
                for stated in (
                    fragment.numeric_value,
                    fragment.lower_bound,
                    fragment.upper_bound,
                    fragment.unit_iri,
                    fragment.has_value_evidence,
                )
            )
        ]


# %% what an assessment finds
@dataclass(frozen=True, kw_only=True)
class OpenPart:
    """
    Something the ontologies require a fragment to state that it does not state yet.
    """

    fragment: DescriptionEntity
    """
    The fragment that has to state the part.
    """

    field_name: str
    """
    The field of the fragment the part is stated in.
    """

    required_class: type[DescriptionEntity] | None
    """
    The generated class the part has to be an instance of; ``None`` when the
    requirement is not a single generated class, such as a text or a nested condition.
    """

    requirement: str
    """
    What is required, in the ontologies' vocabulary.
    """


@dataclass(frozen=True, kw_only=True)
class StereotypeAssessment:
    """
    What checking a stereotype against the rules found.
    """

    open_parts: list[OpenPart]
    """
    What the stereotype does not state yet, in the order the rules report it.
    """

    faults: list[Violation]
    """
    What the stereotype states against a rule, which has to be corrected.
    """


# %% the suite
@dataclass(kw_only=True)
class StereotypeSuite(AcceptanceSuite):
    """
    The rules a stereotype is assessed by: those the ontologies state, and that a named
    quantity is left without a value.
    """

    vocabulary: Vocabulary
    """
    The generated vocabulary the rules are read from.
    """

    @classmethod
    def from_vocabulary(cls, *, vocabulary: Vocabulary) -> StereotypeSuite:
        """
        :param vocabulary: The generated vocabulary the rules are read from.
        :return: The suite of the ontologies' rules and the rules of a stereotype.
        """
        return cls(
            rules=[
                *OntologyRulesSuite.from_vocabulary(vocabulary=vocabulary).rules,
                QuantitiesLeftOpen(),
            ],
            vocabulary=vocabulary,
        )

    def assess(self, *, stereotype: ActionStereotype) -> StereotypeAssessment:
        """
        :param stereotype: A stereotype.
        :return: The parts it leaves open and the faults it has. A named quantity
            lacking its value is neither: a stereotype never gives one.
        """
        open_parts: list[OpenPart] = []
        faults: list[Violation] = []
        for violation in self.violations(fragments=stereotype.fragments):
            if not isinstance(violation, RestrictionViolation):
                faults.append(violation)
                continue
            if violation.owner is DefinedParameter:
                continue
            if self._requires_something_missing(violation=violation):
                open_parts.append(self._open_part(violation=violation))
                continue
            faults.append(violation)
        return StereotypeAssessment(open_parts=open_parts, faults=faults)

    @staticmethod
    def _requires_something_missing(*, violation: RestrictionViolation) -> bool:
        """
        :param violation: A restriction a fragment fails.
        :return: Whether the fragment fails it by not stating enough, which stating
            more repairs, and not by what it states.
        """
        return (
            isinstance(violation.expression, PropertyRestriction)
            and not violation.expression.quantifier.holds_without_values
        )

    def _open_part(self, *, violation: RestrictionViolation) -> OpenPart:
        """
        :param violation: A property restriction a fragment fails by not stating
            enough.
        :return: The part the fragment has to state.
        """
        restriction = violation.expression
        filler = restriction.filler
        return OpenPart(
            fragment=violation.fragment,
            field_name=TermName(iri=restriction.property_iri).python_attribute_name,
            required_class=(
                self.vocabulary.definition_named(iri=filler.iri)
                if isinstance(filler, NamedClass)
                else None
            ),
            requirement=violation.reason,
        )
