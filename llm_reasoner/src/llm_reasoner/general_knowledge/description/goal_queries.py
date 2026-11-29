"""
The predefined queries over the goals and objectives of a stereotype, each asked in the
entity query language: the terms in their order of precedence, what a quantity is
optimised by, what is traded off against what, and which quantities a judgement rests
on.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.entity_query_language.factories import an, entity, variable

from llm_reasoner.general_knowledge.description.condition_quantities import (
    ConditionQuantities,
)
from llm_reasoner.general_knowledge.description.exceptions import ViewNotStated
from llm_reasoner.general_knowledge.description.stereotype import ActionStereotype
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
    ConstraintSpecification,
    ParameterDefinition,
    ParameterSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.planning.objectives_tradeoffs import (
    ObjectiveSet,
    ObjectiveTerm,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    OutcomeSpecification,
)
from llm_reasoner.ontology.vocabulary.terms import DescriptionEntity


# %% the queries
@dataclass(kw_only=True)
class GoalQueries:
    """
    The questions asked of the goals and objectives of one stereotype.
    """

    stereotype: ActionStereotype
    """
    The stereotype asked about.
    """

    def objective_set(self) -> ObjectiveSet:
        """
        :return: The objective set of the action.
        :raises ViewNotStated: When the stereotype states none.
        """
        stated = variable(ObjectiveSet, domain=self.stereotype.fragments)
        found = list(an(entity(stated)).evaluate())
        if not found:
            raise ViewNotStated(
                required_class_name=ObjectiveSet.__name__,
                action_class_name=self.stereotype.action_class_name,
            )
        return found[0]

    def constraints(self) -> list[ConstraintSpecification]:
        """
        :return: The constraints of the whole action that hold of the stereotype, in
            the order the description holds them.
        """
        return [
            constraint
            for constraint in self.stereotype.description.has_constraint
            if self._holds(fragment=constraint)
        ]

    def outcomes(self) -> list[OutcomeSpecification]:
        """
        :return: The outcomes of the action that hold of the stereotype, in the
            order the description holds them.
        """
        return [
            outcome
            for outcome in self.stereotype.description.has_outcome
            if self._holds(fragment=outcome)
        ]

    def _holds(self, *, fragment: DescriptionEntity) -> bool:
        """
        :return: Whether the fragment is among the fragments of the stereotype, which
            one read for a narrower action leaves out when it is set aside.
        """
        return any(fragment is held for held in self.stereotype.fragments)

    def terms_by_precedence(self) -> list[ObjectiveTerm]:
        """
        :return: The terms of the objective set, those with a rank first in the order
            of their ranks, then those without one.
        :raises ViewNotStated: When the stereotype states no objective set.
        """
        terms = self.objective_set().has_term
        ranked = sorted(
            (term for term in terms if term.rank is not None),
            key=lambda term: term.rank,
        )
        return [*ranked, *(term for term in terms if term.rank is None)]

    def terms_optimising(self, *, quantity: ParameterDefinition) -> list[ObjectiveTerm]:
        """
        :param quantity: A quantity.
        :return: The terms making that quantity as small or as large as it can be.
        """
        term = variable(ObjectiveTerm, domain=self.stereotype.fragments)
        return list(
            an(
                entity(term).where(
                    term.metric_parameter.has_parameter_definition == quantity
                )
            ).evaluate()
        )

    @staticmethod
    def judged_quantities(
        *, conditions: list[ConditionSpecification | None]
    ) -> list[ParameterSpecification]:
        """
        :param conditions: Conditions, such as the criteria of success and failure.
        :return: The quantities those conditions refer to, each once, in the order
            met: what has to be known to judge by them.
        """
        quantities = ConditionQuantities()
        found: dict[int, ParameterSpecification] = {}
        for condition in conditions:
            for parameter in quantities.referred_parameters(stated=condition):
                found.setdefault(id(parameter), parameter)
        return list(found.values())
