"""
The queries joining the views of a stereotype on one of its parts: what the conditions
of every view say of one quantity or one thing, which causes depend on a quantity, and
which disagreements are about a phase.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.entity_query_language.factories import an, entity, variable

from llm_reasoner.general_knowledge.description.causal_queries import CausalQueries
from llm_reasoner.general_knowledge.description.condition_entities import (
    ConditionEntities,
)
from llm_reasoner.general_knowledge.description.condition_meaning import (
    ConditionMeaning,
)
from llm_reasoner.general_knowledge.description.condition_quantities import (
    ConditionQuantities,
)
from llm_reasoner.general_knowledge.description.stereotype import ActionStereotype
from llm_reasoner.general_knowledge.description.view_agreement import (
    ViewAgreement,
    ViewDisagreement,
)
from llm_reasoner.ontology.vocabulary.generated.causality.causal_mechanisms import (
    CausalLink,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
    EntitySpecification,
    ParameterSpecification,
    PhaseSpecification,
)


# %% the queries
@dataclass(kw_only=True)
class JoinedQueries:
    """
    The questions asked of every view of one stereotype at once.
    """

    stereotype: ActionStereotype
    """
    The stereotype asked about.
    """

    def conditions_about_quantity(
        self, *, parameter: ParameterSpecification
    ) -> list[ConditionSpecification]:
        """
        :param parameter: A quantity of the action.
        :return: The conditions of any view that compare the quantity; of conditions
            saying the same, the first.
        """
        quantities = ConditionQuantities()
        return ConditionMeaning().distinct_conditions(
            conditions=[
                condition
                for condition in self._conditions()
                if any(
                    referred is parameter
                    for referred in quantities.referred_parameters(stated=condition)
                )
            ]
        )

    def conditions_about_entity(
        self, *, involved: EntitySpecification
    ) -> list[ConditionSpecification]:
        """
        :param involved: The specification of an entity.
        :return: The conditions of any view saying a relation of the entity; of
            conditions saying the same, the first.
        """
        entities = ConditionEntities()
        return ConditionMeaning().distinct_conditions(
            conditions=[
                condition
                for condition in self._conditions()
                if any(
                    bound is involved
                    for bound in entities.bound_entities(stated=condition)
                )
            ]
        )

    def links_depending_on(
        self, *, parameter: ParameterSpecification
    ) -> list[CausalLink]:
        """
        :param parameter: A quantity of the action.
        :return: The causal links whose cause or enabling conditions refer to the
            quantity: the effects that depend on it.
        """
        causal = CausalQueries(stereotype=self.stereotype)
        return [
            link
            for link in causal.links()
            if any(
                referred is parameter for referred in causal.cause_quantities(link=link)
            )
        ]

    def disagreements_about(
        self, *, phase: PhaseSpecification
    ) -> list[ViewDisagreement]:
        """
        :param phase: A phase.
        :return: The disagreements between the views that are about the phase.
        """
        return [
            found
            for found in ViewAgreement(stereotype=self.stereotype).disagreements()
            if any(concerned is phase for concerned in found.phases)
        ]

    def _conditions(self) -> list[ConditionSpecification]:
        """
        :return: Every condition the stereotype holds, of whatever view.
        """
        condition = variable(ConditionSpecification, domain=self.stereotype.fragments)
        return list(an(entity(condition)).evaluate())
