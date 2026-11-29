"""
The predefined queries over the causal view of a stereotype, each asked in the entity
query language: the links, where they apply, what follows from one, what brings a
condition about, and what is kept from coming about.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.entity_query_language.factories import an, entity, in_, variable
from krrood.entity_query_language.predicate import symbolic_function
from typing_extensions import Any

from llm_reasoner.general_knowledge.description.condition_quantities import (
    ConditionQuantities,
)
from llm_reasoner.general_knowledge.description.stereotype import ActionStereotype
from llm_reasoner.general_knowledge.description.wording import DescriptionWording
from llm_reasoner.ontology.vocabulary.generated.causality.causal_mechanisms import (
    CausalLink,
    SuppressionSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
    ParameterSpecification,
    PhaseSpecification,
)


# %% the queries
@dataclass(kw_only=True)
class CausalQueries:
    """
    The questions asked of the causal view of one stereotype.
    """

    stereotype: ActionStereotype
    """
    The stereotype asked about.
    """

    def links(self) -> list[CausalLink]:
        """
        :return: Every causal link the stereotype states.
        """
        return list(an(entity(self._link())).evaluate())

    def links_during(self, *, phase: PhaseSpecification) -> list[CausalLink]:
        """
        :param phase: A phase.
        :return: The links applying during the phase.
        """
        link = self._link()
        return list(an(entity(link).where(in_(phase, link.applies_during))).evaluate())

    def links_bringing_about(
        self, *, effect: ConditionSpecification
    ) -> list[CausalLink]:
        """
        :param effect: A condition.
        :return: The links whose effect is the condition, or one saying the same.
        """
        link = self._link()
        return self._links_stating(
            link=link, stated_by_link=link.consequent, condition=effect
        )

    def links_caused_by(self, *, cause: ConditionSpecification) -> list[CausalLink]:
        """
        :param cause: A condition.
        :return: The links whose cause is the condition, or one saying the same.
        """
        link = self._link()
        return self._links_stating(
            link=link, stated_by_link=link.antecedent, condition=cause
        )

    def _links_stating(
        self, *, link: Any, stated_by_link: Any, condition: ConditionSpecification
    ) -> list[CausalLink]:
        """
        :param link: A variable ranging over causal links.
        :param stated_by_link: The cause or the effect of that variable.
        :param condition: A condition.
        :return: The links whose cause or effect, as given, says the same as the
            condition.
        """
        wording = DescriptionWording(stereotype=self.stereotype)
        return list(
            an(
                entity(link).where(
                    symbolic_function(wording.condition)(stated=stated_by_link)
                    == wording.condition(stated=condition)
                )
            ).evaluate()
        )

    def chain_from(self, *, link: CausalLink) -> list[CausalLink]:
        """
        :param link: A causal link.
        :return: The links following it in its causal chains, directly and through
            others, each once, in the order reached.
        """
        reached: dict[int, CausalLink] = {}
        pending = list(link.precedes_link)
        while pending:
            following = pending.pop(0)
            if id(following) in reached:
                continue
            reached[id(following)] = following
            pending.extend(following.precedes_link)
        return list(reached.values())

    def starting_links(self) -> list[CausalLink]:
        """
        :return: The links no other link precedes: where the causal chains start.
        """
        followed = [
            following for link in self.links() for following in link.precedes_link
        ]
        return [
            link
            for link in self.links()
            if not any(link is following for following in followed)
        ]

    @staticmethod
    def cause_quantities(*, link: CausalLink) -> list[ParameterSpecification]:
        """
        :param link: A causal link.
        :return: The quantities its cause and its enabling conditions refer to: what
            the effect is said to depend on.
        """
        quantities = ConditionQuantities()
        found: dict[int, ParameterSpecification] = {}
        for condition in (link.antecedent, *link.enabling_condition):
            for parameter in quantities.referred_parameters(stated=condition):
                found.setdefault(id(parameter), parameter)
        return list(found.values())

    def suppressions(self) -> list[SuppressionSpecification]:
        """
        :return: Every suppression the stereotype states: the links whose effect is
            kept from coming about, each with what keeps it so.
        """
        suppression = variable(
            SuppressionSpecification, domain=self.stereotype.fragments
        )
        return list(an(entity(suppression)).evaluate())

    def _link(self) -> Any:
        """
        :return: A variable ranging over the causal links of the stereotype.
        """
        return variable(CausalLink, domain=self.stereotype.fragments)
