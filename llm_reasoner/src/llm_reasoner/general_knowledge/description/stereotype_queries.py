"""
The predefined queries over a stereotype, each asked in the entity query language: the
fragment stated for a term the action's profile declares.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.entity_query_language.factories import an, entity, variable
from typing_extensions import Any

from llm_reasoner.general_knowledge.description.exceptions import (
    TermNotStatedInStereotype,
)
from llm_reasoner.general_knowledge.description.stereotype import ActionStereotype
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
    ParameterSpecification,
    ParticipantRole,
    PhaseSpecification,
    RoleSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseKind,
)


# %% the queries
@dataclass(kw_only=True)
class StereotypeQueries:
    """
    The questions asked of one stereotype by the terms it was stated for.
    """

    stereotype: ActionStereotype
    """
    The stereotype asked about.
    """

    def parameter_naming(
        self, *, quantity: ParameterDefinition
    ) -> ParameterSpecification:
        """
        :param quantity: A quantity.
        :return: The parameter of the description that names the quantity.
        :raises TermNotStatedInStereotype: When no parameter names it.
        """
        parameter = variable(
            ParameterSpecification, domain=self.stereotype.description.has_parameter
        )
        return self._the_one_found(
            found=an(
                entity(parameter).where(parameter.has_parameter_definition == quantity)
            ).evaluate(),
            term_iri=quantity.value,
        )

    def phase_of_kind(self, *, phase_kind: PhaseKind) -> PhaseSpecification:
        """
        :param phase_kind: A kind of phase.
        :return: The phase of the description that is of the kind.
        :raises TermNotStatedInStereotype: When no phase is of it.
        """
        phase = variable(
            PhaseSpecification, domain=self.stereotype.description.has_phase
        )
        return self._the_one_found(
            found=an(
                entity(phase).where(phase.has_phase_kind == phase_kind)
            ).evaluate(),
            term_iri=phase_kind.value,
        )

    def role_specification(
        self, *, role_class: type[ParticipantRole]
    ) -> RoleSpecification:
        """
        :param role_class: The generated class of a role.
        :return: The specification of the description whose role is of exactly that
            class.
        :raises TermNotStatedInStereotype: When no specification names such a role.
        """
        specification = variable(
            RoleSpecification,
            domain=self.stereotype.description.has_role_specification,
        )
        return self._the_one_found(
            found=an(
                entity(specification).where(
                    specification.specifies_role.term.iri == role_class.term.iri
                )
            ).evaluate(),
            term_iri=role_class.term.iri,
        )

    def _the_one_found(self, *, found: Any, term_iri: str) -> Any:
        """
        :param found: The fragments a query found for a term.
        :param term_iri: The IRI of that term.
        :return: The first fragment found.
        :raises TermNotStatedInStereotype: When the query found none.
        """
        fragments = list(found)
        if not fragments:
            raise TermNotStatedInStereotype(
                term_iri=term_iri,
                action_class_name=self.stereotype.action_class_name,
            )
        return fragments[0]
