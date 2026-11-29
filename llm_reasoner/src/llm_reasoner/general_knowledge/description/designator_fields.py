"""
The fields of an executed action as a designator sees them: each field the profile ties
to a role or a quantity, with what the request names for it and what the description
says that bears on it.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.entity_query_language.factories import an, entity, variable

from llm_reasoner.general_knowledge.description.dynamical_model_queries import (
    DynamicalModelQueries,
)
from llm_reasoner.general_knowledge.description.frame_queries import FrameQueries
from llm_reasoner.general_knowledge.description.joined_queries import JoinedQueries
from llm_reasoner.general_knowledge.description.requested_kinds import RequestedKinds
from llm_reasoner.general_knowledge.description.stereotype import ActionStereotype
from llm_reasoner.general_knowledge.description.stereotype_queries import (
    StereotypeQueries,
)
from llm_reasoner.general_knowledge.profiles import (
    ActionProfile,
    QuantityDefinition,
    RoleDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.causality.causal_mechanisms import (
    CausalLink,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
    ParameterSpecification,
    RoleSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.physics_control.physical_models import (
    ModelVariable,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.frame_perspective import (
    FrameDefinition,
)
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary
from llm_reasoner.ontology.vocabulary.terms import ConceptReference, FieldLinkKind


# %% one field
@dataclass(frozen=True, kw_only=True)
class DesignatorField:
    """
    One field of the executed action, with what a designator knows that bears on it.
    """

    python_field_name: str
    """
    The name of the field on the class of the executed action.
    """

    tie: FieldLinkKind
    """
    How the field belongs to its role or quantity.
    """

    role_specification: RoleSpecification | None
    """
    The specification of the role the field's value fills; ``None`` for a field taking
    the value of a quantity.
    """

    parameter: ParameterSpecification | None
    """
    The parameter naming the quantity whose value the field takes; ``None`` for a field
    whose value fills a role.
    """

    requested_kind: str | None
    """
    The kind the request names for the field's role; ``None`` where it names none, and
    for a quantity.
    """

    assumed_fillers: list[ConceptReference]
    """
    The kinds of thing the frame assumes to fill the field's role when nothing is said;
    empty for a quantity and for a description stating no frame.
    """

    conditions: list[ConditionSpecification]
    """
    The conditions of any view that say something of what fills the field's role, or
    that compare the field's quantity.
    """

    dependent_links: list[CausalLink]
    """
    The causal links whose cause or enabling conditions refer to the field's quantity:

    the effects that depend on the value the field is given. Empty for a role.
    """

    following_variables: list[ModelVariable]
    """
    The variables of the dynamical model whose equation uses the field's quantity:

    what directly follows from the value the field is given. Empty for a role.
    """


# %% the fields of one designator
@dataclass(kw_only=True)
class DesignatorFields:
    """
    Reads the fields of an executed action off its profile and its description.
    """

    stereotype: ActionStereotype
    """
    The description of the action, as it reads for the action asked about.
    """

    profile: ActionProfile
    """
    The profile of the action, which ties roles and quantities to fields.
    """

    vocabulary: Vocabulary
    """
    The generated vocabulary, which gives the class of a role and the member of a
    quantity.
    """

    requested_kinds: RequestedKinds | None
    """
    The kinds the request names; ``None`` for the action in general.
    """

    def fields(self) -> list[DesignatorField]:
        """
        :return: One entry per field the profile ties to a role or to a quantity, the
            fields of roles first, each in the order of the profile.
        """
        return [
            *(
                self._role_field(
                    role=role, python_field_name=python_field_name, tie=tie
                )
                for role in self.profile.roles
                for python_field_name, tie in self._ties(definition=role)
            ),
            *(
                self._quantity_field(
                    quantity=quantity, python_field_name=python_field_name, tie=tie
                )
                for quantity in self.profile.quantities
                for python_field_name, tie in self._ties(definition=quantity)
            ),
        ]

    @staticmethod
    def _ties(
        *, definition: RoleDefinition | QuantityDefinition
    ) -> list[tuple[str, FieldLinkKind]]:
        """
        :return: The name of each field the profile ties to the role or quantity,
            with how it is tied.
        """
        return [
            (link.field.python_field_name, link.kind) for link in definition.field_links
        ]

    def _role_field(
        self, *, role: RoleDefinition, python_field_name: str, tie: FieldLinkKind
    ) -> DesignatorField:
        """
        :return: The field of a role, with what the request names and the frame
            assumes for the role, and the conditions about what fills it.
        """
        specification = StereotypeQueries(
            stereotype=self.stereotype
        ).role_specification(role_class=self.vocabulary.definition_named(iri=role.iri))
        kinds = (
            {} if self.requested_kinds is None else self.requested_kinds.kind_by_role
        )
        return DesignatorField(
            python_field_name=python_field_name,
            tie=tie,
            role_specification=specification,
            parameter=None,
            requested_kind=kinds.get(role.local_name),
            assumed_fillers=self._assumed_fillers(role_specification=specification),
            conditions=JoinedQueries(
                stereotype=self.stereotype
            ).conditions_about_entity(involved=specification.has_entity_specification),
            dependent_links=[],
            following_variables=[],
        )

    def _quantity_field(
        self,
        *,
        quantity: QuantityDefinition,
        python_field_name: str,
        tie: FieldLinkKind,
    ) -> DesignatorField:
        """
        :return: The field of a quantity, with the conditions comparing the quantity
            and the causal links depending on it.
        """
        parameter = StereotypeQueries(stereotype=self.stereotype).parameter_naming(
            quantity=self.vocabulary.members[quantity.iri]
        )
        joined = JoinedQueries(stereotype=self.stereotype)
        model = DynamicalModelQueries(stereotype=self.stereotype)
        return DesignatorField(
            python_field_name=python_field_name,
            tie=tie,
            role_specification=None,
            parameter=parameter,
            requested_kind=None,
            assumed_fillers=[],
            conditions=joined.conditions_about_quantity(parameter=parameter),
            dependent_links=joined.links_depending_on(parameter=parameter),
            following_variables=[
                following
                for standing in model.variables_standing_for(
                    quantity=parameter.has_parameter_definition
                )
                for following in model.variables_following_from(model_variable=standing)
            ],
        )

    def _assumed_fillers(
        self, *, role_specification: RoleSpecification
    ) -> list[ConceptReference]:
        """
        :return: What the frame of the action asked about assumes for the slots
            standing for the role: the frame of the narrower action where the
            description holds one, else the frame of the action in general.
        """
        frame = variable(FrameDefinition, domain=self.stereotype.fragments)
        frames = list(an(entity(frame)).evaluate())
        if not frames:
            return []
        narrowest = next(
            (stated for stated in frames if stated.parent_frame is not None), frames[0]
        )
        queries = FrameQueries(stereotype=self.stereotype)
        return [
            assumed
            for slot in queries.slots_standing_for_role(
                role_specification=role_specification
            )
            for assumed in queries.assumed_fillers(frame=narrowest, slot=slot)
        ]
