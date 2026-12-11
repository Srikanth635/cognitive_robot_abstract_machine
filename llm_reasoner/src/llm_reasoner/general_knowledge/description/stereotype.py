"""
A stereotype: a description as one object, whatever the scene; that of an action holds
at first what the ontologies state of the action.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from enum import StrEnum

from llm_reasoner.general_knowledge.profiles import (
    ActionProfile,
    ActionProfiles,
    StatedTerm,
)
from llm_reasoner.ontology.representation.hypothesis import DecodedHypothesis
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ActionDescription,
    EntitySpecification,
    ParameterSpecification,
    PhaseSpecification,
    RoleSpecification,
)
from llm_reasoner.ontology.vocabulary.terms import DescriptionEntity
from typing_extensions import Any, Self


# %% names
class StereotypeIdentifier(StrEnum):
    """
    What the fragments a stereotype is built with are named by. A parameter is named
    by its quantity, a phase by its kind and a role by its class.
    """

    DESCRIPTION = "description"
    """
    The description itself.
    """

    SPECIFICATION_SUFFIX = "_specification"
    """
    Follows the name of a role in the name of the role's specification.
    """

    FILLER_SUFFIX = "_filler"
    """
    Follows the name of a role in the name of the specification of what fills it.
    """


# %% the stereotype
@dataclass(kw_only=True)
class Stereotype:
    """
    A description of what is done, whatever the scene: an instance of a generated
    description class with the fragments it is made of.
    """

    ontology_iri: str
    """
    The IRI of the ontology the description is stated for: that of an action's profile,
    or the one declaring what else is described.
    """

    description: ActionDescription
    """
    The description every other fragment is part of.
    """

    fragments: list[DescriptionEntity]
    """
    Every fragment of the description, the description itself first.
    """

    identifiers: dict[int, str] = field(default_factory=dict)
    """
    The name each fragment is referred to by, keyed by the fragment's identity.
    """

    def identifier(self, *, fragment: DescriptionEntity) -> str:
        """
        :param fragment: A fragment of the stereotype.
        :return: The name the fragment is referred to by.
        """
        return self.identifiers[id(fragment)]

    def fragments_by_identifier(self) -> dict[str, DescriptionEntity]:
        """
        :return: Every fragment, by the name it is referred to by.
        """
        return {self.identifiers[id(fragment)]: fragment for fragment in self.fragments}

    def add_fragments(
        self, *, fragments: Sequence[DescriptionEntity], identifiers: Mapping[int, str]
    ) -> None:
        """
        Makes further fragments part of the stereotype.

        :param fragments: The fragments to add, already linked to the description.
        :param identifiers: The name of each of them, keyed by its identity.
        """
        self.fragments.extend(fragments)
        self.identifiers.update(identifiers)

    def duplicate(self, *, copy_by_original: dict[int, Any] | None = None) -> Self:
        """
        :param copy_by_original: Receives every copy made, keyed by the identity of
            the object it copies.
        :return: A stereotype of the same kind holding copies of the fragments under
            the same names, so that what is written into one never reaches the other.
        """
        if copy_by_original is None:
            copy_by_original = {}
        fragments = deepcopy(self.fragments, copy_by_original)
        return replace(
            self,
            description=copy_by_original[id(self.description)],
            fragments=fragments,
            identifiers={
                id(copy_by_original[id(fragment)]): self.identifiers[id(fragment)]
                for fragment in self.fragments
            },
        )

    def to_hypothesis(self) -> DecodedHypothesis:
        """
        :return: The stereotype as a hypothesis rooted in its description, which is
            written as a graph and checked like any other.
        """
        return DecodedHypothesis(
            root=self.description,
            fragments=list(self.fragments),
            identifiers=dict(self.identifiers),
        )


@dataclass(kw_only=True)
class ActionStereotype(Stereotype):
    """
    The description of one kind of action, whatever the scene.
    """

    action_class_name: str
    """
    The name of the class of the executed action described.
    """

    profile_version: str | None
    """
    The version the profile's ontology stated of itself when the stereotype was built.
    """


# %% stereotypes from the profiles
@dataclass(kw_only=True)
class ActionStereotypes:
    """
    Builds the stereotype of an action from what its profile declares.
    """

    profiles: ActionProfiles
    """
    The profiles of the described actions.
    """

    def stated_stereotype(self, *, action_class_name: str) -> ActionStereotype:
        """
        :param action_class_name: The name of the class of an executed action.
        :return: A new stereotype holding what the ontologies state of the action: its
            task, one specification per role, one parameter per quantity, without a
            value, and one phase per kind of phase.
        :raises ActionWithoutProfile: When no shipped profile describes the action.
        """
        profile = self.profiles.profile_of(action_class_name=action_class_name)
        vocabulary = self.profiles.queries.vocabulary
        description = self.profiles.queries.description_class(
            task=vocabulary.members[profile.task.iri]
        )()
        identifiers = {id(description): str(StereotypeIdentifier.DESCRIPTION)}
        description.has_role_specification = self._role_specifications(
            profile=profile, identifiers=identifiers
        )
        description.has_parameter = [
            self._named(
                fragment=ParameterSpecification(
                    has_parameter_definition=vocabulary.members[quantity.iri]
                ),
                term=quantity,
                identifiers=identifiers,
            )
            for quantity in profile.quantities
        ]
        description.has_phase = [
            self._named(
                fragment=PhaseSpecification(
                    has_phase_kind=vocabulary.members[phase_kind.iri]
                ),
                term=phase_kind,
                identifiers=identifiers,
            )
            for phase_kind in profile.phase_kinds
        ]
        fragments = [
            description,
            *(
                fragment
                for specification in description.has_role_specification
                for fragment in (
                    specification,
                    specification.specifies_role,
                    specification.has_entity_specification,
                )
            ),
            *description.has_parameter,
            *description.has_phase,
        ]
        for fragment in fragments:
            vocabulary.fill_entailed_values(instance=fragment)
        return ActionStereotype(
            action_class_name=action_class_name,
            ontology_iri=profile.ontology_iri,
            profile_version=profile.version,
            description=description,
            fragments=fragments,
            identifiers=identifiers,
        )

    @staticmethod
    def _named(
        *, fragment: DescriptionEntity, term: StatedTerm, identifiers: dict[int, str]
    ) -> DescriptionEntity:
        """
        :param fragment: A fragment stated for a term of the profile.
        :param term: That term.
        :param identifiers: The names given so far, which the fragment's is added to.
        :return: The fragment, named by the term and labelled as the ontologies label
            the term.
        """
        identifiers[id(fragment)] = term.local_name
        fragment.label = term.label or term.local_name
        return fragment

    def _role_specifications(
        self, *, profile: ActionProfile, identifiers: dict[int, str]
    ) -> list[RoleSpecification]:
        """
        :param profile: The profile of an action.
        :param identifiers: The names given so far, which the new fragments' are
            added to.
        :return: One specification per role the profile declares, each naming a role
            of the declared class and a specification of what fills it, which is
            labelled with what the ontologies say of the role.
        """
        vocabulary = self.profiles.queries.vocabulary
        specifications = []
        for role in profile.roles:
            filler = EntitySpecification(label=role.definition or role.local_name)
            specification = RoleSpecification(
                specifies_role=self._named(
                    fragment=vocabulary.definition_named(iri=role.iri)(),
                    term=role,
                    identifiers=identifiers,
                ),
                has_entity_specification=filler,
                label=role.label or role.local_name,
            )
            identifiers[id(filler)] = (
                role.local_name + StereotypeIdentifier.FILLER_SUFFIX
            )
            identifiers[id(specification)] = (
                role.local_name + StereotypeIdentifier.SPECIFICATION_SUFFIX
            )
            specifications.append(specification)
        return specifications
