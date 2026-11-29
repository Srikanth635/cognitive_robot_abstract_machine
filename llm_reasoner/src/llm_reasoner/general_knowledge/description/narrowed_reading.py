"""
Reading a description specialised for the kinds a request names as one description of
the narrower action: what holds in general together with what the kinds add, without
what they set aside.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from operator import attrgetter

from krrood.entity_query_language.factories import an, entity, variable

from llm_reasoner.general_knowledge.description.stereotype import ActionStereotype
from llm_reasoner.general_knowledge.description.store import KeptDescription
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    NarrowingSpecification,
)
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary
from llm_reasoner.ontology.vocabulary.terms import DescriptionEntity


# %% which fragment refers to which
@dataclass(kw_only=True)
class FragmentReferences:
    """
    Which fragments of a stereotype refer to which, each fragment told by its identity.
    """

    referrers: dict[int, set[int]] = field(default_factory=dict)
    """
    The fragments referring to a fragment, by the fragment referred to.
    """

    sole_values: dict[int, set[int]] = field(default_factory=dict)
    """
    The fragments a fragment refers to through fields taking one value, by the fragment
    referring: what it is about and cannot hold without.
    """


# %% the reading
@dataclass(kw_only=True)
class NarrowedReading:
    """
    Gives a specialised description as it reads for the narrower action.
    """

    vocabulary: Vocabulary
    """
    The generated vocabulary, which tells the fields of a fragment.
    """

    def narrowed(self, *, kept: KeptDescription) -> KeptDescription:
        """
        :param kept: A description, specialised or not.
        :return: The description with the same record and without the fragments of
            :meth:`parts_left_out`. A description setting nothing aside reads as it
            is.
        """
        stereotype = kept.stereotype
        left_out = self.parts_left_out(stereotype=stereotype)
        if not left_out:
            return kept
        return KeptDescription(
            record=kept.record,
            stereotype=ActionStereotype(
                action_class_name=stereotype.action_class_name,
                ontology_iri=stereotype.ontology_iri,
                profile_version=stereotype.profile_version,
                description=stereotype.description,
                fragments=[
                    fragment
                    for fragment in stereotype.fragments
                    if id(fragment) not in left_out
                ],
                identifiers=stereotype.identifiers,
            ),
        )

    def parts_left_out(self, *, stereotype: ActionStereotype) -> set[int]:
        """
        :param stereotype: A stereotype.
        :return: The identities of the fragments that do not hold for the narrower
            action: those a narrowing sets aside, every fragment that only fragments
            left out refer to, and every fragment but the description that refers
            to one left out through a field taking one value.
        """
        narrowing = variable(NarrowingSpecification, domain=stereotype.fragments)
        left_out = {
            id(part)
            for stated in an(entity(narrowing)).evaluate()
            for part in stated.sets_aside
        }
        if not left_out:
            return left_out
        references = self._references(stereotype=stereotype)
        found_more = True
        while found_more:
            following = {
                held
                for held, referrers in references.referrers.items()
                if referrers <= left_out
            } | {
                referrer
                for referrer, sole_values in references.sole_values.items()
                if sole_values & left_out
            }
            following.discard(id(stereotype.description))
            found_more = not following <= left_out
            left_out |= following
        return left_out

    def _references(self, *, stereotype: ActionStereotype) -> FragmentReferences:
        """
        :return: Which fragments of the stereotype refer to which; the description
            is about none of the fragments it refers to.
        """
        references = FragmentReferences()
        for fragment in stereotype.fragments:
            for name in self.vocabulary.declared_value_types(owner=type(fragment)):
                value = attrgetter(name)(fragment)
                takes_one_value = not isinstance(value, list)
                for held in [value] if takes_one_value else value:
                    if not isinstance(held, DescriptionEntity):
                        continue
                    references.referrers.setdefault(id(held), set()).add(id(fragment))
                    if takes_one_value and fragment is not stereotype.description:
                        references.sole_values.setdefault(id(fragment), set()).add(
                            id(held)
                        )
        return references
