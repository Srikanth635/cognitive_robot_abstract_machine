"""
The kinds a request names for what fills roles of an action, such as weissbier for what
is poured: what a description of the action in general is specialised by.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from llm_reasoner.ontology.representation.rdf import HypothesisNamespace
from llm_reasoner.ontology.vocabulary.terms import ConceptReference


# %% the kinds of a request
@dataclass(frozen=True, kw_only=True)
class RequestedKinds:
    """
    The kind of thing a request names for each of some roles of an action.
    """

    kind_by_role: Mapping[str, str]
    """
    The kind named for a role, by the name of the role's class: the IRI of a class, or a
    plain name for a kind no ontology at hand has.
    """

    def concept(self, *, role_name: str) -> ConceptReference:
        """
        :param role_name: The name of the class of a role the request names a kind
            for.
        :return: The kind as a concept: the class the IRI names, or a concept of the
            hypothesis namespace for a plain name.
        """
        kind = self.kind_by_role[role_name]
        if "://" in kind:
            return ConceptReference(iri=kind)
        return ConceptReference(iri=HypothesisNamespace.CONCEPTS + kind)

    def worded(self) -> str:
        """
        :return: The kinds as lines of text, one role with its kind to a line, in the
            order of the roles' names.
        """
        return "\n".join(
            f"- {role_name}: {kind}"
            for role_name, kind in sorted(self.kind_by_role.items())
        )
