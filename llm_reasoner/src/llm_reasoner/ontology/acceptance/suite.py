"""
The acceptance suite of the rules the ontologies themselves state.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.ontology.acceptance.derived import RangesHold, RestrictionsHold
from llm_reasoner.ontology.acceptance.restrictions import ClosedWorldMembership
from llm_reasoner.ontology.acceptance.rules import AcceptanceSuite
from llm_reasoner.ontology.acceptance.shapes import ShapesHold, StructureShapes
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary


# %% the suite
@dataclass(kw_only=True)
class OntologyRulesSuite(AcceptanceSuite):
    """
    The rules the ontologies state: their restrictions and ranges, and the structural
    rules of their shapes.
    """

    @classmethod
    def from_vocabulary(cls, *, vocabulary: Vocabulary) -> OntologyRulesSuite:
        """
        :param vocabulary: The generated vocabulary the rules are read from.
        :return: The suite of the rules the vocabulary's ontologies state.
        """
        membership = ClosedWorldMembership(vocabulary=vocabulary)
        return cls(
            rules=[
                RestrictionsHold(membership=membership),
                RangesHold(membership=membership),
                ShapesHold(
                    shapes=StructureShapes.from_vocabulary(vocabulary=vocabulary)
                ),
            ]
        )
