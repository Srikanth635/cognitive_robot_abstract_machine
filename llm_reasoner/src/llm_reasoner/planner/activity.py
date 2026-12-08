"""
The stereotype of an activity: the description of what a caller names in words, such as
setting a table, started from the name alone and filled view by view.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.general_knowledge.description.stereotype import (
    Stereotype,
    StereotypeIdentifier,
)
from llm_reasoner.ontology.files import ShippedOntology
from llm_reasoner.ontology.vocabulary.generated.compositions.composite_actions import (
    ActivityDescription,
)
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary


# %% the stereotype of an activity
@dataclass(kw_only=True)
class ActivityStereotype(Stereotype):
    """
    The description of one activity, whatever the scene it is carried out in.

    .. note:: The ontologies state nothing of an activity beforehand, where they state
        the roles, quantities and phases of an action; everything it holds is written.
    """

    activity: str
    """
    The activity, in the caller's words.
    """

    @classmethod
    def from_activity(
        cls, *, activity: str, vocabulary: Vocabulary
    ) -> ActivityStereotype:
        """
        :param activity: An activity, in the caller's words.
        :param vocabulary: The generated vocabulary of the ontologies.
        :return: A new stereotype holding nothing but the description of the activity,
            labelled with those words.
        """
        description = ActivityDescription(label=activity)
        vocabulary.fill_entailed_values(instance=description)
        return cls(
            activity=activity,
            ontology_iri=ShippedOntology.COMPOSITE_ACTIONS,
            description=description,
            fragments=[description],
            identifiers={id(description): str(StereotypeIdentifier.DESCRIPTION)},
        )
