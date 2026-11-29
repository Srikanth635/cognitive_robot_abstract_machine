"""
The description of an action as it is known: each slice asked of a model once and kept,
then read from what was kept.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from llm_reasoner.general_knowledge.description.slice_writer import SliceWriter
from llm_reasoner.general_knowledge.description.slices import DescriptionSlice
from llm_reasoner.general_knowledge.description.stereotype import ActionStereotypes
from llm_reasoner.general_knowledge.description.store import (
    DescriptionRecord,
    DescriptionStore,
    KeptDescription,
    SliceRecord,
)


# %% the knowledge
@dataclass(kw_only=True)
class DescriptionKnowledge:
    """
    Gives the description of an action with the slices asked for, asking a model only
    for a slice not kept for the action and the version of its profile.
    """

    writer: SliceWriter
    """
    Has a model write a slice that is not kept.
    """

    store: DescriptionStore
    """
    Where the descriptions are kept.
    """

    def current_description(
        self, *, action_class_name: str, description_slices: Sequence[DescriptionSlice]
    ) -> KeptDescription:
        """
        :param action_class_name: The name of the class of an executed action.
        :param description_slices: The slices the description has to hold.
        :return: The newest description kept for the action and the version its
            profile states now, with every slice asked for; a slice it lacks is
            written by a model and the description then kept anew.
        :raises ActionWithoutProfile: When no shipped profile describes the action.
        :raises AnswerRepairsExhausted: When a model's statement of a slice is
            refused after the repairs allowed.
        """
        kept = self._newest_kept(action_class_name=action_class_name)
        lacking = [
            asked
            for asked in description_slices
            if not kept.record.holds_slice(slice_name=asked.name)
        ]
        if not lacking:
            return kept
        extended = KeptDescription(
            record=DescriptionRecord(
                action_class_name=action_class_name,
                ontology_iri=kept.record.ontology_iri,
                ontology_version=kept.record.ontology_version,
                slices=list(kept.record.slices),
            ),
            stereotype=kept.stereotype,
        )
        for asked in lacking:
            written = self.writer.write(
                stereotype=extended.stereotype, description_slice=asked
            )
            extended.record.slices.append(
                SliceRecord(
                    slice_name=str(written.slice_name),
                    client_identity=written.client_identity,
                    repairs=written.repairs,
                )
            )
            self.store.put(description=extended)
        return extended

    def _newest_kept(self, *, action_class_name: str) -> KeptDescription:
        """
        :param action_class_name: The name of the class of an executed action.
        :return: The newest description kept for the action and the version its
            profile states now; when none is kept, what the ontologies state of the
            action, with a record naming no slice, which is not kept.
        """
        profile = self.writer.profiles.profile_of(action_class_name=action_class_name)
        record = self.store.latest_record(
            action_class_name=action_class_name, ontology_version=profile.version
        )
        if record is not None:
            return self.store.get(record_id=record.record_id)
        return KeptDescription(
            record=DescriptionRecord(
                action_class_name=action_class_name,
                ontology_iri=profile.ontology_iri,
                ontology_version=profile.version,
            ),
            stereotype=ActionStereotypes(
                profiles=self.writer.profiles
            ).stated_stereotype(action_class_name=action_class_name),
        )
