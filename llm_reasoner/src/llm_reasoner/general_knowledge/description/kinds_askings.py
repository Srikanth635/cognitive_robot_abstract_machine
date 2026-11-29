"""
Two askings of what the kinds a request names change of one view of an action: the
change as it is kept in the specialisation, and the same change written once more into
the specialisation as it stood before.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.general_knowledge.description.requested_kinds import RequestedKinds
from llm_reasoner.general_knowledge.description.slices import DescriptionSlice
from llm_reasoner.general_knowledge.description.specialisation import (
    SpecialisationRecord,
    Specialisations,
)
from llm_reasoner.general_knowledge.description.specialisation_views import (
    SpecialisationViews,
)
from llm_reasoner.general_knowledge.description.store import (
    DescriptionRecord,
    DescriptionStore,
)
from llm_reasoner.general_knowledge.description.view_askings import (
    AskedSlice,
    ViewAskings,
)


# %% asking a change twice
@dataclass(kw_only=True)
class KindsAskings(ViewAskings):
    """
    Has what requested kinds change of a view written a second time and compares it with
    the kept change.

    A change stating nothing is an asking like any other.
    """

    specialisations: Specialisations
    """
    Gives the specialisation for the kinds, having the change written where it is not
    kept yet.
    """

    kinds: RequestedKinds
    """
    The kinds a request names, whose changes are compared.
    """

    @classmethod
    def from_view_askings(
        cls,
        *,
        askings: ViewAskings,
        specialisations: Specialisations,
        kinds: RequestedKinds,
    ) -> KindsAskings:
        """
        :param askings: The askings of views of actions in general.
        :param specialisations: Gives the specialisations for kinds.
        :param kinds: The kinds a request names.
        :return: Askings of what those kinds change, written by the same second
            writer and kept in the same second store.
        """
        return cls(
            knowledge=askings.knowledge,
            second_writer=askings.second_writer,
            second_store=askings.second_store,
            specialisations=specialisations,
            kinds=kinds,
        )

    @property
    def kept_store(self) -> DescriptionStore:
        """
        Unlike :attr:`ViewAskings.kept_store`, where the specialisations are kept.
        """
        return self.specialisations.store

    def _asked_slice(
        self, *, action_class_name: str, description_slice: DescriptionSlice
    ) -> AskedSlice:
        """
        Unlike :meth:`ViewAskings._asked_slice`, the slice asked for twice states what
        :attr:`kinds` change of the view, which is one of
        :attr:`SpecialisationViews.narrowed_views`, and is held by the specialisation.
        """
        return AskedSlice(
            record=self.specialisations.current_specialisation(
                action_class_name=action_class_name,
                kinds=self.kinds,
                views=[description_slice],
            ).record,
            description_slice=SpecialisationViews.view_for_kinds(
                view=description_slice, kinds=self.kinds
            ),
        )

    def _latest_record(
        self,
        *,
        store: DescriptionStore,
        record: DescriptionRecord,
        slice_names: list[str],
    ) -> DescriptionRecord | None:
        """
        Unlike :meth:`ViewAskings._latest_record`, only a record of a specialisation for
        :attr:`kinds` counts.
        """
        requested = dict(self.kinds.kind_by_role)
        matching = [
            found
            for found in store.records_holding(
                action_class_name=record.action_class_name,
                ontology_version=record.ontology_version,
                slice_names=slice_names,
            )
            if isinstance(found, SpecialisationRecord)
            and found.requested_kinds == requested
        ]
        return max(matching, key=lambda found: found.created_at, default=None)
