"""
The description of an action specialised for the kinds a request names: the description
in general with what those kinds change written into a copy of it.

A specialisation is kept apart from the description in general, which it never changes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from krrood.entity_query_language.factories import an, entity, variable

from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.requested_kinds import RequestedKinds
from llm_reasoner.general_knowledge.description.slices import DescriptionSlice
from llm_reasoner.general_knowledge.description.specialisation_views import (
    SpecialisationSuffix,
    SpecialisationViews,
)
from llm_reasoner.general_knowledge.description.store import (
    DescriptionRecord,
    DescriptionStore,
    KeptDescription,
    SliceRecord,
)
from llm_reasoner.general_knowledge.description.views import DescriptionViews
from llm_reasoner.general_knowledge.exceptions import RoleNotOfAction


# %% where a specialisation comes from
@dataclass(kw_only=True)
class SpecialisationRecord(DescriptionRecord):
    """
    Where a kept specialisation comes from: what a description's record says, and the
    kinds it is specialised for.
    """

    requested_kinds: dict[str, str] = field(default_factory=dict)
    """
    The kind the request names for a role, by the name of the role's class.
    """

    def extended_by(self, *, written: SliceRecord) -> SpecialisationRecord:
        """
        Unlike :meth:`DescriptionRecord.extended_by`, the new record is of a
        specialisation for the same kinds.
        """
        return SpecialisationRecord(
            action_class_name=self.action_class_name,
            ontology_iri=self.ontology_iri,
            ontology_version=self.ontology_version,
            slices=[*self.slices, written],
            requested_kinds=dict(self.requested_kinds),
        )

    def general_slice_names(self) -> list[str]:
        """
        :return: The names of the slices of the description in general the
            specialisation was written into, in the order they were written.
        """
        return [
            written.slice_name
            for written in self.slices
            if not written.slice_name.endswith(SpecialisationSuffix.FOR_KINDS)
        ]


# %% specialising
@dataclass(kw_only=True)
class Specialisations:
    """
    Gives the description of an action specialised for the kinds a request names, asking
    a model only for what is not kept for those kinds.
    """

    knowledge: DescriptionKnowledge
    """
    Gives the description of the action in general, and the model that writes.
    """

    store: DescriptionStore
    """
    Where the specialisations are kept, apart from the descriptions in general.
    """

    general_views: tuple[DescriptionSlice, ...] = field(
        default_factory=lambda: DescriptionViews.every_view
    )
    """
    The views the description in general holds before it is specialised, whatever is
    read of it.

    A specialisation is kept for the views its general description held, so one that
    gains a view later is specialised anew.
    """

    def current_specialisation(
        self,
        *,
        action_class_name: str,
        kinds: RequestedKinds,
        views: Sequence[DescriptionSlice] = (),
    ) -> KeptDescription:
        """
        :param action_class_name: The name of the class of an executed action.
        :param kinds: The kinds a request names for what fills roles of the action.
        :param views: The views to read for those kinds, beside the frame.
        :return: The description of the action in general holding those views, with
            the frame of the narrower action and what the kinds change of each of
            :attr:`SpecialisationViews.narrowed_views` among them written into a
            copy of it. What is kept for those kinds is read; what is
            lacking a model writes, and each slice written is kept.
        :raises RoleNotOfAction: When a kind is named for a role the action lacks.
        """
        wanted = (DescriptionViews.frame, *self.general_views, *views)
        general = self.knowledge.current_description(
            action_class_name=action_class_name,
            description_slices=list({view.name: view for view in wanted}.values()),
        )
        roles = [
            type(specification.specifies_role).__name__
            for specification in general.stereotype.description.has_role_specification
        ]
        for role_name in kinds.kind_by_role:
            if role_name not in roles:
                raise RoleNotOfAction(
                    role_name=role_name,
                    action_class_name=action_class_name,
                    role_names=roles,
                )
        specialised = self._kept_or_started(general=general, kinds=kinds)
        narrowable = [view.name for view in SpecialisationViews.narrowed_views]
        changes = [
            SpecialisationViews.frame_for_kinds(kinds=kinds),
            *(
                SpecialisationViews.view_for_kinds(view=view, kinds=kinds)
                for view in views
                if view.name in narrowable
            ),
        ]
        for change in changes:
            if specialised.record.holds_slice(slice_name=change.name):
                continue
            written = self.knowledge.writer.write(
                stereotype=specialised.stereotype, description_slice=change
            )
            specialised = KeptDescription(
                record=specialised.record.extended_by(
                    written=SliceRecord.from_written_slice(
                        written=written, stereotype=specialised.stereotype
                    )
                ),
                stereotype=specialised.stereotype,
            )
            self.store.put(description=specialised)
        return specialised

    def _kept_or_started(
        self, *, general: KeptDescription, kinds: RequestedKinds
    ) -> KeptDescription:
        """
        :param general: The description of the action in general.
        :param kinds: The kinds a request names.
        :return: The newest specialisation kept for those kinds that was written into
            a description holding the views the general one holds now; where none is
            kept, the general description as a specialisation nothing is written
            into yet.
        """
        record = variable(SpecialisationRecord, domain=self.store.records())
        general_slices = [written.slice_name for written in general.record.slices]
        matching = [
            found
            for found in an(
                entity(record).where(
                    record.action_class_name == general.record.action_class_name,
                    record.ontology_version == general.record.ontology_version,
                )
            ).evaluate()
            if found.requested_kinds == dict(kinds.kind_by_role)
            and found.general_slice_names() == general_slices
        ]
        kept = max(matching, key=lambda found: found.created_at, default=None)
        if kept is not None:
            return self.store.get(record_id=kept.record_id)
        return KeptDescription(
            record=SpecialisationRecord(
                action_class_name=general.record.action_class_name,
                ontology_iri=general.record.ontology_iri,
                ontology_version=general.record.ontology_version,
                slices=list(general.record.slices),
                requested_kinds=dict(kinds.kind_by_role),
            ),
            stereotype=general.stereotype,
        )
