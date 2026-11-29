"""
Keeping the description of an action on disk: the stereotype with the slices written
into it, as a graph beside the record of which model wrote which slice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from krrood.entity_query_language.factories import an, entity, variable
from typing_extensions import TYPE_CHECKING

from llm_reasoner.general_knowledge.description.stereotype import (
    ActionStereotype,
    StereotypeIdentifier,
)
from llm_reasoner.general_knowledge.record_store import RecordStore, StoredRecord
from llm_reasoner.ontology.representation.rdf import (
    GraphReader,
    GraphWriter,
    HypothesisNamespace,
)
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary

if TYPE_CHECKING:
    from llm_reasoner.general_knowledge.description.slice_writer import WrittenSlice


# %% records
@dataclass(kw_only=True)
class SliceRecord:
    """
    Where one slice of a description comes from.
    """

    slice_name: str
    """
    The slice written.
    """

    client_identity: str
    """
    The model that wrote it.
    """

    repairs: int
    """
    How often the model's statement was refused before it was accepted.
    """

    written_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    """
    When the slice was accepted, as an ISO 8601 timestamp.
    """

    stated_names: list[str] = field(default_factory=list)
    """
    The names of the fragments the slice stated; empty for a slice recorded before the
    names were kept.
    """

    @classmethod
    def from_written_slice(
        cls, *, written: WrittenSlice, stereotype: ActionStereotype
    ) -> SliceRecord:
        """
        :param written: A slice as a model wrote it.
        :param stereotype: The stereotype the slice was written into.
        :return: Where the slice comes from, with the names the stereotype gives the
            fragments it stated.
        """
        return cls(
            slice_name=str(written.slice_name),
            client_identity=written.client_identity,
            repairs=written.repairs,
            stated_names=[
                stereotype.identifier(fragment=stated) for stated in written.fragments
            ],
        )


@dataclass(kw_only=True)
class DescriptionRecord(StoredRecord):
    """
    Where a kept description comes from: the action, the version of its profile, and the
    slices written into it.
    """

    slices: list[SliceRecord] = field(default_factory=list)
    """
    The slices written into the description, in the order they were written.
    """

    def extended_by(self, *, written: SliceRecord) -> DescriptionRecord:
        """
        :param written: Where a further slice comes from.
        :return: A new record of the same action and profile version, naming this
            record's slices and then the further one.
        """
        return DescriptionRecord(
            action_class_name=self.action_class_name,
            ontology_iri=self.ontology_iri,
            ontology_version=self.ontology_version,
            slices=[*self.slices, written],
        )

    def holds_slice(self, *, slice_name: str) -> bool:
        """
        :param slice_name: The name of a slice.
        :return: Whether the description holds that slice.
        """
        return any(written.slice_name == slice_name for written in self.slices)


@dataclass(kw_only=True)
class KeptDescription:
    """
    The description of an action with where it comes from.
    """

    record: DescriptionRecord
    """
    Where the description comes from.
    """

    stereotype: ActionStereotype
    """
    The description, with every slice the record names written into it.
    """


# %% the store
@dataclass(kw_only=True)
class DescriptionStore(RecordStore):
    """
    The descriptions of actions, on disk.
    """

    vocabulary: Vocabulary
    """
    The generated vocabulary a stored description is read back into.
    """

    def records_holding(
        self,
        *,
        action_class_name: str,
        ontology_version: str | None,
        slice_names: list[str],
    ) -> list[DescriptionRecord]:
        """
        :param action_class_name: The name of the class of an executed action.
        :param ontology_version: A version of the ontology stating its profile.
        :param slice_names: The names of slices, in the order they were written.
        :return: The records of the descriptions of the action written for that
            version that hold exactly those slices in that order.
        """
        record = variable(DescriptionRecord, domain=self.records())
        return [
            found
            for found in an(
                entity(record).where(
                    record.action_class_name == action_class_name,
                    record.ontology_version == ontology_version,
                )
            ).evaluate()
            if [written.slice_name for written in found.slices] == list(slice_names)
        ]

    def latest_record_holding(
        self,
        *,
        action_class_name: str,
        ontology_version: str | None,
        slice_names: list[str],
    ) -> DescriptionRecord | None:
        """
        :return: The newest of :meth:`records_holding`, ``None`` when none is stored.
        """
        return max(
            self.records_holding(
                action_class_name=action_class_name,
                ontology_version=ontology_version,
                slice_names=slice_names,
            ),
            key=lambda found: found.created_at,
            default=None,
        )

    def put(self, *, description: KeptDescription) -> None:
        """
        Stores a description with its record.

        :param description: The description to keep.
        """
        self.keep(
            record=description.record,
            graph=GraphWriter(
                namespace=self._namespace(record_id=description.record.record_id)
            ).write(hypothesis=description.stereotype.to_hypothesis()),
        )

    def get(self, *, record_id: str) -> KeptDescription:
        """
        :param record_id: The identifier of a stored description.
        :return: The description with its record, every fragment under the name it
            was stored by and the description itself first.
        """
        record = self.record(record_id=record_id)
        read = GraphReader(vocabulary=self.vocabulary).read(
            graph=self.kept_graph(record_id=record_id)
        )
        namespace = self._namespace(record_id=record_id)
        named = {
            iri.removeprefix(namespace): fragment
            for iri, fragment in read.by_iri().items()
        }
        description = named[StereotypeIdentifier.DESCRIPTION]
        return KeptDescription(
            record=record,
            stereotype=ActionStereotype(
                action_class_name=record.action_class_name,
                ontology_iri=record.ontology_iri,
                profile_version=record.ontology_version,
                description=description,
                fragments=[
                    description,
                    *(
                        fragment
                        for fragment in named.values()
                        if fragment is not description
                    ),
                ],
                identifiers={id(fragment): name for name, fragment in named.items()},
            ),
        )

    @staticmethod
    def _namespace(*, record_id: str) -> str:
        """
        :param record_id: The identifier of a stored description.
        :return: The namespace the fragments of that description are named in.
        """
        return f"{HypothesisNamespace.ROOT}{record_id}#"
