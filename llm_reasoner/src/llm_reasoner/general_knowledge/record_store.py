"""
Keeping what a language model wrote of a kind of action on disk: a graph in the
ontologies' terms beside the record of where it comes from, one directory each.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from uuid import uuid4

from krrood.adapters.json_serializer import DataclassJSONSerializer, from_json
from krrood.entity_query_language.factories import an, entity, variable
from rdflib import Graph

from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.ontology.files import OntologyFormat


# %% names
class StoredFile(StrEnum):
    """
    The files one stored hypothesis is made of.
    """

    RECORD = "record.json"
    """
    Where the hypothesis comes from.
    """

    HYPOTHESIS = "hypothesis.ttl"
    """
    The hypothesis, in the ontologies' terms.
    """


# %% records
@dataclass(kw_only=True)
class StoredRecord:
    """
    What every stored hypothesis records of itself: the action it is about and the
    version of the profile it was written for.
    """

    action_class_name: str
    """
    The name of the class of the executed action the hypothesis is about.
    """

    ontology_iri: str
    """
    The IRI of the ontology stating the profile of that action.
    """

    ontology_version: str | None
    """
    The version that ontology stated of itself when the hypothesis was written.
    """

    grade: EvidenceGrade = EvidenceGrade.GENERATED
    """
    How the hypothesis is backed.
    """

    record_id: str = field(default_factory=lambda: uuid4().hex)
    """
    The identifier of the record, and of the hypothesis it describes.
    """

    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    """
    When the hypothesis was accepted, as an ISO 8601 timestamp.
    """


# %% the store
@dataclass(kw_only=True)
class RecordStore:
    """
    Hypotheses on disk, one directory each, found by their records.

    .. note:: A store has a directory of its own: it reads every record in it as one
        of the hypotheses it keeps.
    """

    directory: Path
    """
    The directory holding one subdirectory per hypothesis.
    """

    def records(self) -> list[StoredRecord]:
        """
        :return: The record of every stored hypothesis, the oldest first.
        """
        if not self.directory.exists():
            return []
        return sorted(
            (
                self.record(record_id=location.name)
                for location in self.directory.iterdir()
                if (location / StoredFile.RECORD).exists()
            ),
            key=lambda record: record.created_at,
        )

    def latest_record(
        self, *, action_class_name: str, ontology_version: str | None
    ) -> StoredRecord | None:
        """
        :param action_class_name: The name of the class of an executed action.
        :param ontology_version: A version of the ontology stating its profile.
        :return: The record of the newest hypothesis about the action written for that
            version, ``None`` when none is stored.
        """
        record = variable(StoredRecord, domain=self.records())
        matching = list(
            an(
                entity(record).where(
                    record.action_class_name == action_class_name,
                    record.ontology_version == ontology_version,
                )
            ).evaluate()
        )
        return max(matching, key=lambda found: found.created_at, default=None)

    def record(self, *, record_id: str) -> StoredRecord:
        """
        :param record_id: The identifier of a stored hypothesis.
        :return: The record stored for it, of the class it was stored as.
        """
        return from_json(
            json.loads((self.directory / record_id / StoredFile.RECORD).read_text())
        )

    def keep(self, *, record: StoredRecord, graph: Graph) -> None:
        """
        Stores a hypothesis as a graph beside its record, in place of what is stored
        under the record's identifier.

        :param record: Where the hypothesis comes from.
        :param graph: The hypothesis, in the ontologies' terms.
        """
        location = self.directory / record.record_id
        location.mkdir(parents=True, exist_ok=True)
        (location / StoredFile.RECORD).write_text(
            json.dumps(DataclassJSONSerializer.to_json(instance=record), indent=2)
        )
        graph.serialize(
            destination=location / StoredFile.HYPOTHESIS, format=OntologyFormat.TURTLE
        )

    def kept_graph(self, *, record_id: str) -> Graph:
        """
        :param record_id: The identifier of a stored hypothesis.
        :return: The hypothesis as stored, in the ontologies' terms.
        """
        graph = Graph()
        graph.parse(
            self.directory / record_id / StoredFile.HYPOTHESIS,
            format=OntologyFormat.TURTLE,
        )
        return graph
