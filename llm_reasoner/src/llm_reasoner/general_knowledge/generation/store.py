"""
Keeping what a language model wrote of a kind of action: each slice as a hypothesis on
disk, in the ontologies' terms, beside the record of where it comes from.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.general_knowledge.generation.dependencies import (
    QuantityDependencies,
)
from llm_reasoner.general_knowledge.record_store import RecordStore, StoredRecord


# %% hypotheses
@dataclass(kw_only=True)
class HypothesisRecord(StoredRecord):
    """
    Where one hypothesis a model stated in one asking comes from.
    """

    client_identity: str
    """
    The model that wrote the hypothesis.
    """

    repairs: int
    """
    How often the model's statement was refused before it was accepted.
    """


@dataclass(kw_only=True)
class GeneratedDependencies:
    """
    The dependencies between an action's quantities as a model stated them: a
    hypothesis, with where it comes from.
    """

    record: HypothesisRecord
    """
    Where the hypothesis comes from.
    """

    dependencies: QuantityDependencies
    """
    The dependencies stated.
    """


# %% the store
@dataclass(kw_only=True)
class HypothesisStore(RecordStore):
    """
    The dependencies models stated, on disk.
    """

    def put(self, *, hypothesis: GeneratedDependencies) -> None:
        """
        Stores a hypothesis with its record.

        :param hypothesis: The hypothesis to keep.
        """
        self.keep(record=hypothesis.record, graph=hypothesis.dependencies.to_graph())

    def get(self, *, record_id: str) -> GeneratedDependencies:
        """
        :param record_id: The identifier of a stored hypothesis.
        :return: The hypothesis with its record, as stored.
        """
        record = self.record(record_id=record_id)
        return GeneratedDependencies(
            record=record,
            dependencies=QuantityDependencies.from_graph(
                graph=self.kept_graph(record_id=record_id),
                ontology_iri=record.ontology_iri,
            ),
        )
