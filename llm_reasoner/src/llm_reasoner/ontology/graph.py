"""
An ontology read into one graph together with every ontology it imports, as stated, with
nothing inferred.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from rdflib import OWL, Graph

from llm_reasoner.ontology.files import OntologyFormat, OntologyRegistry


# %% the graph
@dataclass(frozen=True, kw_only=True)
class OntologyGraph:
    """
    What an ontology and the ontologies it imports, directly or through others, state.
    """

    graph: Graph
    """
    Every statement of the ontologies read.
    """

    ontology_iris: list[str]
    """
    The IRIs of the ontologies read: the one asked for first, then those it imports, in
    the order they were reached, each once.
    """

    version: str
    """
    A digest of the files read, which changes whenever one of them does.
    """

    @classmethod
    def from_ontology(
        cls, *, registry: OntologyRegistry, ontology_iri: str
    ) -> OntologyGraph:
        """
        :param registry: Names the file of every ontology.
        :param ontology_iri: The IRI of the ontology to read.
        :return: The ontology with everything it imports, each file read once.
        :raises OntologyNotRegistered: When the ontology, or one it imports, has no
            registered file.
        """
        graph = Graph()
        digest = hashlib.sha256()
        ontology_iris = [ontology_iri]
        for reached in ontology_iris:
            path = registry.path_of(ontology_iri=reached)
            content = path.read_bytes()
            digest.update(reached.encode())
            digest.update(content)
            stated = Graph()
            stated.parse(data=content, format=OntologyFormat.from_path(path=path))
            graph += stated
            ontology_iris.extend(
                imported
                for imported in sorted(
                    str(found) for found in stated.objects(None, OWL.imports)
                )
                if imported not in ontology_iris
            )
        return cls(graph=graph, ontology_iris=ontology_iris, version=digest.hexdigest())
