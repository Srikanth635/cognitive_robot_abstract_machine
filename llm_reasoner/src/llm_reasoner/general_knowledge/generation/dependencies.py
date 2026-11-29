"""
The dependencies between the named quantities of a kind of action: which quantity's
value follows from which others, as a language model states it and as it is checked.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from rdflib import RDF, RDFS, BNode, Graph, Literal, URIRef
from typing_extensions import Any

from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
)
from llm_reasoner.ontology.vocabulary.terms import TermName
from llm_reasoner.rejection import Rejection
from llm_reasoner.tools import ToolErrorKey


# %% names
class DependencyTerm(StrEnum):
    """
    The terms of the ontologies a dependency is written with, each by its IRI.
    """

    DEPENDS_ON_PARAMETER = (
        "http://aicor.knowledge/ontologies/action-description-core.owl"
        "#dependsOnParameter"
    )
    """
    The value of one quantity follows from the value of another.
    """


class StatedDependencyKey(StrEnum):
    """
    The keys of what a model states of the dependencies of quantities.
    """

    QUANTITIES = "quantities"
    """
    One entry for every quantity asked about.
    """

    QUANTITY = "quantity"
    """
    The name of the quantity an entry is about.
    """

    DEPENDS_ON = "depends_on"
    """
    The names of the quantities the quantity's value directly follows from.
    """

    REASON = "reason"
    """
    Why the quantity follows from those quantities, or from none.
    """


# %% dependencies
@dataclass(frozen=True, kw_only=True)
class QuantityDependency:
    """
    The value of one quantity follows from the value of another.
    """

    quantity: ParameterDefinition
    """
    The quantity whose value follows.
    """

    depends_on: ParameterDefinition
    """
    The quantity it follows from.
    """

    reason: str
    """
    Why it follows, in the words of whoever stated the dependency.
    """


@dataclass(frozen=True, kw_only=True)
class QuantityDependencies:
    """
    The dependencies between the quantities one ontology declares. A quantity of that
    ontology no dependency names as following from another follows from none.
    """

    ontology_iri: str
    """
    The IRI of the ontology declaring the quantities.
    """

    dependencies: list[QuantityDependency]
    """
    The dependencies, in the order they were stated.
    """

    def to_graph(self) -> Graph:
        """
        :return: The dependencies in the ontologies' terms: each as a statement between
            the two quantities, and once more as a described statement with its reason.
        """
        graph = Graph()
        depends_on = URIRef(DependencyTerm.DEPENDS_ON_PARAMETER)
        for dependency in self.dependencies:
            quantity = URIRef(dependency.quantity.value)
            followed = URIRef(dependency.depends_on.value)
            described = BNode()
            graph.add((quantity, depends_on, followed))
            graph.add((described, RDF.type, RDF.Statement))
            graph.add((described, RDF.subject, quantity))
            graph.add((described, RDF.predicate, depends_on))
            graph.add((described, RDF.object, followed))
            graph.add((described, RDFS.comment, Literal(dependency.reason)))
        return graph

    @classmethod
    def from_graph(cls, *, graph: Graph, ontology_iri: str) -> QuantityDependencies:
        """
        :param graph: Dependencies as :meth:`to_graph` writes them.
        :param ontology_iri: The IRI of the ontology declaring the quantities.
        :return: The dependencies the graph states, in the order of the quantities'
            IRIs.
        """
        dependencies = [
            QuantityDependency(
                quantity=ParameterDefinition(str(graph.value(described, RDF.subject))),
                depends_on=ParameterDefinition(str(graph.value(described, RDF.object))),
                reason=str(graph.value(described, RDFS.comment)),
            )
            for described in graph.subjects(
                RDF.predicate, URIRef(DependencyTerm.DEPENDS_ON_PARAMETER)
            )
        ]
        return cls(
            ontology_iri=ontology_iri,
            dependencies=sorted(
                dependencies,
                key=lambda dependency: (
                    dependency.quantity.value,
                    dependency.depends_on.value,
                ),
            ),
        )


# %% refused statements
@dataclass(frozen=True, kw_only=True)
class QuantityNotDeclared(Rejection):
    """
    A name was stated that names none of the quantities asked about.
    """

    name: str
    """
    The name stated.
    """


@dataclass(frozen=True, kw_only=True)
class QuantitiesLeftOut(Rejection):
    """
    Quantities asked about have no entry.
    """

    names: list[str]
    """
    The names of the quantities without an entry.
    """


@dataclass(frozen=True, kw_only=True)
class QuantityStatedTwice(Rejection):
    """
    A quantity has more than one entry.
    """

    name: str
    """
    The name of the quantity.
    """


@dataclass(frozen=True, kw_only=True)
class QuantityDependsOnItself(Rejection):
    """
    A quantity is stated to follow from itself.
    """

    name: str
    """
    The name of the quantity.
    """


@dataclass(frozen=True, kw_only=True)
class DependenciesFormCircle(Rejection):
    """
    The stated dependencies lead from a quantity back to itself, so none of the
    quantities on the way could be worked out first.
    """

    names: list[str]
    """
    The names of the quantities on the circle, each following from the next and the
    last from the first.
    """


@dataclass(frozen=True, kw_only=True)
class DependenciesRefused(Rejection):
    """
    What a model stated of the dependencies of quantities is refused.
    """

    problems: list[Rejection]
    """
    Everything wrong with what was stated.
    """

    def details(self) -> dict[str, Any]:
        """
        Unlike :meth:`Rejection.details`, names each problem by its kind.
        """
        return {
            ToolErrorKey.PROBLEMS: [
                {type(problem).__name__: problem.details()} for problem in self.problems
            ]
        }


# %% judging what a model states
@dataclass(frozen=True, kw_only=True)
class DependencyJudge:
    """
    Reads what a model states of the dependencies between the quantities of one
    ontology, and refuses what does not hold together.
    """

    ontology_iri: str
    """
    The IRI of the ontology declaring the quantities.
    """

    quantities: list[ParameterDefinition]
    """
    The quantities asked about.
    """

    @staticmethod
    def written_name(*, quantity: ParameterDefinition) -> str:
        """
        :param quantity: A quantity.
        :return: The name the quantity is written by to and by a model.
        """
        return TermName(iri=quantity.value).local_name

    def judge(
        self, *, stated: Mapping[str, Any]
    ) -> QuantityDependencies | DependenciesRefused:
        """
        :param stated: What a model stated, of the shape its tool's schema gives.
        :return: The dependencies stated, or everything wrong with them: a name that
            names no quantity, a quantity without an entry or with two, a quantity
            following from itself, and dependencies forming a circle.
        """
        entries = stated[StatedDependencyKey.QUANTITIES]
        problems = [
            *self._naming_problems(entries=entries),
            *self._coverage_problems(entries=entries),
        ]
        if problems:
            return DependenciesRefused(problems=problems)
        by_name = {
            self.written_name(quantity=quantity): quantity
            for quantity in self.quantities
        }
        dependencies = QuantityDependencies(
            ontology_iri=self.ontology_iri,
            dependencies=[
                QuantityDependency(
                    quantity=by_name[entry[StatedDependencyKey.QUANTITY]],
                    depends_on=by_name[followed],
                    reason=entry[StatedDependencyKey.REASON],
                )
                for entry in entries
                for followed in dict.fromkeys(entry[StatedDependencyKey.DEPENDS_ON])
            ],
        )
        problems = self._structure_problems(dependencies=dependencies)
        return DependenciesRefused(problems=problems) if problems else dependencies

    def _naming_problems(self, *, entries: list[Mapping[str, Any]]) -> list[Rejection]:
        """
        :param entries: The entries a model stated.
        :return: A problem for every name stated that names no quantity asked about,
            each name once.
        """
        declared = {
            self.written_name(quantity=quantity) for quantity in self.quantities
        }
        stated = [
            name
            for entry in entries
            for name in (
                entry[StatedDependencyKey.QUANTITY],
                *entry[StatedDependencyKey.DEPENDS_ON],
            )
        ]
        return [
            QuantityNotDeclared(name=name)
            for name in dict.fromkeys(stated)
            if name not in declared
        ]

    def _coverage_problems(
        self, *, entries: list[Mapping[str, Any]]
    ) -> list[Rejection]:
        """
        :param entries: The entries a model stated.
        :return: A problem for every quantity with two entries, and one naming the
            quantities without an entry.
        """
        counts = Counter(entry[StatedDependencyKey.QUANTITY] for entry in entries)
        problems: list[Rejection] = [
            QuantityStatedTwice(name=name)
            for name, count in counts.items()
            if count > 1
        ]
        left_out = [
            name
            for name in (
                self.written_name(quantity=quantity) for quantity in self.quantities
            )
            if name not in counts
        ]
        if left_out:
            problems.append(QuantitiesLeftOut(names=left_out))
        return problems

    def _structure_problems(
        self, *, dependencies: QuantityDependencies
    ) -> list[Rejection]:
        """
        :param dependencies: Dependencies between quantities asked about.
        :return: A problem for every quantity following from itself, and one for the
            first circle the other dependencies form.
        """
        problems: list[Rejection] = [
            QuantityDependsOnItself(
                name=self.written_name(quantity=dependency.quantity)
            )
            for dependency in dependencies.dependencies
            if dependency.quantity is dependency.depends_on
        ]
        followed: dict[ParameterDefinition, list[ParameterDefinition]] = {}
        for dependency in dependencies.dependencies:
            if dependency.quantity is not dependency.depends_on:
                followed.setdefault(dependency.quantity, []).append(
                    dependency.depends_on
                )
        circle = self._first_circle(followed=followed)
        if circle:
            problems.append(
                DependenciesFormCircle(
                    names=[self.written_name(quantity=quantity) for quantity in circle]
                )
            )
        return problems

    @staticmethod
    def _first_circle(
        *, followed: Mapping[ParameterDefinition, list[ParameterDefinition]]
    ) -> list[ParameterDefinition]:
        """
        :param followed: The quantities each quantity follows from.
        :return: The quantities of the first circle found, each following from the
            next and the last from the first; none when there is no circle.
        """
        settled: set[ParameterDefinition] = set()
        for start in followed:
            path: list[ParameterDefinition] = [start]
            pending = [iter(followed[start])]
            while pending:
                following = next(pending[-1], None)
                if following is None:
                    settled.add(path.pop())
                    pending.pop()
                elif following in path:
                    return path[path.index(following) :]
                elif following not in settled:
                    path.append(following)
                    pending.append(iter(followed.get(following, [])))
        return []
