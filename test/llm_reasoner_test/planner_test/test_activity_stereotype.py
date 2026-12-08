"""
The stereotype of an activity: the description an activity's views are written into,
started from nothing but the activity's name.
"""

from __future__ import annotations

import pytest

from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.stereotype import StereotypeIdentifier
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.ontology.files import OntologyRegistry, ShippedOntology
from llm_reasoner.ontology.representation.rdf import (
    GraphReader,
    GraphWriter,
    HypothesisNamespace,
)
from llm_reasoner.ontology.vocabulary.generated.compositions.composite_actions import (
    ActivityDescription,
)
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary
from llm_reasoner.planner.activity import ActivityStereotype


# %% fixtures
@pytest.fixture(scope="module")
def vocabulary() -> Vocabulary:
    """
    :return: The generated vocabulary of the shipped ontologies.
    """
    return ActionProfiles(
        registry=OntologyRegistry.from_shipped_files()
    ).queries.vocabulary


@pytest.fixture
def activity() -> str:
    """
    :return: An activity in the caller's words.
    """
    return "set a table for two"


@pytest.fixture
def stereotype(activity: str, vocabulary: Vocabulary) -> ActivityStereotype:
    """
    :return: The stereotype of the activity as it is started.
    """
    return ActivityStereotype.from_activity(activity=activity, vocabulary=vocabulary)


# %% what a started stereotype holds
def test_a_started_stereotype_holds_only_the_description_of_its_activity(
    stereotype: ActivityStereotype, activity: str
) -> None:
    assert stereotype.fragments == [stereotype.description]
    assert type(stereotype.description) is ActivityDescription
    assert (stereotype.activity, stereotype.description.label) == (activity, activity)


def test_the_description_is_referred_to_as_the_description(
    stereotype: ActivityStereotype,
) -> None:
    assert (
        stereotype.identifier(fragment=stereotype.description)
        == StereotypeIdentifier.DESCRIPTION
    )


def test_a_started_stereotype_is_stated_in_the_ontology_declaring_activities(
    stereotype: ActivityStereotype,
) -> None:
    assert stereotype.ontology_iri == ShippedOntology.COMPOSITE_ACTIONS
    assert ActivityDescription.term.iri.startswith(ShippedOntology.COMPOSITE_ACTIONS)


# %% checked and written like any stereotype
def test_a_started_stereotype_breaks_no_rule_of_the_ontologies(
    stereotype: ActivityStereotype, vocabulary: Vocabulary
) -> None:
    suite = StereotypeSuite.from_vocabulary(vocabulary=vocabulary)

    assert suite.assess(stereotype=stereotype).faults == []


def test_a_started_stereotype_written_as_a_graph_is_read_back(
    stereotype: ActivityStereotype, vocabulary: Vocabulary, activity: str
) -> None:
    graph = GraphWriter(namespace=HypothesisNamespace.ROOT).write(
        hypothesis=stereotype.to_hypothesis()
    )

    read = GraphReader(vocabulary=vocabulary).read(graph=graph)

    assert [type(fragment) for fragment in read.fragments] == [ActivityDescription]
    assert read.root(root_type=ActivityDescription).label == activity
