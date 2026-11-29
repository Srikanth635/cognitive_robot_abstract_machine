"""
Tests of reading the dependencies between an action's quantities: the predefined
queries, reusing a kept hypothesis, and the tools a model reads them by.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.general_knowledge.dependency_tools import (
    DependencyInputKey,
    DependencyResultKey,
    DependencyToolCatalogue,
    DependencyToolFile,
    ListDependentQuantities,
    ListIndependentQuantities,
    ListQuantityInputs,
)
from llm_reasoner.general_knowledge.exceptions import (
    ActionWithoutProfile,
    QuantityNotOfAction,
)
from llm_reasoner.general_knowledge.generation.dependencies import (
    DependencyJudge,
    QuantityDependencies,
    QuantityDependency,
)
from llm_reasoner.general_knowledge.generation.dependency_queries import (
    DependencyQueries,
)
from llm_reasoner.general_knowledge.generation.knowledge import DependencyKnowledge
from llm_reasoner.general_knowledge.generation.store import HypothesisStore
from llm_reasoner.general_knowledge.generation.writer import DependencyWriter
from llm_reasoner.general_knowledge.profiles import ActionProfile, ActionProfiles
from llm_reasoner.general_knowledge.subagent import (
    GeneralKnowledgeRuleName,
    GeneralKnowledgeSubAgent,
)
from llm_reasoner.general_knowledge.tools import (
    GeneralKnowledgeInputKey,
    GeneralKnowledgeToolCatalogue,
)
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
)
from llm_reasoner.tools import ToolErrorKey

from ..scripted_client import ScriptedToolClient
from .test_quantity_dependencies import stated, statement_turn


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def pouring(profiles: ActionProfiles) -> ActionProfile:
    return profiles.profile_of(action_class_name="PouringAction")


@pytest.fixture(scope="module")
def quantities(pouring: ActionProfile) -> list[ParameterDefinition]:
    """
    :return: The quantities of pouring, in the profile's order.
    """
    return [ParameterDefinition(quantity.iri) for quantity in pouring.quantities]


@pytest.fixture(scope="module")
def followed(
    quantities: list[ParameterDefinition],
) -> dict[ParameterDefinition, list[ParameterDefinition]]:
    """
    :return: A chain over the first four quantities: the first follows from the second
        and the third, the second from the third, the third from the fourth.
    """
    first, second, third, fourth = quantities[:4]
    return {first: [second, third], second: [third], third: [fourth]}


def knowledge_whose_model_states(
    *, profiles: ActionProfiles, directory, statements: list[dict]
) -> DependencyKnowledge:
    """
    :return: The dependency knowledge keeping its hypotheses in the directory, over a
        model that states the given statements in order.
    """
    client = ScriptedToolClient(
        turns=[statement_turn(statement=statement) for statement in statements]
    )
    return DependencyKnowledge(
        writer=DependencyWriter(profiles=profiles, client=client),
        store=HypothesisStore(directory=directory),
    )


@pytest.fixture
def knowledge(tmp_path, profiles, quantities, followed) -> DependencyKnowledge:
    """
    :return: The dependency knowledge over a model stating the chain once.
    """
    return knowledge_whose_model_states(
        profiles=profiles,
        directory=tmp_path,
        statements=[stated(quantities=quantities, followed=followed)],
    )


def names(quantities: list[ParameterDefinition]) -> list[str]:
    """
    :return: The names the quantities are written by.
    """
    return [DependencyJudge.written_name(quantity=quantity) for quantity in quantities]


# %% the queries
class TestDependencyQueries:
    """
    The predefined queries over the dependencies of one action.
    """

    @pytest.fixture
    def queries(self, pouring, followed) -> DependencyQueries:
        return DependencyQueries(
            dependencies=QuantityDependencies(
                ontology_iri=pouring.ontology_iri,
                dependencies=[
                    QuantityDependency(quantity=quantity, depends_on=other, reason="")
                    for quantity, others in followed.items()
                    for other in others
                ],
            )
        )

    def test_the_inputs_of_a_quantity_are_what_it_directly_follows_from(
        self, queries, quantities
    ):
        first, second, third = quantities[:3]

        found = queries.input_dependencies(quantity=first)

        assert {dependency.quantity for dependency in found} == {first}
        assert [dependency.depends_on for dependency in found] == [second, third]

    def test_the_outputs_of_a_quantity_are_what_directly_follows_from_it(
        self, queries, quantities
    ):
        first, second, third = quantities[:3]

        found = queries.output_dependencies(quantity=third)

        assert {dependency.depends_on for dependency in found} == {third}
        assert [dependency.quantity for dependency in found] == [first, second]

    def test_the_independent_quantities_follow_from_no_other(
        self, queries, quantities, followed
    ):
        found = queries.independent_quantities(quantities=quantities)

        assert found == [
            quantity for quantity in quantities if quantity not in followed
        ]

    def test_every_quantity_is_independent_when_nothing_is_stated(
        self, pouring, quantities
    ):
        queries = DependencyQueries(
            dependencies=QuantityDependencies(
                ontology_iri=pouring.ontology_iri, dependencies=[]
            )
        )

        assert queries.independent_quantities(quantities=quantities) == quantities

    def test_the_indirect_inputs_are_reached_only_through_others(
        self, queries, quantities
    ):
        first, _, third, fourth = quantities[:4]

        assert queries.indirect_inputs(quantity=first) == [fourth]
        assert queries.indirect_inputs(quantity=third) == []


# %% reusing what is kept
class TestDependencyKnowledge:
    """
    A model is asked once for an action and a version of its profile.
    """

    def test_the_first_asking_has_the_model_state_them_and_keeps_them(
        self, knowledge, pouring
    ):
        hypothesis = knowledge.current_hypothesis(
            action_class_name=pouring.action_class.local_name
        )

        assert knowledge.store.records() == [hypothesis.record]
        assert knowledge.writer.client.turns == []

    def test_a_second_asking_reads_what_is_kept(self, knowledge, pouring):
        action = pouring.action_class.local_name
        first = knowledge.current_hypothesis(action_class_name=action)

        second = knowledge.current_hypothesis(action_class_name=action)

        assert second.record == first.record
        assert {
            (dependency.quantity, dependency.depends_on)
            for dependency in second.dependencies.dependencies
        } == {
            (dependency.quantity, dependency.depends_on)
            for dependency in first.dependencies.dependencies
        }
        assert len(knowledge.writer.client.messages_seen) == 1

    def test_a_hypothesis_of_another_version_is_not_reused(
        self, tmp_path, profiles, pouring, quantities
    ):
        statement = stated(quantities=quantities, followed={})
        knowledge = knowledge_whose_model_states(
            profiles=profiles, directory=tmp_path, statements=[statement, statement]
        )
        action = pouring.action_class.local_name
        outdated = knowledge.current_hypothesis(action_class_name=action)
        knowledge.store.put(
            hypothesis=replace(
                outdated,
                record=replace(outdated.record, ontology_version="an older version"),
            )
        )

        current = knowledge.current_hypothesis(action_class_name=action)

        assert current.record.record_id != outdated.record.record_id
        assert current.record.ontology_version == pouring.version

    def test_the_newest_of_several_kept_is_read(self, tmp_path, pouring, knowledge):
        action = pouring.action_class.local_name
        first = knowledge.current_hypothesis(action_class_name=action)
        newer = replace(
            first,
            record=replace(first.record, record_id="newer", created_at="9999-01-01"),
        )
        knowledge.store.put(hypothesis=newer)

        latest = knowledge.store.latest_record(
            action_class_name=action, ontology_version=pouring.version
        )

        assert latest == newer.record

    def test_nothing_kept_gives_no_record(self, tmp_path, pouring):
        store = HypothesisStore(directory=tmp_path)

        assert (
            store.latest_record(
                action_class_name=pouring.action_class.local_name,
                ontology_version=pouring.version,
            )
            is None
        )


# %% the tools
class TestDependencyTools:
    """
    The tools a model reads dependencies by.
    """

    @staticmethod
    def graded(*, quantity_names: list[str]) -> list[dict]:
        """
        :return: The quantities as a tool states them without a reason.
        """
        return [
            {GradedValueKey.VALUE: name, GradedValueKey.GRADE: EvidenceGrade.GENERATED}
            for name in quantity_names
        ]

    def test_the_catalogue_holds_one_tool_per_definition_file(self, knowledge):
        tools = DependencyToolCatalogue(knowledge=knowledge).tools()

        assert [tool.definition_file for tool in tools] == list(DependencyToolFile)
        assert [tool.definition.name for tool in tools] == [
            definition_file.stem for definition_file in DependencyToolFile
        ]

    def test_the_inputs_of_a_quantity_are_graded_and_reasoned(
        self, knowledge, profiles, pouring, quantities
    ):
        first, second, third, fourth = names(quantities[:4])

        outcome = ListQuantityInputs(profiles=profiles, knowledge=knowledge).run(
            arguments={
                GeneralKnowledgeInputKey.ACTION: pouring.action_class.local_name,
                DependencyInputKey.QUANTITY: first,
            }
        )

        assert outcome.content == {
            DependencyResultKey.QUANTITY: first,
            DependencyResultKey.INPUTS: [
                {**entry, DependencyResultKey.REASON: f"why {first}"}
                for entry in self.graded(quantity_names=[second, third])
            ],
            DependencyResultKey.INDIRECT_INPUTS: self.graded(quantity_names=[fourth]),
            DependencyResultKey.STATED_BY: knowledge.writer.client.identity,
        }

    def test_the_dependents_of_a_quantity_carry_their_own_reasons(
        self, knowledge, profiles, pouring, quantities
    ):
        first, second, third = names(quantities[:3])

        outcome = ListDependentQuantities(profiles=profiles, knowledge=knowledge).run(
            arguments={
                GeneralKnowledgeInputKey.ACTION: pouring.action_class.local_name,
                DependencyInputKey.QUANTITY: third,
            }
        )

        assert outcome.content[DependencyResultKey.DEPENDENTS] == [
            {
                GradedValueKey.VALUE: name,
                GradedValueKey.GRADE: EvidenceGrade.GENERATED,
                DependencyResultKey.REASON: f"why {name}",
            }
            for name in (first, second)
        ]

    def test_the_independent_quantities_are_listed(
        self, knowledge, profiles, pouring, quantities, followed
    ):
        outcome = ListIndependentQuantities(profiles=profiles, knowledge=knowledge).run(
            arguments={GeneralKnowledgeInputKey.ACTION: pouring.action_class.local_name}
        )

        assert outcome.content == {
            DependencyResultKey.INDEPENDENT_QUANTITIES: self.graded(
                quantity_names=names(
                    [quantity for quantity in quantities if quantity not in followed]
                )
            ),
            DependencyResultKey.STATED_BY: knowledge.writer.client.identity,
        }

    def test_several_calls_ask_the_model_once(
        self, knowledge, profiles, pouring, quantities
    ):
        arguments = {
            GeneralKnowledgeInputKey.ACTION: pouring.action_class.local_name,
            DependencyInputKey.QUANTITY: names(quantities[:1])[0],
        }

        for tool in DependencyToolCatalogue(knowledge=knowledge).tools():
            assert not tool.run(arguments=arguments).is_error

        assert len(knowledge.writer.client.messages_seen) == 1

    def test_a_quantity_the_action_does_not_declare_is_an_error_asking_no_model(
        self, knowledge, profiles, pouring
    ):
        outcome = ListQuantityInputs(profiles=profiles, knowledge=knowledge).run(
            arguments={
                GeneralKnowledgeInputKey.ACTION: pouring.action_class.local_name,
                DependencyInputKey.QUANTITY: "NoSuchQuantity",
            }
        )

        assert outcome.is_error
        assert outcome.content[ToolErrorKey.ERROR] == QuantityNotOfAction.__name__
        assert knowledge.writer.client.messages_seen == []

    def test_an_action_without_a_profile_is_an_error_asking_no_model(
        self, knowledge, profiles
    ):
        outcome = ListIndependentQuantities(profiles=profiles, knowledge=knowledge).run(
            arguments={GeneralKnowledgeInputKey.ACTION: "NoSuchAction"}
        )

        assert outcome.is_error
        assert outcome.content[ToolErrorKey.ERROR] == ActionWithoutProfile.__name__
        assert knowledge.writer.client.messages_seen == []

    def test_an_action_without_quantities_asks_no_model(self, knowledge, profiles):
        without_quantities = next(
            name
            for name in sorted(profiles.ontology_iris_by_action_class_name)
            if not profiles.profile_of(action_class_name=name).quantities
        )

        outcome = ListIndependentQuantities(profiles=profiles, knowledge=knowledge).run(
            arguments={GeneralKnowledgeInputKey.ACTION: without_quantities}
        )

        assert outcome.content == {
            DependencyResultKey.INDEPENDENT_QUANTITIES: [],
            DependencyResultKey.STATED_BY: None,
        }
        assert knowledge.writer.client.messages_seen == []


# %% the sub-agent
class TestSubAgentReadingDependencies:
    """
    The general knowledge's sub-agent with and without the dependencies.
    """

    def test_given_the_knowledge_it_also_has_the_tools_reading_it(
        self, knowledge, profiles
    ):
        subagent = GeneralKnowledgeSubAgent(
            profiles=profiles,
            client=ScriptedToolClient(),
            dependency_knowledge=knowledge,
        )

        assert [tool.definition.name for tool in subagent.tools] == [
            tool.definition.name
            for tool in (
                *GeneralKnowledgeToolCatalogue(profiles=profiles).tools(),
                *DependencyToolCatalogue(knowledge=knowledge).tools(),
            )
        ]

    def test_without_the_knowledge_it_has_only_the_lookups(self, profiles):
        subagent = GeneralKnowledgeSubAgent(
            profiles=profiles, client=ScriptedToolClient()
        )

        assert [tool.definition.name for tool in subagent.tools] == [
            tool.definition.name
            for tool in GeneralKnowledgeToolCatalogue(profiles=profiles).tools()
        ]

    def test_it_is_told_to_tell_a_hypothesis_apart(self, profiles):
        subagent = GeneralKnowledgeSubAgent(
            profiles=profiles, client=ScriptedToolClient()
        )

        (rule,) = [
            rule
            for rule in subagent.rules()
            if rule.name == GeneralKnowledgeRuleName.HYPOTHESES
        ]
        assert EvidenceGrade.GENERATED in rule.text
