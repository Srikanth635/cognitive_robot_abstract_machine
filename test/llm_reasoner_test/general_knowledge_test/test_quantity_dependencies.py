"""
Tests of having a model state the dependencies between an action's quantities: reading
and checking what it states, sending a refused statement back, and keeping an accepted
one as a hypothesis.
"""

from __future__ import annotations

import os

import pytest
from rdflib import URIRef

from llm_reasoner.agent import AnswerNotGiven
from llm_reasoner.clients.anthropic_client import AnthropicClient
from llm_reasoner.clients.conversation import ModelTurn, ToolResults, UserMessage
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.exceptions import AnswerRepairsExhausted
from llm_reasoner.general_knowledge.exceptions import ActionWithoutProfile
from llm_reasoner.general_knowledge.generation.dependencies import (
    DependenciesFormCircle,
    DependenciesRefused,
    DependencyJudge,
    DependencyTerm,
    QuantitiesLeftOut,
    QuantityDependencies,
    QuantityDependency,
    QuantityDependsOnItself,
    QuantityNotDeclared,
    QuantityStatedTwice,
    StatedDependencyKey,
)
from llm_reasoner.general_knowledge.generation.store import (
    GeneratedDependencies,
    HypothesisRecord,
    HypothesisStore,
)
from llm_reasoner.general_knowledge.generation.writer import (
    DependencyWriter,
    DependencyWriterFile,
)
from llm_reasoner.general_knowledge.statement_dialogue import StatementNotRead
from llm_reasoner.general_knowledge.profiles import ActionProfile, ActionProfiles
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
)
from llm_reasoner.tools import ToolDefinition, ToolErrorKey, ToolRequest

from ..scripted_client import ScriptedToolClient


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
    :return: The quantities of pouring, as the writer asks about them.
    """
    return [ParameterDefinition(quantity.iri) for quantity in pouring.quantities]


@pytest.fixture(scope="module")
def judge(
    pouring: ActionProfile, quantities: list[ParameterDefinition]
) -> DependencyJudge:
    return DependencyJudge(ontology_iri=pouring.ontology_iri, quantities=quantities)


def stated(
    *,
    quantities: list[ParameterDefinition],
    followed: dict[ParameterDefinition, list[ParameterDefinition]],
) -> dict:
    """
    :return: A statement with an entry for every quantity, each following from the
        quantities given for it and otherwise from none.
    """
    name = DependencyJudge.written_name
    return {
        StatedDependencyKey.QUANTITIES: [
            {
                StatedDependencyKey.QUANTITY: name(quantity=quantity),
                StatedDependencyKey.DEPENDS_ON: [
                    name(quantity=other) for other in followed.get(quantity, [])
                ],
                StatedDependencyKey.REASON: f"why {name(quantity=quantity)}",
            }
            for quantity in quantities
        ]
    }


def statement_turn(*, statement: dict) -> ModelTurn:
    """
    :return: A turn of a model stating dependencies by its tool.
    """
    tool = ToolDefinition.from_file(path=DependencyWriterFile.STATE_DEPENDENCIES)
    return ModelTurn(
        tool_requests=[
            ToolRequest(call_id="call", tool_name=tool.name, arguments=statement)
        ]
    )


# %% judging a statement
class TestDependencyJudge:
    """
    Reading what a model states and refusing what does not hold together.
    """

    def test_a_statement_that_holds_together_gives_its_dependencies(
        self, judge, quantities, pouring
    ):
        tilt, capacity, fill = quantities[:3]

        judged = judge.judge(
            stated=stated(quantities=quantities, followed={tilt: [capacity, fill]})
        )

        reason = f"why {DependencyJudge.written_name(quantity=tilt)}"
        assert judged == QuantityDependencies(
            ontology_iri=pouring.ontology_iri,
            dependencies=[
                QuantityDependency(quantity=tilt, depends_on=capacity, reason=reason),
                QuantityDependency(quantity=tilt, depends_on=fill, reason=reason),
            ],
        )

    def test_a_quantity_named_twice_among_what_another_follows_from_counts_once(
        self, judge, quantities
    ):
        first, second = quantities[:2]

        judged = judge.judge(
            stated=stated(quantities=quantities, followed={first: [second, second]})
        )

        assert [dependency.depends_on for dependency in judged.dependencies] == [second]

    def test_a_name_naming_no_quantity_is_refused(self, judge, quantities):
        statement = stated(quantities=quantities, followed={})
        statement[StatedDependencyKey.QUANTITIES][0][StatedDependencyKey.DEPENDS_ON] = [
            "NoSuchQuantity"
        ]

        judged = judge.judge(stated=statement)

        assert judged == DependenciesRefused(
            problems=[QuantityNotDeclared(name="NoSuchQuantity")]
        )

    def test_quantities_without_an_entry_are_refused_together(self, judge, quantities):
        name = DependencyJudge.written_name

        judged = judge.judge(stated=stated(quantities=quantities[2:], followed={}))

        assert judged == DependenciesRefused(
            problems=[
                QuantitiesLeftOut(
                    names=[name(quantity=quantity) for quantity in quantities[:2]]
                )
            ]
        )

    def test_a_quantity_with_two_entries_is_refused(self, judge, quantities):
        judged = judge.judge(
            stated=stated(quantities=[*quantities, quantities[0]], followed={})
        )

        assert judged == DependenciesRefused(
            problems=[
                QuantityStatedTwice(
                    name=DependencyJudge.written_name(quantity=quantities[0])
                )
            ]
        )

    def test_a_quantity_following_from_itself_is_refused(self, judge, quantities):
        first = quantities[0]

        judged = judge.judge(
            stated=stated(quantities=quantities, followed={first: [first]})
        )

        assert judged == DependenciesRefused(
            problems=[
                QuantityDependsOnItself(
                    name=DependencyJudge.written_name(quantity=first)
                )
            ]
        )

    def test_dependencies_leading_back_to_their_start_are_refused(
        self, judge, quantities
    ):
        first, second, third, fourth = quantities[:4]
        name = DependencyJudge.written_name

        judged = judge.judge(
            stated=stated(
                quantities=quantities,
                followed={
                    fourth: [first],
                    first: [second],
                    second: [third],
                    third: [first],
                },
            )
        )

        (problem,) = judged.problems
        assert isinstance(problem, DependenciesFormCircle)
        assert set(problem.names) == {
            name(quantity=quantity) for quantity in (first, second, third)
        }

    def test_a_chain_without_a_circle_is_accepted(self, judge, quantities):
        first, second, third = quantities[:3]

        judged = judge.judge(
            stated=stated(
                quantities=quantities,
                followed={first: [second, third], second: [third]},
            )
        )

        assert isinstance(judged, QuantityDependencies)
        assert len(judged.dependencies) == 3

    def test_a_refusal_names_each_problem_by_its_kind(self):
        refused = DependenciesRefused(
            problems=[QuantityNotDeclared(name="NoSuchQuantity")]
        )

        assert refused.details() == {
            ToolErrorKey.PROBLEMS: [
                {QuantityNotDeclared.__name__: {"name": "NoSuchQuantity"}}
            ]
        }


# %% dependencies as a graph
class TestDependenciesAsGraph:
    """
    Dependencies written in the ontologies' terms and read back.
    """

    def test_each_dependency_is_a_statement_between_the_two_quantities(
        self, pouring, quantities
    ):
        first, second = quantities[:2]
        dependencies = QuantityDependencies(
            ontology_iri=pouring.ontology_iri,
            dependencies=[
                QuantityDependency(quantity=first, depends_on=second, reason="why")
            ],
        )

        graph = dependencies.to_graph()

        assert (
            URIRef(first.value),
            URIRef(DependencyTerm.DEPENDS_ON_PARAMETER),
            URIRef(second.value),
        ) in graph

    def test_dependencies_read_back_as_they_were_written(self, pouring, quantities):
        first, second, third = sorted(
            quantities[:3], key=lambda quantity: quantity.value
        )
        dependencies = QuantityDependencies(
            ontology_iri=pouring.ontology_iri,
            dependencies=[
                QuantityDependency(quantity=first, depends_on=second, reason="one"),
                QuantityDependency(quantity=first, depends_on=third, reason="two"),
                QuantityDependency(quantity=second, depends_on=third, reason="three"),
            ],
        )

        read = QuantityDependencies.from_graph(
            graph=dependencies.to_graph(), ontology_iri=pouring.ontology_iri
        )

        assert read == dependencies


# %% the writer
class TestDependencyWriter:
    """
    A model asked for the dependencies between an action's quantities.
    """

    def test_the_model_is_told_the_action_and_every_quantity(
        self, profiles, pouring, quantities
    ):
        client = ScriptedToolClient(
            turns=[statement_turn(statement=stated(quantities=quantities, followed={}))]
        )

        DependencyWriter(profiles=profiles, client=client).write(
            action_class_name=pouring.action_class.local_name
        )

        (asked,) = client.messages_seen[0]
        assert isinstance(asked, UserMessage)
        assert pouring.action_class.local_name in asked.text
        assert all(quantity.local_name in asked.text for quantity in pouring.quantities)
        assert all(quantity.definition in asked.text for quantity in pouring.quantities)
        assert client.tools_offered[0] == [
            ToolDefinition.from_file(path=DependencyWriterFile.STATE_DEPENDENCIES)
        ]

    def test_an_accepted_statement_is_a_generated_hypothesis_of_the_profile(
        self, profiles, pouring, quantities, judge
    ):
        statement = stated(
            quantities=quantities, followed={quantities[0]: [quantities[1]]}
        )
        client = ScriptedToolClient(turns=[statement_turn(statement=statement)])

        written = DependencyWriter(profiles=profiles, client=client).write(
            action_class_name=pouring.action_class.local_name
        )

        assert written.dependencies == judge.judge(stated=statement)
        assert written.record.action_class_name == pouring.action_class.local_name
        assert written.record.ontology_iri == pouring.ontology_iri
        assert written.record.ontology_version == pouring.version
        assert written.record.client_identity == client.identity
        assert written.record.grade is EvidenceGrade.GENERATED
        assert written.record.repairs == 0

    def test_a_refused_statement_is_sent_back_with_its_problems(
        self, profiles, pouring, quantities, judge
    ):
        left_out = stated(quantities=quantities[1:], followed={})
        complete = stated(quantities=quantities, followed={})
        client = ScriptedToolClient(
            turns=[
                statement_turn(statement=left_out),
                statement_turn(statement=complete),
            ]
        )

        written = DependencyWriter(profiles=profiles, client=client).write(
            action_class_name=pouring.action_class.local_name
        )

        told = client.messages_seen[1][-1]
        assert isinstance(told, ToolResults)
        assert told.calls[0].outcome.is_error
        assert told.calls[0].outcome.content == {
            ToolErrorKey.ERROR: DependenciesRefused.__name__,
            **judge.judge(stated=left_out).details(),
        }
        assert written.record.repairs == 1

    def test_a_statement_breaking_the_schema_is_sent_back(
        self, profiles, pouring, quantities
    ):
        client = ScriptedToolClient(
            turns=[
                statement_turn(statement={}),
                statement_turn(statement=stated(quantities=quantities, followed={})),
            ]
        )

        written = DependencyWriter(profiles=profiles, client=client).write(
            action_class_name=pouring.action_class.local_name
        )

        assert client.messages_seen[1][-1].calls[0].outcome.is_error
        assert written.record.repairs == 1

    def test_a_turn_stating_nothing_is_sent_back(self, profiles, pouring, quantities):
        client = ScriptedToolClient(
            turns=[
                ModelTurn(text="they all depend on each other"),
                statement_turn(statement=stated(quantities=quantities, followed={})),
            ]
        )

        DependencyWriter(profiles=profiles, client=client).write(
            action_class_name=pouring.action_class.local_name
        )

        told = client.messages_seen[1][-1]
        assert isinstance(told, UserMessage)
        assert AnswerNotGiven.__name__ in told.text

    def test_the_writer_gives_up_after_the_repairs_allowed(
        self, profiles, pouring, quantities
    ):
        left_out = stated(quantities=quantities[1:], followed={})
        client = ScriptedToolClient(
            turns=[statement_turn(statement=left_out) for _ in range(2)]
        )
        writer = DependencyWriter(profiles=profiles, client=client, max_repairs=1)

        with pytest.raises(AnswerRepairsExhausted) as refused:
            writer.write(action_class_name=pouring.action_class.local_name)

        assert refused.value.repairs == writer.max_repairs
        assert isinstance(refused.value.last_rejection, DependenciesRefused)
        assert client.turns == []

    def test_a_statement_breaking_the_schema_to_the_end_is_named_as_not_read(
        self, profiles, pouring
    ):
        client = ScriptedToolClient(turns=[statement_turn(statement={})])
        writer = DependencyWriter(profiles=profiles, client=client, max_repairs=0)

        with pytest.raises(AnswerRepairsExhausted) as refused:
            writer.write(action_class_name=pouring.action_class.local_name)

        assert isinstance(refused.value.last_rejection, StatementNotRead)

    def test_an_action_without_a_profile_is_refused_before_a_model_is_asked(
        self, profiles
    ):
        client = ScriptedToolClient()

        with pytest.raises(ActionWithoutProfile):
            DependencyWriter(profiles=profiles, client=client).write(
                action_class_name="NoSuchAction"
            )

        assert client.messages_seen == []


# %% the store
class TestHypothesisStore:
    """
    Accepted hypotheses kept on disk.
    """

    @staticmethod
    def hypothesis(
        *, pouring: ActionProfile, quantities: list[ParameterDefinition], **stated
    ) -> GeneratedDependencies:
        """
        :return: A hypothesis of one dependency between pouring's quantities.
        """
        first, second = quantities[:2]
        return GeneratedDependencies(
            record=HypothesisRecord(
                action_class_name=pouring.action_class.local_name,
                ontology_iri=pouring.ontology_iri,
                ontology_version=pouring.version,
                client_identity="a model",
                repairs=1,
                **stated,
            ),
            dependencies=QuantityDependencies(
                ontology_iri=pouring.ontology_iri,
                dependencies=[
                    QuantityDependency(quantity=first, depends_on=second, reason="why")
                ],
            ),
        )

    def test_a_stored_hypothesis_is_read_back_as_it_was(
        self, tmp_path, pouring, quantities
    ):
        hypothesis = self.hypothesis(pouring=pouring, quantities=quantities)
        store = HypothesisStore(directory=tmp_path)

        store.put(hypothesis=hypothesis)
        read = HypothesisStore(directory=tmp_path).get(
            record_id=hypothesis.record.record_id
        )

        assert read == hypothesis

    def test_the_records_are_listed_the_oldest_first(
        self, tmp_path, pouring, quantities
    ):
        later = self.hypothesis(
            pouring=pouring, quantities=quantities, created_at="2026-11-29T10:00:00"
        )
        earlier = self.hypothesis(
            pouring=pouring, quantities=quantities, created_at="2026-11-28T10:00:00"
        )
        store = HypothesisStore(directory=tmp_path)

        store.put(hypothesis=later)
        store.put(hypothesis=earlier)

        assert store.records() == [earlier.record, later.record]

    def test_a_store_never_written_to_holds_no_records(self, tmp_path):
        assert HypothesisStore(directory=tmp_path / "never_written").records() == []


# %% a live model
@pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY"),
    reason="asks a live model, which needs a key",
)
def test_a_live_model_states_dependencies_that_are_kept(
    tmp_path, profiles, pouring, quantities
):
    writer = DependencyWriter(
        profiles=profiles, client=AnthropicClient(model="claude-sonnet-5-5")
    )
    store = HypothesisStore(directory=tmp_path)

    written = writer.write(action_class_name=pouring.action_class.local_name)
    store.put(hypothesis=written)

    kept = store.get(record_id=written.record.record_id).dependencies
    assert written.dependencies.dependencies
    assert {
        (dependency.quantity, dependency.depends_on) for dependency in kept.dependencies
    } == {
        (dependency.quantity, dependency.depends_on)
        for dependency in written.dependencies.dependencies
    }
    assert {dependency.quantity for dependency in kept.dependencies} <= set(quantities)
