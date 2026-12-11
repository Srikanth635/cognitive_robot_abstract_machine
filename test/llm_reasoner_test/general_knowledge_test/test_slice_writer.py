"""
Tests of writing one slice of an action's description: the format a model states
fragments in, reading what it states, and keeping it only when the rules hold.
"""

from __future__ import annotations

import copy
import os
from dataclasses import replace

import pytest

from llm_reasoner.clients.anthropic_client import AnthropicClient
from llm_reasoner.clients.conversation import ModelTurn
from llm_reasoner.exceptions import AnswerRepairsExhausted
from llm_reasoner.general_knowledge.description.answer_format import (
    AnswerFormat,
    FieldKind,
    FragmentKey,
    TypeKey,
)
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.fragment_decoder import (
    FragmentDecoder,
    FragmentsRefused,
    StatedFragments,
)
from llm_reasoner.general_knowledge.description.slice_writer import (
    SliceWriter,
)
from llm_reasoner.general_knowledge.description.slices import (
    DescriptionSlice,
)
from llm_reasoner.general_knowledge.description.stereotype import (
    ActionStereotype,
    ActionStereotypes,
)
from llm_reasoner.general_knowledge.description.views import DescriptionViews
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.general_knowledge.statement_dialogue import (
    SeveralStatementsInOneTurn,
    StatementNotRead,
)
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.representation.rdf import (
    GraphReader,
    GraphWriter,
    HypothesisNamespace,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    EntitySpecification,
    ParameterDefinition,
    ParameterSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.image_schemas import (
    ContainmentSchema,
    PathElement,
    SourcePathGoalSchema,
)
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary

from ..scripted_client import ScriptedToolClient
from .action_names import ActionName
from .pouring_causal_model import quantity_name
from .pouring_goals import GoalName, goal_statement
from .tested_slices import (
    RoleName,
    TestedSliceName,
    filler_names,
    image_schema_statement,
    image_schemas_slice,
    statement_turn,
)


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def vocabulary(profiles: ActionProfiles) -> Vocabulary:
    return profiles.queries.vocabulary


@pytest.fixture(scope="module")
def suite(vocabulary: Vocabulary) -> StereotypeSuite:
    return StereotypeSuite.from_vocabulary(vocabulary=vocabulary)


@pytest.fixture
def pouring(profiles: ActionProfiles) -> ActionStereotype:
    return ActionStereotypes(profiles=profiles).stated_stereotype(
        action_class_name=ActionName.POURING
    )


@pytest.fixture(scope="module")
def image_schemas() -> DescriptionSlice:
    return image_schemas_slice()


@pytest.fixture(scope="module")
def fillers() -> dict[RoleName, str]:
    return filler_names()


def writer_asking(
    profiles: ActionProfiles, suite: StereotypeSuite, turns: list[ModelTurn], **options
) -> SliceWriter:
    """
    :return: A writer whose model takes those turns.
    """
    return SliceWriter(
        profiles=profiles,
        client=ScriptedToolClient(turns=turns),
        suite=suite,
        **options,
    )


def without_fragment(statement: dict, identifier: str) -> dict:
    """
    :return: The statement without the fragment of that name.
    """
    return {
        FragmentKey.FRAGMENTS: [
            entry
            for entry in statement[FragmentKey.FRAGMENTS]
            if entry[FragmentKey.IDENTIFIER] != identifier
        ]
    }


def with_field(statement: dict, identifier: str, name: str, value) -> dict:
    """
    :return: The statement with one field of the fragment of that name set anew.
    """
    changed = copy.deepcopy(statement)
    for entry in changed[FragmentKey.FRAGMENTS]:
        if entry[FragmentKey.IDENTIFIER] == identifier:
            entry[name] = value
    return changed


def turn_stating_twice(fillers: dict[RoleName, str]) -> ModelTurn:
    """
    :return: A turn of a model stating the same fragments by two calls of its tool.
    """
    turn = statement_turn(image_schema_statement(fillers))
    (first,) = turn.tool_requests
    return ModelTurn(tool_requests=[first, replace(first, call_id="second call")])


# %% the format of a statement
class TestAnswerFormat:
    """
    What a model is told it may state for a slice.
    """

    @pytest.fixture
    def answer_format(self, profiles, suite, pouring, image_schemas) -> AnswerFormat:
        return writer_asking(profiles, suite, []).answer_format(
            stereotype=pouring, description_slice=image_schemas
        )

    def test_the_types_are_the_classes_the_slice_states(
        self, answer_format, image_schemas
    ):
        assert {stated.python_type for stated in answer_format.types.values()} == set(
            image_schemas.stated_classes
        )

    def test_a_type_has_its_label_and_the_fields_holding_what_may_be_stated(
        self, answer_format
    ):
        containment = answer_format.type_named(name=ContainmentSchema.__name__)

        assert [stated.name for stated in containment.fields] == [
            FragmentKey.LABEL,
            "container",
            "content",
        ]

    def test_a_field_holding_fragments_takes_stated_and_given_classes(
        self, answer_format
    ):
        location = answer_format.type_named(name=PathElement.__name__).field_named(
            name="location"
        )

        assert location.kind is FieldKind.FRAGMENT
        assert location.accepted_classes == (EntitySpecification,)
        assert not location.holds_several

    def test_the_given_classes_a_statement_may_refer_to_are_those_a_field_takes(
        self, answer_format
    ):
        assert answer_format.referable_given_classes() == [EntitySpecification]

    def test_a_type_is_told_with_what_the_ontologies_require_of_it(self, answer_format):
        described = {
            entry[TypeKey.NAME]: entry for entry in answer_format.described_types()
        }

        assert sorted(described) == sorted(answer_format.types)
        assert len(described[PathElement.__name__][TypeKey.REQUIRES]) == len(
            PathElement.term.restrictions
        )

    def test_an_open_partition_offers_only_the_members_the_action_can_use(
        self, vocabulary, pouring, profiles
    ):
        answer_format = AnswerFormat(
            vocabulary=vocabulary,
            stated_classes=(ParameterSpecification,),
            given_classes=(),
            member_ontology_iris=(pouring.ontology_iri,),
        )

        offered = (
            answer_format.type_named(name=ParameterSpecification.__name__)
            .field_named(name="has_parameter_definition")
            .options
        )

        assert list(offered) == profiles.queries.declared_members(
            partition=ParameterDefinition, ontology_iri=pouring.ontology_iri
        )


# %% reading a statement
class TestFragmentDecoder:
    """
    Reading what a model states into linked instances of the vocabulary.
    """

    @pytest.fixture
    def decoder(self, profiles, suite, pouring, image_schemas) -> FragmentDecoder:
        return FragmentDecoder(
            answer_format=writer_asking(profiles, suite, []).answer_format(
                stereotype=pouring, description_slice=image_schemas
            ),
            given=pouring.fragments_by_identifier(),
        )

    def test_the_fragments_are_linked_to_one_another_and_to_given_ones(
        self, decoder, fillers, pouring
    ):
        decoded = decoder.decode(stated=image_schema_statement(fillers))

        assert isinstance(decoded, StatedFragments)
        containment, path, step, mouth = decoded.fragments
        given = pouring.fragments_by_identifier()
        assert containment.container is given[fillers[RoleName.SOURCE]]
        assert path.has_path_element == [step]
        assert (step.location, step.position) == (mouth, 1)
        assert mouth.working_part_of == [given[fillers[RoleName.SOURCE]]]
        assert decoded.identifiers[id(mouth)] == "source_mouth"

    @pytest.mark.parametrize(
        "identifier, name, value",
        [
            ("held_in_source", "contains", "source_mouth"),
            ("held_in_source", "container", "nothing_of_that_name"),
            ("held_in_source", "container", "over_the_mouth"),
            ("held_in_source", "container", ["source_mouth", "source_mouth"]),
            ("over_the_mouth", "position", "first"),
            ("over_the_mouth", "position", 1.5),
            ("source_mouth", FragmentKey.TYPE, "Mouth"),
        ],
    )
    def test_a_field_that_cannot_be_read_is_refused_naming_the_fragment(
        self, decoder, fillers, identifier, name, value
    ):
        statement = with_field(image_schema_statement(fillers), identifier, name, value)

        refused = decoder.decode(stated=statement)

        assert isinstance(refused, FragmentsRefused)
        assert all(identifier in problem for problem in refused.problems)

    def test_a_name_used_twice_or_naming_a_given_fragment_is_refused(
        self, decoder, fillers
    ):
        statement = image_schema_statement(fillers)
        statement[FragmentKey.FRAGMENTS][2][FragmentKey.IDENTIFIER] = "flow_path"
        statement[FragmentKey.FRAGMENTS][3][FragmentKey.IDENTIFIER] = fillers[
            RoleName.SOURCE
        ]

        refused = decoder.decode(stated=statement)

        assert isinstance(refused, FragmentsRefused)
        assert len(refused.problems) == 2


# %% writing a slice
class TestSliceWriter:
    """
    A model writing a slice, and the stereotype keeping it only when it holds.
    """

    def test_an_accepted_slice_becomes_part_of_the_stereotype(
        self, profiles, suite, pouring, image_schemas, fillers
    ):
        stated_before = len(pouring.fragments)
        writer = writer_asking(
            profiles, suite, [statement_turn(image_schema_statement(fillers))]
        )

        written = writer.write(stereotype=pouring, description_slice=image_schemas)

        assert (written.slice_name, written.repairs, written.client_identity) == (
            TestedSliceName.IMAGE_SCHEMAS,
            0,
            writer.client.identity,
        )
        assert [type(stated) for stated in pouring.description.has_perspective] == [
            ContainmentSchema,
            SourcePathGoalSchema,
        ]
        assert pouring.fragments[stated_before:] == written.fragments
        assert pouring.identifier(fragment=written.fragments[0]) == "held_in_source"

    def test_what_the_slice_stated_is_no_longer_open(
        self, profiles, suite, pouring, image_schemas, fillers
    ):
        open_before = suite.assess(stereotype=pouring).open_parts
        writer_asking(
            profiles, suite, [statement_turn(image_schema_statement(fillers))]
        ).write(stereotype=pouring, description_slice=image_schemas)

        assessment = suite.assess(stereotype=pouring)

        assert assessment.faults == []
        assert {part.required_class for part in open_before} - {
            part.required_class for part in assessment.open_parts
        } == {ContainmentSchema, SourcePathGoalSchema}

    def test_the_model_is_told_the_types_and_the_fragments_it_may_refer_to(
        self, profiles, suite, pouring, image_schemas, fillers
    ):
        writer = writer_asking(
            profiles, suite, [statement_turn(image_schema_statement(fillers))]
        )

        writer.write(stereotype=pouring, description_slice=image_schemas)

        (request,) = writer.client.messages_seen[0]
        assert image_schemas.brief in request.text
        assert all(f'"{filler}"' in request.text for filler in fillers.values())
        assert all(
            f'"{stated.__name__}"' in request.text
            for stated in image_schemas.stated_classes
        )

    def test_a_statement_leaving_out_a_required_type_is_sent_back(
        self, profiles, suite, pouring, image_schemas, fillers
    ):
        complete = image_schema_statement(fillers)
        writer = writer_asking(
            profiles,
            suite,
            [
                statement_turn(without_fragment(complete, "held_in_source")),
                statement_turn(complete),
            ],
        )

        written = writer.write(stereotype=pouring, description_slice=image_schemas)

        assert written.repairs == 1
        assert len(pouring.description.has_perspective) == 2

    @pytest.mark.parametrize(
        "broken",
        [
            lambda complete: with_field(complete, "flow_path", "has_path_element", []),
            lambda complete: without_fragment(
                with_field(complete, "over_the_mouth", "location", "flow_path"),
                "source_mouth",
            ),
        ],
        ids=[
            "a fragment nothing refers to",
            "a reference to a fragment of a wrong type",
        ],
    )
    def test_a_refused_statement_leaves_the_stereotype_as_it_was(
        self, profiles, suite, pouring, image_schemas, fillers, broken
    ):
        fragments_before = list(pouring.fragments)
        writer = writer_asking(
            profiles,
            suite,
            [statement_turn(broken(image_schema_statement(fillers)))],
            max_repairs=0,
        )

        with pytest.raises(AnswerRepairsExhausted) as refused:
            writer.write(stereotype=pouring, description_slice=image_schemas)

        assert isinstance(refused.value.last_rejection, FragmentsRefused)
        assert pouring.fragments == fragments_before
        assert pouring.description.has_perspective == []

    def test_the_stereotype_is_not_changed_while_a_statement_is_judged(
        self, profiles, suite, pouring, image_schemas, fillers, monkeypatch
    ):
        perspectives_while_assessed = []
        assess = suite.assess

        def assess_watching_pouring(*, stereotype):
            perspectives_while_assessed.append(
                list(pouring.description.has_perspective)
            )
            return assess(stereotype=stereotype)

        monkeypatch.setattr(suite, "assess", assess_watching_pouring)
        writer = writer_asking(
            profiles, suite, [statement_turn(image_schema_statement(fillers))]
        )

        writer.write(stereotype=pouring, description_slice=image_schemas)

        assert perspectives_while_assessed == [[]]

    def test_a_name_that_cannot_name_a_stored_fragment_is_not_read(
        self, profiles, suite, pouring, image_schemas, fillers
    ):
        statement = image_schema_statement(fillers)
        statement[FragmentKey.FRAGMENTS][3][FragmentKey.IDENTIFIER] = "source mouth"
        writer = writer_asking(
            profiles, suite, [statement_turn(statement)], max_repairs=0
        )

        with pytest.raises(AnswerRepairsExhausted) as refused:
            writer.write(stereotype=pouring, description_slice=image_schemas)

        assert isinstance(refused.value.last_rejection, StatementNotRead)

    def test_a_turn_stating_twice_is_refused_and_nothing_of_it_is_kept(
        self, profiles, suite, pouring, image_schemas, fillers
    ):
        fragments_before = list(pouring.fragments)
        writer = writer_asking(
            profiles, suite, [turn_stating_twice(fillers)], max_repairs=0
        )

        with pytest.raises(AnswerRepairsExhausted) as refused:
            writer.write(stereotype=pouring, description_slice=image_schemas)

        assert isinstance(refused.value.last_rejection, SeveralStatementsInOneTurn)
        assert pouring.fragments == fragments_before
        assert pouring.description.has_perspective == []

    def test_a_statement_repeated_after_a_turn_stating_twice_is_kept_once(
        self, profiles, suite, pouring, image_schemas, fillers
    ):
        fragments_before = list(pouring.fragments)
        writer = writer_asking(
            profiles,
            suite,
            [
                turn_stating_twice(fillers),
                statement_turn(image_schema_statement(fillers)),
            ],
        )

        written = writer.write(stereotype=pouring, description_slice=image_schemas)

        assert written.repairs == 1
        assert pouring.fragments == [*fragments_before, *written.fragments]
        assert all(
            any(held is stated for stated in written.fragments)
            for held in pouring.description.has_perspective
        )

    def test_a_fault_kept_from_before_does_not_refuse_a_later_statement(
        self, profiles, suite, pouring, image_schemas, fillers
    ):
        writer_asking(profiles, suite, [statement_turn(goal_statement())]).write(
            stereotype=pouring, description_slice=DescriptionViews.goals_and_objectives
        )
        named = pouring.fragments_by_identifier()
        (compared,) = named[GoalName.FAILURE].has_expression
        compared.left_operand.parameter = named[
            quantity_name(ParameterDefinition.GRIP_FORCE)
        ]
        compared.right_operand.parameter = named[
            quantity_name(ParameterDefinition.WRIST_TORQUE)
        ]
        faults_before = suite.assess(stereotype=pouring).faults
        writer = writer_asking(
            profiles, suite, [statement_turn(image_schema_statement(fillers))]
        )

        written = writer.write(stereotype=pouring, description_slice=image_schemas)

        assert len(faults_before) == 1
        assert written.repairs == 0
        assert suite.assess(stereotype=pouring).faults == faults_before

    def test_a_fragment_left_incomplete_is_refused_by_the_ontologies_rules(
        self, profiles, suite, pouring, image_schemas, fillers
    ):
        statement = image_schema_statement(fillers)
        del statement[FragmentKey.FRAGMENTS][0]["content"]
        writer = writer_asking(
            profiles, suite, [statement_turn(statement)], max_repairs=0
        )

        with pytest.raises(AnswerRepairsExhausted) as refused:
            writer.write(stereotype=pouring, description_slice=image_schemas)

        (problem,) = refused.value.last_rejection.problems
        assert "held_in_source" in problem
        assert pouring.description.has_perspective == []

    def test_a_stereotype_with_a_written_slice_is_kept_as_a_graph(
        self, profiles, suite, pouring, image_schemas, fillers, vocabulary
    ):
        writer_asking(
            profiles, suite, [statement_turn(image_schema_statement(fillers))]
        ).write(stereotype=pouring, description_slice=image_schemas)
        graph = GraphWriter(namespace=HypothesisNamespace.ROOT).write(
            hypothesis=pouring.to_hypothesis()
        )

        read = GraphReader(vocabulary=vocabulary).read(graph=graph)

        description = read.root(root_type=type(pouring.description))
        assert sorted(
            type(stated).__name__ for stated in description.has_perspective
        ) == [ContainmentSchema.__name__, SourcePathGoalSchema.__name__]
        assert len(read.fragments) == len(pouring.fragments)

    @pytest.mark.skipif(
        not os.environ.get("ANTHROPIC_API_KEY"),
        reason="asks a live model, which needs a key",
    )
    def test_a_live_model_writes_the_image_schemas_of_a_pouring(
        self, profiles, suite, pouring, image_schemas
    ):
        writer = SliceWriter(
            profiles=profiles,
            client=AnthropicClient(model="claude-sonnet-5-5"),
            suite=suite,
        )

        writer.write(stereotype=pouring, description_slice=image_schemas)

        assert suite.assess(stereotype=pouring).faults == []
        assert {type(stated) for stated in pouring.description.has_perspective} >= {
            ContainmentSchema,
            SourcePathGoalSchema,
        }
