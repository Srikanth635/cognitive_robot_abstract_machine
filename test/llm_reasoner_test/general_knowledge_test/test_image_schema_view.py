"""
Tests of the image-schema view of an action: the slice a model writes, the rules the
ontologies hold it to, the questions asked of it, and the tools a model reads it by.
"""

from __future__ import annotations

import copy
import os

import pytest

from llm_reasoner.clients.anthropic_client import AnthropicClient
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.exceptions import AnswerRepairsExhausted
from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.image_schema_queries import (
    ImageSchemaQueries,
)
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.slice_writer import SliceWriter
from llm_reasoner.general_knowledge.description.stereotype import (
    ActionStereotype,
    ActionStereotypes,
)
from llm_reasoner.general_knowledge.description.store import DescriptionStore
from llm_reasoner.general_knowledge.description.views import (
    DescriptionFieldOfView,
    DescriptionViews,
    ViewName,
)
from llm_reasoner.general_knowledge.image_schema_tools import (
    ImageSchemaResultKey,
    ImageSchemaToolCatalogue,
    ImageSchemaToolFile,
    ListImageSchemaChanges,
    ListImageSchemas,
)
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.general_knowledge.tools import GeneralKnowledgeInputKey
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.perspectives.image_schemas import (
    ContainmentSchema,
    ImageSchemaDescription,
    SourcePathGoalSchema,
    SupportSchema,
)
from llm_reasoner.ontology.vocabulary.generated.pouring.pouring_action import (
    PouringDestinationRole,
    PouringSourceRole,
    PouringThemeRole,
)
from llm_reasoner.ontology.vocabulary.terms import TermName

from ..scripted_client import ScriptedToolClient
from .action_names import ActionName
from .pouring_image_schemas import (
    PlaceName,
    SchemaName,
    image_schema_view_statement,
)
from .pouring_phase_view import PouringPhaseView
from .tested_slices import statement_turn


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def suite(profiles: ActionProfiles) -> StereotypeSuite:
    return StereotypeSuite.from_vocabulary(vocabulary=profiles.queries.vocabulary)


def stated_pouring(profiles: ActionProfiles) -> ActionStereotype:
    """
    :return: A new stereotype of a pouring holding what the ontologies state.
    """
    return ActionStereotypes(profiles=profiles).stated_stereotype(
        action_class_name=ActionName.POURING
    )


def writer_stating(
    profiles: ActionProfiles, suite: StereotypeSuite, statements: list[dict], **options
) -> SliceWriter:
    """
    :return: A writer whose model states those statements, one per asking.
    """
    return SliceWriter(
        profiles=profiles,
        client=ScriptedToolClient(
            turns=[statement_turn(stated) for stated in statements]
        ),
        suite=suite,
        **options,
    )


@pytest.fixture(scope="module")
def view(profiles: ActionProfiles, suite: StereotypeSuite) -> PouringPhaseView:
    """
    :return: A pouring with its phase view written by hand and the image-schema view
        written into the same stereotype by a model stating it.
    """
    phases = PouringPhaseView(stereotype=stated_pouring(profiles))
    writer_stating(profiles, suite, [image_schema_view_statement()]).write(
        stereotype=phases.stereotype, description_slice=DescriptionViews.image_schemas
    )
    return phases


@pytest.fixture(scope="module")
def queries(view: PouringPhaseView) -> ImageSchemaQueries:
    return ImageSchemaQueries(stereotype=view.stereotype)


@pytest.fixture(scope="module")
def schemas(view: PouringPhaseView) -> dict[SchemaName, ImageSchemaDescription]:
    """
    :return: The schemas of the view, by the names the statement gave them.
    """
    named = view.stereotype.fragments_by_identifier()
    return {name: named[name] for name in SchemaName}


def schema_named(statement: dict, name: SchemaName) -> dict:
    """
    :return: The entry of the statement for the schema of that name.
    """
    (entry,) = [
        entry
        for entry in statement[FragmentKey.FRAGMENTS]
        if entry[FragmentKey.IDENTIFIER] == name
    ]
    return entry


def refusal_of(profiles, suite, statement) -> list[str]:
    """
    :return: Why the statement is refused, with no repair allowed.
    """
    with pytest.raises(AnswerRepairsExhausted) as refused:
        writer_stating(profiles, suite, [statement], max_repairs=0).write(
            stereotype=stated_pouring(profiles),
            description_slice=DescriptionViews.image_schemas,
        )
    return refused.value.last_rejection.problems


# %% the slice and its rules
class TestImageSchemaSlice:
    """
    What a model is asked for the image-schema view, and what it is held to.
    """

    def test_the_view_puts_schemas_of_every_kind_among_the_perspectives(self):
        image_schemas = DescriptionViews.image_schemas

        assert image_schemas.name == ViewName.IMAGE_SCHEMAS
        assert [
            (part.description_field, part.required_classes)
            for part in image_schemas.parts
        ] == [(DescriptionFieldOfView.PERSPECTIVE, (ImageSchemaDescription,))]
        assert {ContainmentSchema, SourcePathGoalSchema, SupportSchema} <= set(
            image_schemas.stated_classes
        )

    def test_a_view_that_holds_becomes_part_of_the_description(self, view, schemas):
        stated = [
            perspective
            for perspective in view.stereotype.description.has_perspective
            if isinstance(perspective, ImageSchemaDescription)
        ]

        assert stated == list(schemas.values())
        assert schemas[SchemaName.IN_SOURCE].at_phase == [
            view.approaching,
            view.tilting,
        ]

    def test_a_thing_containing_itself_is_refused(self, profiles, suite):
        statement = copy.deepcopy(image_schema_view_statement())
        in_source = schema_named(statement, SchemaName.IN_SOURCE)
        in_source["content"] = in_source["container"]

        problems = refusal_of(profiles, suite, statement)

        assert any(
            "DistinctEntitiesShape" in problem and SchemaName.IN_SOURCE in problem
            for problem in problems
        )

    def test_two_places_of_one_path_with_the_same_rank_are_refused(
        self, profiles, suite
    ):
        statement = copy.deepcopy(image_schema_view_statement())
        for place in schema_named(statement, SchemaName.FLOW_PATH)["has_path_element"]:
            place["position"] = 1

        problems = refusal_of(profiles, suite, statement)

        assert any(
            "PathOrderShape" in problem and SchemaName.FLOW_PATH in problem
            for problem in problems
        )


# %% the questions
class TestImageSchemaQueries:
    """
    The competency questions of the image-schema view.
    """

    def test_the_schemas_of_a_kind_are_found_by_the_kind(self, queries, schemas):
        assert queries.schemas() == list(schemas.values())
        assert queries.schemas(schema_type=ContainmentSchema) == [
            schemas[SchemaName.IN_SOURCE],
            schemas[SchemaName.IN_DESTINATION],
        ]

    def test_the_schemas_of_a_phase_are_those_holding_in_it(
        self, queries, schemas, view
    ):
        assert queries.schemas_at(phase=view.pouring) == [
            schemas[SchemaName.FLOW_PATH],
            schemas[SchemaName.DESTINATION_RESTS],
        ]

    def test_what_a_thing_is_inside_and_what_is_inside_it_are_found_by_the_thing(
        self, queries, schemas, view
    ):
        assert queries.containments_of(content=view.material) == [
            schemas[SchemaName.IN_SOURCE],
            schemas[SchemaName.IN_DESTINATION],
        ]
        assert queries.containments_in(container=view.destination) == [
            schemas[SchemaName.IN_DESTINATION]
        ]
        assert queries.containments_in(container=view.manipulator) == []

    def test_the_path_of_a_thing_gives_its_places_in_the_order_passed(
        self, queries, schemas, view
    ):
        (path,) = queries.paths_of(theme=view.material)
        named = view.stereotype.fragments_by_identifier()

        assert path is schemas[SchemaName.FLOW_PATH]
        assert [place.location for place in queries.places_in_order(path=path)] == [
            named[PlaceName.SOURCE_MOUTH],
            view.destination,
        ]

    def test_the_schemas_beginning_and_ending_at_an_event_are_found_by_the_phases(
        self, queries, schemas, view
    ):
        flow_starting, flow_ending = queries.changes()

        assert (
            flow_starting.boundary,
            flow_starting.ending,
            flow_starting.beginning,
        ) == (
            view.flow_starts,
            [schemas[SchemaName.IN_SOURCE]],
            [schemas[SchemaName.FLOW_PATH]],
        )
        assert (flow_ending.boundary, flow_ending.ending, flow_ending.beginning) == (
            view.flow_ends,
            [schemas[SchemaName.FLOW_PATH]],
            [schemas[SchemaName.IN_DESTINATION]],
        )


# %% the tools
class TestImageSchemaTools:
    """
    The tools a model reads the image-schema view by.
    """

    def knowledge(self, tmp_path, profiles, suite, statements) -> DescriptionKnowledge:
        """
        :return: Knowledge over a model stating those statements, one per asking.
        """
        return DescriptionKnowledge(
            writer=writer_stating(profiles, suite, statements),
            store=DescriptionStore(
                directory=tmp_path, vocabulary=profiles.queries.vocabulary
            ),
        )

    def test_there_is_one_tool_per_definition_file(self, tmp_path, profiles, suite):
        tools = ImageSchemaToolCatalogue(
            knowledge=self.knowledge(tmp_path, profiles, suite, [])
        ).tools()

        assert [tool.definition_file for tool in tools] == list(ImageSchemaToolFile)
        assert [tool.definition.name for tool in tools] == [
            tool_file.stem for tool_file in ImageSchemaToolFile
        ]

    def test_a_schema_comes_with_what_it_relates_and_a_path_with_its_places(
        self, tmp_path, profiles, suite, schemas
    ):
        knowledge = self.knowledge(
            tmp_path, profiles, suite, [image_schema_view_statement()]
        )

        answered = ListImageSchemas(profiles=profiles, knowledge=knowledge).run(
            arguments={GeneralKnowledgeInputKey.ACTION: ActionName.POURING}
        )

        by_label = {
            schema[ImageSchemaResultKey.LABEL]: schema
            for schema in answered.content[ImageSchemaResultKey.SCHEMAS]
        }
        in_source = by_label[schemas[SchemaName.IN_SOURCE].label]
        path = by_label[schemas[SchemaName.FLOW_PATH].label]
        assert (in_source[GradedValueKey.VALUE], in_source[GradedValueKey.GRADE]) == (
            ContainmentSchema.__name__,
            EvidenceGrade.GENERATED.value,
        )
        assert in_source[ImageSchemaResultKey.RELATES] == {
            "container": PouringSourceRole.__name__,
            "content": PouringThemeRole.__name__,
        }
        assert path[ImageSchemaResultKey.PATH] == [
            "the mouth of the source",
            PouringDestinationRole.__name__,
        ]
        assert ImageSchemaResultKey.PATH not in in_source

    def test_the_changes_come_with_the_event_and_what_begins_and_ends_at_it(
        self, tmp_path, profiles, suite, view, schemas
    ):
        knowledge = self.knowledge(
            tmp_path,
            profiles,
            suite,
            [
                copy.deepcopy(view.statement(vocabulary=profiles.queries.vocabulary)),
                image_schema_view_statement(),
            ],
        )

        answered = ListImageSchemaChanges(profiles=profiles, knowledge=knowledge).run(
            arguments={GeneralKnowledgeInputKey.ACTION: ActionName.POURING}
        )

        flow_starting, flow_ending = answered.content[ImageSchemaResultKey.CHANGES]
        assert flow_starting[GradedValueKey.VALUE] == (
            TermName(iri=view.flow_starts.event_kind.value).local_name
        )
        assert [
            ended[ImageSchemaResultKey.LABEL]
            for ended in flow_starting[ImageSchemaResultKey.ENDS]
        ] == [schemas[SchemaName.IN_SOURCE].label]
        assert [
            begun[GradedValueKey.VALUE]
            for begun in flow_ending[ImageSchemaResultKey.BEGINS]
        ] == [ContainmentSchema.__name__]

    @pytest.mark.skipif(
        not os.environ.get("ANTHROPIC_API_KEY"),
        reason="asks a live model, which needs a key",
    )
    def test_a_live_model_writes_the_image_schemas_of_a_pouring(self, profiles, suite):
        pouring = stated_pouring(profiles)
        writer = SliceWriter(
            profiles=profiles,
            client=AnthropicClient(model="claude-sonnet-5-5"),
            suite=suite,
            max_repairs=3,
        )

        writer.write(
            stereotype=pouring, description_slice=DescriptionViews.image_schemas
        )

        queries = ImageSchemaQueries(stereotype=pouring)
        assert suite.assess(stereotype=pouring).faults == []
        assert queries.schemas(schema_type=ContainmentSchema)
        assert queries.schemas(schema_type=SourcePathGoalSchema)
