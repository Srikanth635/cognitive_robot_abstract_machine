"""
The view of how the things of an activity are arranged, written by a scripted model into
the frames the view of the activity's needs stated.
"""

from __future__ import annotations

from copy import deepcopy

import pytest
from typing_extensions import Any

from llm_reasoner.agent import GiveAnswer
from llm_reasoner.clients.conversation import ModelTurn
from llm_reasoner.general_knowledge.description.answer_format import (
    FragmentKey,
    MemberKey,
)
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.slice_writer import (
    SliceWriter,
    SliceWriterFile,
)
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.representation.rdf import (
    GraphReader,
    GraphWriter,
    HypothesisNamespace,
)
from llm_reasoner.ontology.vocabulary.generated.compositions.composite_actions import (
    ActivityDescription,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    ArgumentDefinition,
    RelationDefinition,
)
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.activity_views import (
    ActivityViewFile,
    ActivityViewName,
    ActivityViews,
    ActivityViewWriter,
)
from llm_reasoner.tools import ToolRequest

from ..scripted_client import ScriptedToolClient
from .table_for_two import (
    ArrangementName,
    NeededThing,
    TableForTwo,
    arrangement_statement,
    entity_name,
    instructions,
    needs_statement,
)


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    """
    :return: The profiles of the shipped ontologies, whose vocabulary the views use.
    """
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


def stating(*, arguments: dict[str, Any]) -> ModelTurn:
    """
    :return: A turn in which a model states the arguments as fragments.
    """
    tool = GiveAnswer(definition_file=SliceWriterFile.STATE_FRAGMENTS).definition.name
    return ModelTurn(
        tool_requests=[
            ToolRequest(call_id="call_1", tool_name=tool, arguments=arguments)
        ]
    )


def writer_asking(
    *, client: ScriptedToolClient, profiles: ActionProfiles
) -> ActivityViewWriter:
    """
    :return: A writer of the views of an activity that asks the scripted model.
    """
    return ActivityViewWriter(
        writer=SliceWriter(
            profiles=profiles,
            client=client,
            suite=StereotypeSuite.from_vocabulary(
                vocabulary=profiles.queries.vocabulary
            ),
        )
    )


@pytest.fixture
def with_needs(profiles: ActionProfiles) -> ActivityStereotype:
    """
    :return: The stereotype of setting a table for two holding what the activity needs.
    """
    stereotype = ActivityStereotype.from_activity(
        activity=TableForTwo.ACTIVITY, vocabulary=profiles.queries.vocabulary
    )
    writer_asking(
        client=ScriptedToolClient(turns=[stating(arguments=needs_statement())]),
        profiles=profiles,
    ).write(
        stereotype=stereotype, instructions=instructions(), view=ActivityViews.needs
    )
    return stereotype


@pytest.fixture
def arranged(
    with_needs: ActivityStereotype, profiles: ActionProfiles
) -> ActivityStereotype:
    """
    :return: That stereotype after the arrangement was written into it.
    """
    writer_asking(
        client=ScriptedToolClient(turns=[stating(arguments=arrangement_statement())]),
        profiles=profiles,
    ).write(
        stereotype=with_needs,
        instructions=instructions(),
        view=ActivityViews.arrangement,
    )
    return with_needs


# %% what the view writes into the stereotype
def test_the_arrangement_is_what_the_fillers_of_a_place_setting_meet_together(
    arranged: ActivityStereotype,
) -> None:
    frames = arranged.fragments_by_identifier()

    assert [
        arranged.identifier(fragment=condition)
        for condition in frames[TableForTwo.PLACE_SETTING].filler_condition
    ] == list(ArrangementName)
    assert frames[TableForTwo.TABLE_SET].filler_condition == []


def test_a_position_is_seen_from_the_seat_the_place_setting_is_laid_at(
    arranged: ActivityStereotype,
) -> None:
    named = arranged.fragments_by_identifier()
    (expression,) = named[ArrangementName.FORK_LEFT_OF_PLATE].has_expression
    pattern = expression.has_pattern

    assert pattern.uses_relation is RelationDefinition.LEFT_OF
    assert {
        binding.binds_argument: binding.binds_entity
        for binding in pattern.has_argument_binding
    } == {
        ArgumentDefinition.LEFT_OF_ARGUMENT1: named[entity_name(key=NeededThing.FORK)],
        ArgumentDefinition.LEFT_OF_ARGUMENT2: named[entity_name(key=NeededThing.PLATE)],
        ArgumentDefinition.LEFT_OF_ARGUMENT3: named[entity_name(key=NeededThing.SEAT)],
    }


def test_the_arrangement_stays_with_its_place_setting_when_written_as_a_graph(
    arranged: ActivityStereotype, profiles: ActionProfiles
) -> None:
    graph = GraphWriter(namespace=HypothesisNamespace.ROOT).write(
        hypothesis=arranged.to_hypothesis()
    )

    read = GraphReader(vocabulary=profiles.queries.vocabulary).read(graph=graph)

    relations_by_frame = {
        frame.label: sorted(
            expression.has_pattern.uses_relation
            for condition in frame.filler_condition
            for expression in condition.has_expression
        )
        for frame in read.root(root_type=ActivityDescription).has_perspective
    }
    frames = arranged.fragments_by_identifier()
    assert relations_by_frame == {
        frames[TableForTwo.PLACE_SETTING].label: sorted(
            [RelationDefinition.IN_FRONT_OF, RelationDefinition.LEFT_OF]
        ),
        frames[TableForTwo.TABLE_SET].label: [],
    }


# %% what the model is shown
def test_the_model_is_shown_the_relations_of_position(
    with_needs: ActivityStereotype, profiles: ActionProfiles
) -> None:
    shown = writer_asking(
        client=ScriptedToolClient(), profiles=profiles
    ).writer.answer_format(
        stereotype=with_needs, description_slice=ActivityViews.arrangement
    )

    offered = {
        member[MemberKey.NAME]
        for members in shown.described_members().values()
        for member in members
    }
    assert {
        RelationDefinition.LEFT_OF.name,
        RelationDefinition.RIGHT_OF.name,
        RelationDefinition.BEHIND.name,
        RelationDefinition.IN_FRONT_OF.name,
        RelationDefinition.SUPPORTS.name,
    } <= offered


def test_the_view_of_arrangement_is_told_by_its_brief() -> None:
    assert ActivityViews.arrangement.name is ActivityViewName.ARRANGEMENT
    assert (
        ActivityViews.arrangement.brief
        == ActivityViewFile.ARRANGEMENT.read_text().strip()
    )


# %% what is refused
def test_a_position_naming_a_thing_the_activity_does_not_need_is_sent_back(
    with_needs: ActivityStereotype, profiles: ActionProfiles
) -> None:
    naming_a_stranger = deepcopy(arrangement_statement())
    conditions = naming_a_stranger[FragmentKey.FRAGMENTS][0]["filler_condition"]
    conditions[0]["has_expression"][0]["has_pattern"]["has_argument_binding"][0][
        "binds_entity"
    ] = "an_entity_never_stated"
    client = ScriptedToolClient(
        turns=[
            stating(arguments=naming_a_stranger),
            stating(arguments=arrangement_statement()),
        ]
    )

    written = writer_asking(client=client, profiles=profiles).write(
        stereotype=with_needs,
        instructions=instructions(),
        view=ActivityViews.arrangement,
    )

    assert written.repairs == 1
