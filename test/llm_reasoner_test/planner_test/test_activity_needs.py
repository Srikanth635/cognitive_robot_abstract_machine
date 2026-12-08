"""
The view of what an activity needs, written by a scripted model from the instructions
for the activity into the activity's stereotype.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import pytest
from typing_extensions import Any

from llm_reasoner.agent import GiveAnswer
from llm_reasoner.clients.conversation import Conversation, ModelTurn, UserMessage
from llm_reasoner.general_knowledge.description.answer_format import (
    FieldKey,
    FragmentKey,
    TypeKey,
)
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.slice_writer import (
    SlicePromptSection,
    SliceWriter,
    SliceWriterFile,
)
from llm_reasoner.general_knowledge.description.stereotype import ActionStereotypes
from llm_reasoner.general_knowledge.description.views import DescriptionViews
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
from llm_reasoner.ontology.vocabulary.generated.perspectives.frame_perspective import (
    FrameDefinition,
    SlotDefinition,
)
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.activity_views import (
    ActivityPromptSection,
    ActivityViewFile,
    ActivityViewName,
    ActivityViews,
    ActivityViewWriter,
    DescribedActivityKey,
)
from llm_reasoner.planner.exceptions import InstructionsOfAnotherActivity
from llm_reasoner.prompt_structure import PromptBlock
from llm_reasoner.tools import ToolDefinition, ToolRequest

from ..general_knowledge_test.action_names import ActionName
from ..scripted_client import ScriptedToolClient
from .table_for_two import (
    NeededThing,
    TableForTwo,
    instructions,
    needs_statement,
    slot_name,
)


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    """
    :return: The profiles of the shipped ontologies, whose vocabulary the views use.
    """
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture
def stereotype(profiles: ActionProfiles) -> ActivityStereotype:
    """
    :return: The stereotype of setting a table for two as it is started.
    """
    return ActivityStereotype.from_activity(
        activity=TableForTwo.ACTIVITY, vocabulary=profiles.queries.vocabulary
    )


@dataclass(kw_only=True)
class SystemPromptKeepingClient(ScriptedToolClient):
    """
    A scripted model that also keeps the system prompt it was asked under.
    """

    system_prompts_seen: list[str] = field(default_factory=list, init=False)
    """
    The system prompt of the conversation at each asking, in order.
    """

    def next_turn(
        self, *, conversation: Conversation, tools: list[ToolDefinition]
    ) -> ModelTurn:
        """
        Unlike :meth:`ScriptedToolClient.next_turn`, also keeps the system prompt.
        """
        self.system_prompts_seen.append(conversation.system_prompt)
        return super().next_turn(conversation=conversation, tools=tools)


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
def written_into(
    stereotype: ActivityStereotype, profiles: ActionProfiles
) -> ActivityStereotype:
    """
    :return: The stereotype after the view of what the activity needs was written
        into it.
    """
    writer_asking(
        client=ScriptedToolClient(turns=[stating(arguments=needs_statement())]),
        profiles=profiles,
    ).write(
        stereotype=stereotype, instructions=instructions(), view=ActivityViews.needs
    )
    return stereotype


def frames_by_name(*, stereotype: ActivityStereotype) -> dict[str, FrameDefinition]:
    """
    :return: The frames of the stereotype, by the name each is referred to by.
    """
    return {
        name: fragment
        for name, fragment in stereotype.fragments_by_identifier().items()
        if isinstance(fragment, FrameDefinition)
    }


# %% what the view writes into the stereotype
def test_the_description_holds_the_frame_of_the_activity_and_that_of_a_place_setting(
    written_into: ActivityStereotype,
) -> None:
    frames = frames_by_name(stereotype=written_into)

    assert sorted(frames) == sorted([TableForTwo.TABLE_SET, TableForTwo.PLACE_SETTING])
    assert written_into.description.has_perspective == list(frames.values())


def test_the_description_holds_a_role_specification_for_every_thing_needed(
    written_into: ActivityStereotype,
) -> None:
    assert sorted(
        specification.label
        for specification in written_into.description.has_role_specification
    ) == sorted(f"the {key}" for key in NeededThing)


def test_the_activity_takes_as_many_place_settings_as_the_task_names_people(
    written_into: ActivityStereotype,
) -> None:
    slot = written_into.fragments_by_identifier()[TableForTwo.PLACE_SETTINGS_SLOT]

    assert (slot.minimum_count, slot.maximum_count) == (2, 2)
    assert (
        slot.filler_frame
        is frames_by_name(stereotype=written_into)[TableForTwo.PLACE_SETTING]
    )


def test_a_thing_the_instructions_make_optional_may_be_left_out_of_a_place_setting(
    written_into: ActivityStereotype,
) -> None:
    slots = written_into.fragments_by_identifier()

    assert [
        slots[slot_name(key=key)].minimum_count
        for key in (NeededThing.PLATE, NeededThing.FORK, NeededThing.SPOON)
    ] == [1, 1, 0]


def test_a_place_setting_stays_the_filler_of_its_slot_when_written_as_a_graph(
    written_into: ActivityStereotype, profiles: ActionProfiles
) -> None:
    graph = GraphWriter(namespace=HypothesisNamespace.ROOT).write(
        hypothesis=written_into.to_hypothesis()
    )

    read = GraphReader(vocabulary=profiles.queries.vocabulary).read(graph=graph)

    described = read.root(root_type=ActivityDescription)
    fillers = [
        slot.filler_frame.label
        for frame in described.has_perspective
        for slot in frame.has_slot
        if slot.filler_frame is not None
    ]
    assert fillers == [
        frames_by_name(stereotype=written_into)[TableForTwo.PLACE_SETTING].label
    ]


# %% what the model is told
def test_the_model_is_told_the_activity_with_its_instructions_and_then_the_view(
    stereotype: ActivityStereotype, profiles: ActionProfiles
) -> None:
    client = ScriptedToolClient(turns=[stating(arguments=needs_statement())])
    written = instructions()

    writer_asking(client=client, profiles=profiles).write(
        stereotype=stereotype, instructions=written, view=ActivityViews.needs
    )

    (asked,) = client.messages_seen[0]
    assert isinstance(asked, UserMessage)
    assert asked.text.startswith(
        PromptBlock(
            section=ActivityPromptSection.ACTIVITY,
            body=json.dumps(
                {
                    DescribedActivityKey.NAME: TableForTwo.ACTIVITY,
                    **written.to_statement(),
                }
            ),
        ).render()
        + "\n\n"
        + PromptBlock(
            section=SlicePromptSection.VIEW, body=ActivityViews.needs.brief
        ).render()
    )


def test_the_model_has_the_role_of_a_writer_about_activities(
    stereotype: ActivityStereotype, profiles: ActionProfiles
) -> None:
    client = SystemPromptKeepingClient(turns=[stating(arguments=needs_statement())])

    writer_asking(client=client, profiles=profiles).write(
        stereotype=stereotype, instructions=instructions(), view=ActivityViews.needs
    )

    (system_prompt,) = client.system_prompts_seen
    assert system_prompt.startswith(
        PromptBlock(
            section=SlicePromptSection.ROLE,
            body=ActivityViewFile.ROLE.read_text().strip(),
        ).render()
    )


def test_the_view_of_needs_is_told_by_its_brief() -> None:
    assert ActivityViews.needs.name is ActivityViewName.NEEDS
    assert ActivityViews.needs.brief == ActivityViewFile.NEEDS.read_text().strip()


def test_the_view_shows_a_slot_the_frame_of_its_fillers(
    stereotype: ActivityStereotype, profiles: ActionProfiles
) -> None:
    shown = writer_asking(
        client=ScriptedToolClient(), profiles=profiles
    ).writer.answer_format(stereotype=stereotype, description_slice=ActivityViews.needs)

    assert "filler_frame" in slot_fields_shown(described_types=shown.described_types())


def test_the_frame_view_of_an_action_shows_a_slot_no_frame_of_its_fillers(
    profiles: ActionProfiles,
) -> None:
    pouring = ActionStereotypes(profiles=profiles).stated_stereotype(
        action_class_name=ActionName.POURING
    )
    shown = writer_asking(
        client=ScriptedToolClient(), profiles=profiles
    ).writer.answer_format(stereotype=pouring, description_slice=DescriptionViews.frame)

    assert "filler_frame" not in slot_fields_shown(
        described_types=shown.described_types()
    )


def slot_fields_shown(*, described_types: list[dict[str, Any]]) -> list[str]:
    """
    :return: The names of the fields a model is shown of a slot.
    """
    (slot,) = [
        described
        for described in described_types
        if described[TypeKey.NAME] == SlotDefinition.__name__
    ]
    return [shown[FieldKey.NAME] for shown in slot[TypeKey.FIELDS]]


# %% what is refused
def test_a_statement_naming_a_frame_that_is_not_stated_is_sent_back(
    stereotype: ActivityStereotype, profiles: ActionProfiles
) -> None:
    naming_no_frame = needs_statement()
    naming_no_frame[FragmentKey.FRAGMENTS][-1]["filler_frame"] = "a_frame_never_stated"
    client = ScriptedToolClient(
        turns=[
            stating(arguments=naming_no_frame),
            stating(arguments=needs_statement()),
        ]
    )

    written = writer_asking(client=client, profiles=profiles).write(
        stereotype=stereotype, instructions=instructions(), view=ActivityViews.needs
    )

    assert written.repairs == 1


def test_instructions_for_another_activity_are_not_written_from(
    profiles: ActionProfiles,
) -> None:
    clearing = ActivityStereotype.from_activity(
        activity="clear the table", vocabulary=profiles.queries.vocabulary
    )
    writer = writer_asking(client=ScriptedToolClient(), profiles=profiles)

    with pytest.raises(InstructionsOfAnotherActivity):
        writer.write(
            stereotype=clearing, instructions=instructions(), view=ActivityViews.needs
        )
