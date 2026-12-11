"""
The view of an activity in one home, written by a scripted model into a copy of the
activity's description and checked against the kinds of thing the home holds.
"""

from __future__ import annotations

from copy import deepcopy

import pytest
from typing_extensions import Any

from llm_reasoner.agent import GiveAnswer
from llm_reasoner.clients.conversation import ModelTurn, ToolResults
from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.slice_writer import (
    SliceWriter,
    SliceWriterFile,
)
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.representation.rdf import HypothesisNamespace
from llm_reasoner.ontology.vocabulary.generated.perspectives.frame_perspective import (
    FrameDefinition,
)
from llm_reasoner.ontology.vocabulary.terms import ConceptReference
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.activity_views import (
    ActivityViewFile,
    ActivityViewName,
    ActivityViews,
    ActivityViewWriter,
)
from llm_reasoner.planner.home_kinds import HomeKindCheck, HomeKinds
from llm_reasoner.tools import ToolRequest

from ..scripted_client import ScriptedToolClient
from .table_for_two import (
    HeldKind,
    HomeFrame,
    NeededThing,
    TableForTwo,
    arrangement_statement,
    home_statement,
    instructions,
    needs_statement,
    override_name,
)


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    """
    :return: The profiles of the shipped ontologies, whose vocabulary the views use.
    """
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture
def kinds() -> HomeKinds:
    """
    :return: What the home of the tests holds: two things of every kind it names.
    """
    return HomeKinds(count_by_kind={kind.value: 2 for kind in HeldKind})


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
def general(profiles: ActionProfiles) -> ActivityStereotype:
    """
    :return: The stereotype of setting a table for two, whatever the home: what the
        activity needs and how its things are arranged.
    """
    stereotype = ActivityStereotype.from_activity(
        activity=TableForTwo.ACTIVITY, vocabulary=profiles.queries.vocabulary
    )
    for view, statement in (
        (ActivityViews.needs, needs_statement()),
        (ActivityViews.arrangement, arrangement_statement()),
    ):
        writer_asking(
            client=ScriptedToolClient(turns=[stating(arguments=statement)]),
            profiles=profiles,
        ).write(stereotype=stereotype, instructions=instructions(), view=view)
    return stereotype


def frames_of(*, stereotype: ActivityStereotype) -> list[str]:
    """
    :return: The names of the frames the stereotype's description holds, sorted.
    """
    return sorted(
        stereotype.identifier(fragment=frame)
        for frame in stereotype.description.has_perspective
    )


# %% a copy of a description
def test_a_duplicate_names_its_fragments_as_the_original_does(
    general: ActivityStereotype,
) -> None:
    duplicate = general.duplicate()

    assert sorted(duplicate.fragments_by_identifier()) == sorted(
        general.fragments_by_identifier()
    )
    assert (duplicate.activity, duplicate.ontology_iri) == (
        general.activity,
        general.ontology_iri,
    )


def test_a_duplicate_shares_no_fragment_with_the_original(
    general: ActivityStereotype,
) -> None:
    duplicate = general.duplicate()
    originals = {id(fragment) for fragment in general.fragments}

    assert not originals & {id(fragment) for fragment in duplicate.fragments}
    assert duplicate.description is duplicate.fragments[0]


# %% what the view writes into the copy
@pytest.fixture
def in_home(
    general: ActivityStereotype, profiles: ActionProfiles, kinds: HomeKinds
) -> ActivityStereotype:
    """
    :return: A copy of the general stereotype with the view of the home written into
        it.
    """
    copy = general.duplicate()
    writer_asking(
        client=ScriptedToolClient(turns=[stating(arguments=home_statement())]),
        profiles=profiles,
    ).write(
        stereotype=copy,
        instructions=instructions(),
        view=ActivityViews.home(kinds=kinds),
    )
    return copy


def test_the_frames_of_the_home_are_added_to_the_copy_and_not_to_the_original(
    general: ActivityStereotype, in_home: ActivityStereotype
) -> None:
    assert frames_of(stereotype=general) == sorted(
        [TableForTwo.PLACE_SETTING, TableForTwo.TABLE_SET]
    )
    assert frames_of(stereotype=in_home) == sorted(
        [TableForTwo.PLACE_SETTING, TableForTwo.TABLE_SET, *HomeFrame]
    )


def test_a_frame_of_the_home_specialises_the_frame_it_is_stated_for(
    in_home: ActivityStereotype,
) -> None:
    named = in_home.fragments_by_identifier()

    assert {
        name: in_home.identifier(fragment=frame.parent_frame)
        for name, frame in named.items()
        if isinstance(frame, FrameDefinition) and frame.parent_frame is not None
    } == {
        HomeFrame.PLACE_SETTING: TableForTwo.PLACE_SETTING,
        HomeFrame.TABLE_SET: TableForTwo.TABLE_SET,
    }


def test_a_slot_is_filled_by_the_kind_the_home_holds_for_the_stated_reason(
    in_home: ActivityStereotype,
) -> None:
    plate = in_home.fragments_by_identifier()[override_name(key=NeededThing.PLATE)]
    stated = next(
        entry
        for entry in home_statement()[FragmentKey.FRAGMENTS]
        if entry[FragmentKey.IDENTIFIER] == override_name(key=NeededThing.PLATE)
    )

    assert plate.replacement_entity == [
        ConceptReference(iri=HypothesisNamespace.CONCEPTS + HeldKind.PLATE)
    ]
    assert plate.override_reason == stated["override_reason"]


def test_a_slot_nothing_of_the_home_fills_assumes_nothing(
    in_home: ActivityStereotype,
) -> None:
    spoon = in_home.fragments_by_identifier()[override_name(key=NeededThing.SPOON)]

    assert (spoon.suppress_default, spoon.replacement_entity) == (True, [])


# %% what the model is told
def test_the_view_tells_what_the_home_holds_after_its_brief(kinds: HomeKinds) -> None:
    view = ActivityViews.home(kinds=kinds)

    assert view.name is ActivityViewName.HOME
    assert view.brief.startswith(ActivityViewFile.HOME.read_text().strip())
    assert view.brief.endswith(kinds.worded())


def test_the_view_checks_that_only_kinds_the_home_holds_are_named(
    kinds: HomeKinds,
) -> None:
    assert ActivityViews.home(kinds=kinds).further_checks == (
        HomeKindCheck(kinds=kinds),
    )


def test_what_a_home_holds_is_worded_one_kind_to_a_line_with_its_count() -> None:
    held = HomeKinds(count_by_kind={HeldKind.PLATE: 3, HeldKind.FORK: 2})

    assert held.worded() == f"- {HeldKind.FORK}: 2\n- {HeldKind.PLATE}: 3"


# %% what the world refuses
def repaired_after(
    *,
    refused: dict[str, Any],
    general: ActivityStereotype,
    profiles: ActionProfiles,
    kinds: HomeKinds,
) -> tuple[int, ToolResults]:
    """
    :return: How often a statement was sent back when the model states the refused
        statement and then one that holds, and what the model was told of the first.
    """
    client = ScriptedToolClient(
        turns=[stating(arguments=refused), stating(arguments=home_statement())]
    )
    written = writer_asking(client=client, profiles=profiles).write(
        stereotype=general.duplicate(),
        instructions=instructions(),
        view=ActivityViews.home(kinds=kinds),
    )
    (told,) = [
        message
        for message in client.messages_seen[1]
        if isinstance(message, ToolResults)
    ]
    return written.repairs, told


def statement_changing(
    *, key: NeededThing, changes: dict[str, Any], dropped: tuple[str, ...] = ()
) -> dict[str, Any]:
    """
    :return: The statement of the home with the override of the thing's slot changed.
    """
    statement = deepcopy(home_statement())
    (entry,) = [
        entry
        for entry in statement[FragmentKey.FRAGMENTS]
        if entry[FragmentKey.IDENTIFIER] == override_name(key=key)
    ]
    entry.update(changes)
    for name in dropped:
        del entry[name]
    return statement


def test_a_kind_the_home_does_not_hold_is_sent_back(
    general: ActivityStereotype, profiles: ActionProfiles, kinds: HomeKinds
) -> None:
    repairs, told = repaired_after(
        refused=statement_changing(
            key=NeededThing.PLATE,
            changes={"replacement_entity": ["hypothesis:Platter"]},
        ),
        general=general,
        profiles=profiles,
        kinds=kinds,
    )

    assert repairs == 1
    assert [call.outcome.is_error for call in told.calls] == [True]


def test_an_override_without_a_reason_is_sent_back(
    general: ActivityStereotype, profiles: ActionProfiles, kinds: HomeKinds
) -> None:
    repairs, _ = repaired_after(
        refused=statement_changing(
            key=NeededThing.PLATE, changes={}, dropped=("override_reason",)
        ),
        general=general,
        profiles=profiles,
        kinds=kinds,
    )

    assert repairs == 1


def test_an_override_filling_a_slot_with_nothing_and_not_saying_so_is_sent_back(
    general: ActivityStereotype, profiles: ActionProfiles, kinds: HomeKinds
) -> None:
    repairs, _ = repaired_after(
        refused=statement_changing(
            key=NeededThing.PLATE, changes={}, dropped=("replacement_entity",)
        ),
        general=general,
        profiles=profiles,
        kinds=kinds,
    )

    assert repairs == 1
