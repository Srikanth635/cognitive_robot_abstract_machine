"""
Tests of the frame of an action: the slice a model writes, the rules the ontologies hold
it to, the questions asked of it, and the tool a model reads it by.
"""

from __future__ import annotations

import os

import pytest

from llm_reasoner.clients.anthropic_client import AnthropicClient
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.frame_queries import FrameQueries
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.slice_writer import SliceWriter
from llm_reasoner.general_knowledge.description.stereotype import (
    ActionStereotype,
    StereotypeIdentifier,
)
from llm_reasoner.general_knowledge.description.store import DescriptionStore
from llm_reasoner.general_knowledge.description.views import (
    DescriptionFieldOfView,
    DescriptionViews,
    ViewName,
)
from llm_reasoner.general_knowledge.description.wording import DescriptionWording
from llm_reasoner.general_knowledge.frame_tools import (
    DescribeActionFrame,
    FrameResultKey,
    FrameToolCatalogue,
    FrameToolFile,
)
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.general_knowledge.tools import GeneralKnowledgeInputKey
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.frame_perspective import (
    FrameDefinition,
)
from llm_reasoner.ontology.vocabulary.terms import DescriptionEntity, TermName

from .action_names import ActionName
from .pouring_causal_model import quantity_name
from .pouring_frame import AssumedKind, FrameName, SlotKey, frame_statement
from .tested_slices import (
    RoleName,
    entry_named,
    refusal_problems,
    stated_pouring,
    writer_stating,
)


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def suite(profiles: ActionProfiles) -> StereotypeSuite:
    return StereotypeSuite.from_vocabulary(vocabulary=profiles.queries.vocabulary)


@pytest.fixture(scope="module")
def pouring(profiles: ActionProfiles, suite: StereotypeSuite) -> ActionStereotype:
    """
    :return: A pouring with its frame written by a model stating it.
    """
    stereotype = stated_pouring(profiles)
    writer_stating(profiles, suite, [frame_statement()]).write(
        stereotype=stereotype, description_slice=DescriptionViews.frame
    )
    return stereotype


@pytest.fixture(scope="module")
def named(pouring: ActionStereotype) -> dict[str, DescriptionEntity]:
    """
    :return: Every fragment of the pouring, by the name it was given.
    """
    return pouring.fragments_by_identifier()


@pytest.fixture(scope="module")
def queries(pouring: ActionStereotype) -> FrameQueries:
    return FrameQueries(stereotype=pouring)


def refusal_of(profiles, suite, change) -> list[str]:
    """
    :param change: Changes the statement that holds together into one that does not.
    :return: Why the changed statement is refused, with no repair allowed.
    """
    statement = frame_statement()
    change(statement)
    return refusal_problems(
        profiles, suite, stated_pouring(profiles), DescriptionViews.frame, statement
    )


def same_fragments(found: list, expected: list) -> bool:
    """
    :return: Whether both hold the very same fragments, in whatever order.
    """
    return sorted(map(id, found)) == sorted(map(id, expected))


# %% the slice and its rules
class TestFrameSlice:
    """
    What a model is asked for the frame, and what it is held to.
    """

    def test_the_view_fills_a_perspective_with_a_frame(self):
        slice_of_view = DescriptionViews.frame

        assert slice_of_view.name == ViewName.FRAME
        assert {
            part.description_field: part.required_classes
            for part in slice_of_view.parts
        } == {DescriptionFieldOfView.PERSPECTIVE: (FrameDefinition,)}

    def test_a_view_that_holds_becomes_part_of_the_description(
        self, pouring, named, suite
    ):
        assert pouring.description.has_perspective == [named[FrameName.FRAME]]
        assert suite.assess(stereotype=pouring).faults == []

    def test_a_slot_stands_for_what_the_description_holds_already(self, named):
        source_role = named[RoleName.SOURCE + StereotypeIdentifier.SPECIFICATION_SUFFIX]
        amount = named[quantity_name(ParameterDefinition.TARGET_AMOUNT)]

        assert named[FrameName.SOURCE].stands_for_role is source_role
        assert named[FrameName.AMOUNT].stands_for_parameter is amount

    def test_two_slots_of_one_key_are_refused(self, profiles, suite):
        def name_alike(statement: dict) -> None:
            entry_named(statement, FrameName.DESTINATION)["slot_key"] = (
                SlotKey.SOURCE.value
            )

        problems = refusal_of(profiles, suite, name_alike)

        assert any(
            "UniqueSlotShape" in problem and FrameName.FRAME in problem
            for problem in problems
        )

    def test_two_slots_standing_for_one_role_are_refused(self, profiles, suite):
        def stand_for_the_source(statement: dict) -> None:
            entry_named(statement, FrameName.DESTINATION)["stands_for_role"] = (
                RoleName.SOURCE + StereotypeIdentifier.SPECIFICATION_SUFFIX
            )

        problems = refusal_of(profiles, suite, stand_for_the_source)

        assert any("UniqueSlotShape" in problem for problem in problems)

    def test_a_slot_standing_for_a_role_and_a_quantity_is_refused(
        self, profiles, suite
    ):
        def stand_for_a_role_too(statement: dict) -> None:
            entry_named(statement, FrameName.TOLERANCE)["stands_for_role"] = (
                RoleName.MANIPULATOR + StereotypeIdentifier.SPECIFICATION_SUFFIX
            )
            statement["fragments"].remove(entry_named(statement, FrameName.MANIPULATOR))
            entry_named(statement, FrameName.FRAME)["has_slot"].remove(
                FrameName.MANIPULATOR
            )

        problems = refusal_of(profiles, suite, stand_for_a_role_too)

        assert any(
            "SlotStandsForOneThingShape" in problem and FrameName.TOLERANCE in problem
            for problem in problems
        )

    def test_a_slot_taking_fewer_fillers_than_it_needs_is_refused(
        self, profiles, suite
    ):
        def take_none(statement: dict) -> None:
            entry_named(statement, FrameName.SOURCE)["maximum_count"] = 0

        problems = refusal_of(profiles, suite, take_none)

        assert any(
            "SlotCountsShape" in problem and FrameName.SOURCE in problem
            for problem in problems
        )


# %% the questions
class TestFrameQueries:
    """
    The questions asked of the frame of a stereotype.
    """

    def test_a_slot_is_found_by_the_role_it_stands_for(self, queries, named):
        source_role = named[RoleName.SOURCE + StereotypeIdentifier.SPECIFICATION_SUFFIX]

        assert queries.slots_standing_for_role(role_specification=source_role) == [
            named[FrameName.SOURCE]
        ]

    def test_a_slot_is_found_by_the_quantity_it_stands_for(self, queries, named):
        assert queries.slots_standing_for_quantity(
            quantity=ParameterDefinition.TARGET_AMOUNT
        ) == [named[FrameName.AMOUNT]]
        assert (
            queries.slots_standing_for_quantity(quantity=ParameterDefinition.GRIP_FORCE)
            == []
        )

    def test_the_slots_that_have_to_be_filled_are_told_apart(self, queries, named):
        assert same_fragments(
            queries.required_slots(),
            [
                named[FrameName.SOURCE],
                named[FrameName.DESTINATION],
                named[FrameName.SUBSTANCE],
                named[FrameName.MANIPULATOR],
                named[FrameName.AMOUNT],
            ],
        )

    def test_the_slots_something_is_assumed_for_are_told_apart(self, queries, named):
        assert same_fragments(
            queries.slots_with_default(),
            [
                named[FrameName.SOURCE],
                named[FrameName.DESTINATION],
                named[FrameName.SUBSTANCE],
            ],
        )


# %% the tool
class TestFrameTools:
    """
    The tool a model reads the frame by.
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
        tools = FrameToolCatalogue(
            knowledge=self.knowledge(tmp_path, profiles, suite, [])
        ).tools()

        assert [tool.definition_file for tool in tools] == list(FrameToolFile)
        assert [tool.definition.name for tool in tools] == [
            tool_file.stem for tool_file in FrameToolFile
        ]

    def test_a_slot_comes_with_what_it_stands_for_and_what_is_assumed_for_it(
        self, tmp_path, profiles, suite, pouring, named
    ):
        wording = DescriptionWording(stereotype=pouring)
        knowledge = self.knowledge(tmp_path, profiles, suite, [frame_statement()])

        outcome = DescribeActionFrame(profiles=profiles, knowledge=knowledge).run(
            arguments={GeneralKnowledgeInputKey.ACTION: ActionName.POURING}
        )

        assert not outcome.is_error
        answered = outcome.content
        assert answered[FrameResultKey.FRAME] == named[FrameName.FRAME].label
        by_key = {
            slot[GradedValueKey.VALUE]: slot for slot in answered[FrameResultKey.SLOTS]
        }
        assert set(by_key) == set(SlotKey)
        source = by_key[SlotKey.SOURCE]
        assert source[GradedValueKey.GRADE] == EvidenceGrade.GENERATED.value
        assert source[FrameResultKey.ROLE] == RoleName.SOURCE
        assert source[FrameResultKey.QUANTITY] is None
        assert source[FrameResultKey.REQUIRED] is True
        assert source[FrameResultKey.AT_MOST] == named[FrameName.SOURCE].maximum_count
        assert source[FrameResultKey.ASSUMED] == [AssumedKind.JUG]
        amount = by_key[SlotKey.AMOUNT]
        assert amount[FrameResultKey.ROLE] is None
        assert amount[FrameResultKey.QUANTITY] == quantity_name(
            ParameterDefinition.TARGET_AMOUNT
        )
        assert (
            amount[FrameResultKey.REQUIRED_ORIGIN]
            == TermName(
                iri=ParameterDefinition.TARGET_AMOUNT.required_origin.value
            ).local_name
        )
        assert amount[FrameResultKey.ASSUMED] == []
        assert by_key[SlotKey.TOLERANCE][FrameResultKey.REQUIRED] is False
        assert answered[FrameResultKey.FILLER_CONDITIONS] == [
            wording.condition(stated=named[FrameName.ROOM])
        ]
        assert set(answered[FrameResultKey.LEFT_UNSAID]) == {
            SlotKey.SOURCE,
            SlotKey.DESTINATION,
            SlotKey.SUBSTANCE,
        }

    @pytest.mark.skipif(
        not os.environ.get("ANTHROPIC_API_KEY"),
        reason="asks a live model, which needs a key",
    )
    def test_a_live_model_writes_the_frame_of_a_pouring(self, profiles, suite):
        pouring = stated_pouring(profiles)
        writer = SliceWriter(
            profiles=profiles,
            client=AnthropicClient(model="claude-sonnet-5-5"),
            suite=suite,
            max_repairs=3,
        )

        writer.write(stereotype=pouring, description_slice=DescriptionViews.frame)

        assert suite.assess(stereotype=pouring).faults == []
        assert FrameQueries(stereotype=pouring).frame().has_slot
