"""
Tests of keeping the description of an action: a stereotype with the slices written into
it is stored, read back as it was, and written only where nothing is kept.
"""

from __future__ import annotations

import pytest

from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.slice_writer import SliceWriter
from llm_reasoner.general_knowledge.description.stereotype import (
    ActionStereotypes,
    StereotypeIdentifier,
)
from llm_reasoner.general_knowledge.description.store import (
    DescriptionRecord,
    DescriptionStore,
    KeptDescription,
    SliceRecord,
)
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.perspectives.image_schemas import (
    ContainmentSchema,
    SourcePathGoalSchema,
    SupportSchema,
)

from ..scripted_client import ScriptedToolClient, ScriptExhausted
from .action_names import ActionName
from .tested_slices import (
    RoleName,
    TestedSliceName,
    filler_names,
    image_schema_statement,
    image_schemas_slice,
    statement_turn,
    support_slice,
    support_statement,
)


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def suite(profiles: ActionProfiles) -> StereotypeSuite:
    return StereotypeSuite.from_vocabulary(vocabulary=profiles.queries.vocabulary)


@pytest.fixture
def store(tmp_path, profiles: ActionProfiles) -> DescriptionStore:
    return DescriptionStore(directory=tmp_path, vocabulary=profiles.queries.vocabulary)


def knowledge_asking(
    profiles: ActionProfiles,
    suite: StereotypeSuite,
    store: DescriptionStore,
    statements: list[dict],
) -> DescriptionKnowledge:
    """
    :return: Knowledge whose model states those statements, one per asking.
    """
    return DescriptionKnowledge(
        writer=SliceWriter(
            profiles=profiles,
            client=ScriptedToolClient(
                turns=[statement_turn(statement) for statement in statements]
            ),
            suite=suite,
        ),
        store=store,
    )


@pytest.fixture
def kept(profiles, suite, store) -> KeptDescription:
    """
    :return: A description of a pouring kept with its image schemas written.
    """
    return knowledge_asking(
        profiles, suite, store, [image_schema_statement(filler_names())]
    ).current_description(
        action_class_name=ActionName.POURING,
        description_slices=[image_schemas_slice()],
    )


# %% the store
class TestDescriptionStore:
    """
    A description on disk, read back as it was kept.
    """

    def test_a_kept_description_is_read_back_fragment_by_fragment(self, store, kept):
        read = store.get(record_id=kept.record.record_id)

        assert read.record == kept.record
        assert {
            name: type(fragment)
            for name, fragment in read.stereotype.fragments_by_identifier().items()
        } == {
            name: type(fragment)
            for name, fragment in kept.stereotype.fragments_by_identifier().items()
        }

    def test_the_description_read_back_comes_first_and_names_its_profile(
        self, store, kept
    ):
        read = store.get(record_id=kept.record.record_id).stereotype

        assert read.fragments[0] is read.description
        assert read.identifier(fragment=read.description) == (
            StereotypeIdentifier.DESCRIPTION
        )
        assert (read.action_class_name, read.ontology_iri, read.profile_version) == (
            kept.stereotype.action_class_name,
            kept.stereotype.ontology_iri,
            kept.stereotype.profile_version,
        )

    def test_the_fragments_read_back_are_linked_as_they_were(self, store, kept):
        read = store.get(record_id=kept.record.record_id).stereotype
        fragments = read.fragments_by_identifier()

        (containment,) = [
            stated
            for stated in read.description.has_perspective
            if isinstance(stated, ContainmentSchema)
        ]

        assert containment.container is fragments[filler_names()[RoleName.SOURCE]]
        assert containment.content is fragments[filler_names()[RoleName.THEME]]

    def test_a_description_read_back_passes_the_rules_it_passed(
        self, store, kept, suite
    ):
        read = store.get(record_id=kept.record.record_id).stereotype
        kept_assessment = suite.assess(stereotype=kept.stereotype)

        assessment = suite.assess(stereotype=read)

        assert assessment.faults == []
        assert sorted(part.requirement for part in assessment.open_parts) == sorted(
            part.requirement for part in kept_assessment.open_parts
        )

    def test_the_newest_record_of_an_action_and_version_is_found(self, store, kept):
        assert (
            store.latest_record(
                action_class_name=ActionName.POURING,
                ontology_version=kept.stereotype.profile_version,
            )
            == kept.record
        )

    def test_a_description_kept_for_another_version_is_not_found(self, store, kept):
        assert (
            store.latest_record(
                action_class_name=ActionName.POURING,
                ontology_version=f"{kept.stereotype.profile_version} changed",
            )
            is None
        )


# %% asking once and keeping
class TestDescriptionKnowledge:
    """
    A description written only where nothing is kept for the action and its profile.
    """

    def test_a_slice_written_is_recorded_with_the_model_that_wrote_it(
        self, kept, store
    ):
        (written,) = kept.record.slices

        assert isinstance(kept.record, DescriptionRecord)
        assert isinstance(written, SliceRecord)
        assert (written.slice_name, written.repairs) == (
            TestedSliceName.IMAGE_SCHEMAS,
            0,
        )
        assert written.client_identity == ScriptedToolClient().identity
        assert store.records() == [kept.record]

    def test_a_kept_slice_is_read_without_asking_a_model(
        self, profiles, suite, store, kept
    ):
        knowledge = knowledge_asking(profiles, suite, store, [])

        again = knowledge.current_description(
            action_class_name=ActionName.POURING,
            description_slices=[image_schemas_slice()],
        )

        assert again.record == kept.record
        assert sorted(again.stereotype.fragments_by_identifier()) == sorted(
            kept.stereotype.fragments_by_identifier()
        )

    def test_a_further_slice_is_written_into_the_kept_description(
        self, profiles, suite, store, kept
    ):
        knowledge = knowledge_asking(
            profiles, suite, store, [support_statement(filler_names())]
        )

        extended = knowledge.current_description(
            action_class_name=ActionName.POURING,
            description_slices=[image_schemas_slice(), support_slice()],
        )

        assert [written.slice_name for written in extended.record.slices] == [
            TestedSliceName.IMAGE_SCHEMAS,
            TestedSliceName.SUPPORT,
        ]
        assert {
            type(stated) for stated in extended.stereotype.description.has_perspective
        } == {ContainmentSchema, SourcePathGoalSchema, SupportSchema}
        assert store.records() == [kept.record, extended.record]

    def test_a_slice_not_kept_and_not_stated_by_the_model_keeps_nothing_new(
        self, profiles, suite, store, kept
    ):
        knowledge = knowledge_asking(profiles, suite, store, [])

        with pytest.raises(ScriptExhausted):
            knowledge.current_description(
                action_class_name=ActionName.POURING,
                description_slices=[support_slice()],
            )

        assert store.records() == [kept.record]

    def test_asking_for_no_slice_gives_what_the_ontologies_state_and_keeps_nothing(
        self, profiles, suite, store
    ):
        stated = ActionStereotypes(profiles=profiles).stated_stereotype(
            action_class_name=ActionName.POURING
        )

        described = knowledge_asking(profiles, suite, store, []).current_description(
            action_class_name=ActionName.POURING, description_slices=[]
        )

        assert sorted(described.stereotype.fragments_by_identifier()) == sorted(
            stated.fragments_by_identifier()
        )
        assert described.record.slices == []
        assert store.records() == []
