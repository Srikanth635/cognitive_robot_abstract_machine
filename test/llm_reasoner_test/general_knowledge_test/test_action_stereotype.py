"""
Tests of the stereotype of an action: the description built from what the ontologies
state of it, and the parts of it still open.
"""

from __future__ import annotations

import pytest

from llm_reasoner.general_knowledge.description.assessment import (
    QuantitiesLeftOpen,
    StereotypeRuleName,
    StereotypeSuite,
)
from llm_reasoner.general_knowledge.description.exceptions import (
    TermNotStatedInStereotype,
)
from llm_reasoner.general_knowledge.description.stereotype import (
    ActionStereotype,
    ActionStereotypes,
)
from llm_reasoner.general_knowledge.description.stereotype_queries import (
    StereotypeQueries,
)
from llm_reasoner.general_knowledge.exceptions import ActionWithoutProfile
from llm_reasoner.general_knowledge.profiles import ActionProfiles, ProfileTerm
from llm_reasoner.ontology.files import OntologyRegistry, ShippedOntology
from llm_reasoner.ontology.representation.rdf import (
    GraphReader,
    GraphWriter,
    HypothesisNamespace,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ActionKind,
    EntitySpecification,
    ParameterDefinition,
    ParameterSpecification,
    PhaseSpecification,
    RoleSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseKind,
)

from .action_names import ActionName


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def stereotypes(profiles: ActionProfiles) -> ActionStereotypes:
    return ActionStereotypes(profiles=profiles)


@pytest.fixture
def pouring(stereotypes: ActionStereotypes) -> ActionStereotype:
    return stereotypes.stated_stereotype(action_class_name=ActionName.POURING)


@pytest.fixture(scope="module")
def suite(profiles: ActionProfiles) -> StereotypeSuite:
    return StereotypeSuite.from_vocabulary(vocabulary=profiles.queries.vocabulary)


def fragments_of_type(stereotype: ActionStereotype, fragment_type: type) -> list:
    """
    :return: The fragments of the stereotype that are of exactly that type.
    """
    return [
        fragment for fragment in stereotype.fragments if type(fragment) is fragment_type
    ]


# %% the class describing an action
class TestDescriptionClass:
    """
    The generated class whose instances describe actions carrying out one task.
    """

    def test_the_class_describing_a_pouring_is_the_one_fixing_that_task(self, profiles):
        description_class = profiles.queries.description_class(task=ActionKind.POURING)

        assert description_class is profiles.queries.vocabulary.class_named(
            name="PouringDescription"
        )

    def test_every_task_an_executed_action_carries_out_has_a_describing_class(
        self, profiles
    ):
        queries = profiles.queries
        tasks = {
            queries.task_carried_out(executing_class=executing)
            for executing in queries.described_executing_classes()
        }

        described = {task: queries.description_class(task=task) for task in tasks}

        assert len(set(described.values())) == len(tasks)


# %% what the ontologies state
class TestStatedStereotype:
    """
    The description built from the terms an action's profile declares.
    """

    def test_the_description_is_of_the_class_describing_the_actions_task(
        self, pouring, profiles
    ):
        assert type(pouring.description) is profiles.queries.description_class(
            task=ActionKind.POURING
        )
        assert pouring.description.has_action_kind is ActionKind.POURING
        assert pouring.fragments[0] is pouring.description

    def test_it_names_the_profile_it_was_built_from(self, pouring, profiles):
        profile = profiles.profile_of(action_class_name=ActionName.POURING)

        assert (
            pouring.action_class_name,
            pouring.ontology_iri,
            pouring.profile_version,
        ) == (ActionName.POURING, ShippedOntology.POURING_ACTION, profile.version)

    def test_every_declared_role_is_specified_once(self, pouring, profiles):
        declared = profiles.queries.declared_specialisations(
            general_iri=ProfileTerm.ROLE, ontology_iri=ShippedOntology.POURING_ACTION
        )

        specifications = pouring.description.has_role_specification

        assert [type(stated.specifies_role) for stated in specifications] == declared
        assert all(
            type(stated.has_entity_specification) is EntitySpecification
            for stated in specifications
        )
        assert specifications == fragments_of_type(pouring, RoleSpecification)

    def test_every_declared_quantity_is_named_once_and_given_no_value(
        self, pouring, profiles
    ):
        declared = profiles.queries.declared_members(
            partition=ParameterDefinition, ontology_iri=ShippedOntology.POURING_ACTION
        )

        parameters = pouring.description.has_parameter

        assert [stated.has_parameter_definition for stated in parameters] == declared
        assert {
            (
                stated.numeric_value,
                stated.lower_bound,
                stated.upper_bound,
                stated.unit_iri,
                stated.has_value_evidence,
            )
            for stated in parameters
        } == {(None, None, None, None, None)}
        assert parameters == fragments_of_type(pouring, ParameterSpecification)

    def test_every_declared_kind_of_phase_has_one_phase(self, pouring, profiles):
        declared = profiles.queries.declared_members(
            partition=PhaseKind, ontology_iri=ShippedOntology.POURING_ACTION
        )

        phases = pouring.description.has_phase

        assert [stated.has_phase_kind for stated in phases] == declared
        assert phases == fragments_of_type(pouring, PhaseSpecification)

    def test_an_action_whose_profile_states_no_quantity_gets_roles_only(
        self, stereotypes
    ):
        pickup = stereotypes.stated_stereotype(action_class_name=ActionName.PICK_UP)

        assert pickup.description.has_role_specification
        assert pickup.description.has_parameter == []
        assert pickup.description.has_phase == []

    def test_two_stereotypes_of_one_action_share_no_fragment(self, stereotypes):
        first = stereotypes.stated_stereotype(action_class_name=ActionName.POURING)
        second = stereotypes.stated_stereotype(action_class_name=ActionName.POURING)

        assert not {id(fragment) for fragment in first.fragments} & {
            id(fragment) for fragment in second.fragments
        }

    def test_an_action_no_profile_describes_is_refused(self, stereotypes):
        with pytest.raises(ActionWithoutProfile):
            stereotypes.stated_stereotype(action_class_name=ActionName.UNDESCRIBED)


# %% what is still open
class TestAssessment:
    """
    What the ontologies require of a description that the stereotype does not state yet.
    """

    def test_the_stated_stereotype_has_open_parts_and_no_fault(self, pouring, suite):
        assessment = suite.assess(stereotype=pouring)

        assert assessment.faults == []
        assert assessment.open_parts

    def test_the_views_a_model_has_to_write_are_open(self, pouring, suite, profiles):
        vocabulary = profiles.queries.vocabulary
        open_parts = suite.assess(stereotype=pouring).open_parts

        required = {part.required_class for part in open_parts}

        assert {
            vocabulary.class_named(name=name)
            for name in (
                "PhaseStructure",
                "EventBoundarySpecification",
                "ControlPointSpecification",
                "ForceDynamicDescription",
                "ContainmentSchema",
                "SourcePathGoalSchema",
                "CausalModel",
                "ObjectiveSet",
                "FailureProfile",
                "OutcomeSpecification",
            )
        } <= required

    def test_an_open_part_names_the_field_it_is_stated_in(self, pouring, suite):
        open_parts = suite.assess(stereotype=pouring).open_parts

        (phase_structure,) = [
            part for part in open_parts if part.field_name == "has_phase_structure"
        ]

        assert phase_structure.fragment is pouring.description
        assert phase_structure.required_class.__name__ == "PhaseStructure"
        assert "has_phase_structure" in phase_structure.requirement

    def test_what_the_profile_declares_is_not_open(self, pouring, suite):
        open_fields = {
            part.field_name for part in suite.assess(stereotype=pouring).open_parts
        }

        assert not {"has_parameter", "has_role_specification"} & open_fields

    def test_a_quantity_without_a_value_is_neither_open_nor_a_fault(
        self, pouring, suite
    ):
        assessment = suite.assess(stereotype=pouring)

        assert not [
            part
            for part in assessment.open_parts
            if isinstance(part.fragment, ParameterSpecification)
        ]

    def test_a_quantity_given_a_value_is_a_fault(self, pouring, suite):
        parameter = pouring.description.has_parameter[0]
        parameter.numeric_value = 1.0

        (fault,) = [
            fault
            for fault in suite.assess(stereotype=pouring).faults
            if fault.rule == StereotypeRuleName.QUANTITIES_LEFT_OPEN
        ]

        assert fault.fragment is parameter

    def test_the_rule_on_values_is_among_the_suites_rules(self, suite):
        assert [
            rule for rule in suite.rules if isinstance(rule, QuantitiesLeftOpen)
        ] != []


# %% querying and keeping a stereotype
class TestStereotypeQueries:
    """
    What is found in a stereotype by the term it was stated for.
    """

    def test_the_parameter_naming_a_quantity_is_found_by_the_quantity(self, pouring):
        queries = StereotypeQueries(stereotype=pouring)

        parameter = queries.parameter_naming(
            quantity=ParameterDefinition.POURING_TILT_ANGLE
        )

        assert parameter in pouring.description.has_parameter
        assert (
            parameter.has_parameter_definition is ParameterDefinition.POURING_TILT_ANGLE
        )

    def test_the_phase_of_a_kind_is_found_by_the_kind(self, pouring):
        queries = StereotypeQueries(stereotype=pouring)
        kind = pouring.description.has_phase[0].has_phase_kind

        assert (
            queries.phase_of_kind(phase_kind=kind) is pouring.description.has_phase[0]
        )

    def test_a_term_the_stereotype_does_not_state_is_refused(self, stereotypes):
        pickup = stereotypes.stated_stereotype(action_class_name=ActionName.PICK_UP)

        with pytest.raises(TermNotStatedInStereotype):
            StereotypeQueries(stereotype=pickup).parameter_naming(
                quantity=ParameterDefinition.POURING_TILT_ANGLE
            )

    def test_the_specification_of_a_role_is_found_by_the_roles_class(self, pouring):
        queries = StereotypeQueries(stereotype=pouring)
        specification = pouring.description.has_role_specification[0]

        assert (
            queries.role_specification(role_class=type(specification.specifies_role))
            is specification
        )


class TestKeptAsGraph:
    def test_a_stereotype_written_as_a_graph_is_read_back_fragment_by_fragment(
        self, pouring, profiles
    ):
        graph = GraphWriter(namespace=HypothesisNamespace.ROOT).write(
            hypothesis=pouring.to_hypothesis()
        )

        read = GraphReader(vocabulary=profiles.queries.vocabulary).read(graph=graph)

        assert sorted(type(fragment).__name__ for fragment in read.fragments) == sorted(
            type(fragment).__name__ for fragment in pouring.fragments
        )
        description = read.root(root_type=type(pouring.description))
        assert [
            stated.has_parameter_definition for stated in description.has_parameter
        ] == [
            stated.has_parameter_definition
            for stated in pouring.description.has_parameter
        ]
