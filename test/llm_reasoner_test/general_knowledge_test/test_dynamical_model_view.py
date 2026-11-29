"""
Tests of the physical and dynamical model of an action: the slice a model writes, the
rules the ontologies hold it to, the questions asked of it, and the tools a model reads
it by.
"""

from __future__ import annotations

import os

import pytest

from llm_reasoner.clients.anthropic_client import AnthropicClient
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.dynamical_model_queries import (
    DynamicalModelQueries,
)
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.slice_writer import SliceWriter
from llm_reasoner.general_knowledge.description.stereotype import ActionStereotype
from llm_reasoner.general_knowledge.description.store import DescriptionStore
from llm_reasoner.general_knowledge.description.views import (
    DescriptionFieldOfView,
    DescriptionViews,
    ViewName,
)
from llm_reasoner.general_knowledge.description.wording import DescriptionWording
from llm_reasoner.general_knowledge.dynamical_model_tools import (
    DescribeDynamicalModel,
    DynamicalModelInputKey,
    DynamicalModelResultKey,
    DynamicalModelToolCatalogue,
    DynamicalModelToolFile,
    EquationKind,
    ListModelEquations,
    ListPhysicalProperties,
    ListQuantityDependencies,
)
from llm_reasoner.general_knowledge.exceptions import QuantityNotOfAction
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.general_knowledge.tools import GeneralKnowledgeInputKey
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.physics_control.dynamics_control import (
    DynamicalModelSpecification,
    VariableRole,
)
from llm_reasoner.ontology.vocabulary.generated.physics_control.physical_models import (
    PhysicalPropertySpecification,
    PropertyKind,
)
from llm_reasoner.ontology.vocabulary.terms import DescriptionEntity, TermName
from llm_reasoner.tools import ToolErrorKey, ToolOutcome

from .action_names import ActionName
from .pouring_causal_model import CausalName, causal_statement, quantity_name
from .pouring_dynamical_model import (
    ModelName,
    Symbol,
    assignment,
    dynamical_model_statement,
)
from .tested_slices import (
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


def with_causal_view(
    profiles: ActionProfiles, suite: StereotypeSuite
) -> ActionStereotype:
    """
    :return: A new stereotype of a pouring with its causal view written by a model
        stating it.
    """
    stereotype = stated_pouring(profiles)
    writer_stating(profiles, suite, [causal_statement()]).write(
        stereotype=stereotype, description_slice=DescriptionViews.causal_model
    )
    return stereotype


def statement_representing(stereotype: ActionStereotype) -> dict:
    """
    :return: The statement of the model, naming as what it represents the mechanism
        by which tilting starts the flow in the stereotype's causal view.
    """
    link = stereotype.fragments_by_identifier()[CausalName.TILT_STARTS_FLOW]
    return dynamical_model_statement(stereotype.identifiers[id(link.mechanism)])


@pytest.fixture(scope="module")
def pouring(profiles: ActionProfiles, suite: StereotypeSuite) -> ActionStereotype:
    """
    :return: A pouring with its causal view and its physical and dynamical model
        written by a model stating them.
    """
    stereotype = with_causal_view(profiles, suite)
    writer_stating(profiles, suite, [statement_representing(stereotype)]).write(
        stereotype=stereotype, description_slice=DescriptionViews.dynamical_model
    )
    return stereotype


@pytest.fixture(scope="module")
def named(pouring: ActionStereotype) -> dict[str, DescriptionEntity]:
    """
    :return: Every fragment of the pouring, by the name it was given.
    """
    return pouring.fragments_by_identifier()


@pytest.fixture(scope="module")
def queries(pouring: ActionStereotype) -> DynamicalModelQueries:
    return DynamicalModelQueries(stereotype=pouring)


def changed_statement(change) -> dict:
    """
    :param change: Changes the statement that holds together.
    :return: The changed statement, representing no mechanism.
    """
    statement = dynamical_model_statement()
    change(statement)
    return statement


def refusal_of(profiles, suite, change) -> list[str]:
    """
    :param change: Changes the statement that holds together into one that does not.
    :return: Why the changed statement is refused, with no repair allowed.
    """
    return refusal_problems(
        profiles,
        suite,
        stated_pouring(profiles),
        DescriptionViews.dynamical_model,
        changed_statement(change),
    )


def same_fragments(found: list, expected: list) -> bool:
    """
    :return: Whether both hold the very same fragments, in whatever order.
    """
    return sorted(map(id, found)) == sorted(map(id, expected))


def symbols(variables: list[dict]) -> set[str]:
    """
    :return: The symbols of variables a tool named.
    """
    return {
        named_variable[DynamicalModelResultKey.SYMBOL] for named_variable in variables
    }


# %% the slice and its rules
class TestDynamicalModelSlice:
    """
    What a model is asked for the physical and dynamical model, and what it is held to.
    """

    def test_the_view_fills_the_properties_and_the_model(self):
        slice_of_view = DescriptionViews.dynamical_model

        assert slice_of_view.name == ViewName.DYNAMICAL_MODEL
        assert {
            part.description_field: part.required_classes
            for part in slice_of_view.parts
        } == {
            DescriptionFieldOfView.PHYSICAL_PROPERTY: (PhysicalPropertySpecification,),
            DescriptionFieldOfView.PHYSICAL_MODEL: (DynamicalModelSpecification,),
        }

    def test_a_view_that_holds_becomes_part_of_the_description(
        self, pouring, named, suite
    ):
        description = pouring.description

        assert description.has_physical_model == [named[ModelName.MODEL]]
        assert same_fragments(
            description.has_physical_property,
            [named[ModelName.SOURCE_CAPACITY], named[ModelName.MATERIAL_VISCOSITY]],
        )
        assert suite.assess(stereotype=pouring).faults == []

    def test_an_equation_of_change_or_of_an_output_is_an_equation_of_the_model(
        self, named
    ):
        assert same_fragments(
            named[ModelName.MODEL].has_equation,
            [
                named[ModelName.ONSET_FROM_FILL],
                named[ModelName.TILT_CHANGES],
                named[ModelName.AMOUNT_GROWS],
                named[ModelName.FLOW_FOLLOWS_TILT],
            ],
        )

    def test_a_model_names_the_mechanism_of_the_causal_view_it_represents(self, named):
        assert named[ModelName.MODEL].realizes_mechanism == [
            named[CausalName.TILT_STARTS_FLOW].mechanism
        ]

    def test_an_equation_of_change_may_use_the_state_it_changes(self, profiles, suite):
        def use_itself(statement: dict) -> None:
            entry_named(statement, ModelName.AMOUNT_GROWS)["uses_variable"].append(
                ModelName.DELIVERED
            )

        pouring = stated_pouring(profiles)

        writer_stating(profiles, suite, [changed_statement(use_itself)]).write(
            stereotype=pouring, description_slice=DescriptionViews.dynamical_model
        )

        assert suite.assess(stereotype=pouring).faults == []

    def test_an_algebraic_equation_using_the_variable_it_determines_is_refused(
        self, profiles, suite
    ):
        def use_itself(statement: dict) -> None:
            entry_named(statement, ModelName.ONSET_FROM_FILL)["uses_variable"].append(
                ModelName.ONSET
            )

        problems = refusal_of(profiles, suite, use_itself)

        assert any(
            "SelfUseOnlyInChangeShape" in problem
            and ModelName.ONSET_FROM_FILL in problem
            for problem in problems
        )

    def test_two_variables_of_one_symbol_are_refused(self, profiles, suite):
        def write_alike(statement: dict) -> None:
            entry_named(statement, ModelName.ONSET)["symbol"] = Symbol.TILT.value

        problems = refusal_of(profiles, suite, write_alike)

        assert any("UniqueSymbolShape" in problem for problem in problems)

    def test_an_equation_about_a_variable_outside_the_model_is_refused(
        self, profiles, suite
    ):
        def leave_out_of_model(statement: dict) -> None:
            entry_named(statement, ModelName.MODEL)["has_variable"].remove(
                ModelName.VISCOSITY
            )

        problems = refusal_of(profiles, suite, leave_out_of_model)

        assert any("EquationVariablesOfModelShape" in problem for problem in problems)

    def test_two_equations_determining_one_variable_are_refused(self, profiles, suite):
        def determine_the_tilt(statement: dict) -> None:
            entry_named(statement, ModelName.AMOUNT_GROWS)["determines_variable"] = (
                ModelName.TILT
            )

        problems = refusal_of(profiles, suite, determine_the_tilt)

        assert any("OneDeterminingEquationShape" in problem for problem in problems)

    def test_an_input_an_equation_determines_is_refused(self, profiles, suite):
        def determine_the_input(statement: dict) -> None:
            entry_named(statement, ModelName.ONSET_FROM_FILL)["determines_variable"] = (
                ModelName.TILT_RATE
            )

        problems = refusal_of(profiles, suite, determine_the_input)

        assert any("InputsFromOutsideShape" in problem for problem in problems)

    def test_an_equation_of_change_of_what_is_no_state_is_refused(
        self, profiles, suite
    ):
        def change_the_onset(statement: dict) -> None:
            model = entry_named(statement, ModelName.MODEL)
            model["algebraic_equation"].remove(ModelName.ONSET_FROM_FILL)
            model["evolution_equation"].append(ModelName.ONSET_FROM_FILL)

        problems = refusal_of(profiles, suite, change_the_onset)

        assert any("EquationRolesShape" in problem for problem in problems)

    def test_two_variables_at_one_position_of_a_role_are_refused(self, profiles, suite):
        def place_alike(statement: dict) -> None:
            roles = entry_named(statement, ModelName.MODEL)["has_assignment"]
            roles[1] = assignment(ModelName.DELIVERED, VariableRole.STATE, 1)

        problems = refusal_of(profiles, suite, place_alike)

        assert any("DistinctPositionsShape" in problem for problem in problems)

    def test_a_variable_given_two_roles_is_refused(self, profiles, suite):
        def give_another_role(statement: dict) -> None:
            entry_named(statement, ModelName.MODEL)["has_assignment"].append(
                assignment(ModelName.TILT, VariableRole.OUTPUT, 2)
            )

        problems = refusal_of(profiles, suite, give_another_role)

        assert any("AssignedVariablesShape" in problem for problem in problems)


# %% the questions
class TestDynamicalModelQueries:
    """
    The questions asked of the physical and dynamical model of a stereotype.
    """

    def test_the_variables_of_a_role_come_in_the_order_of_their_positions(
        self, queries, named
    ):
        assert queries.variables_in_role(role=VariableRole.STATE) == [
            named[ModelName.TILT],
            named[ModelName.DELIVERED],
        ]
        assert queries.variables_in_role(role=VariableRole.INPUT) == [
            named[ModelName.TILT_RATE]
        ]
        assert queries.variables_in_role(role=VariableRole.DISTURBANCE) == []

    def test_a_variable_is_found_by_the_quantity_it_stands_for(self, queries, named):
        assert queries.variables_standing_for(
            quantity=ParameterDefinition.FLOW_RATE
        ) == [named[ModelName.FLOW_RATE]]
        assert (
            queries.variables_standing_for(quantity=ParameterDefinition.GRIP_FORCE)
            == []
        )

    def test_a_variable_standing_for_no_quantity_is_told_apart(self, queries, named):
        assert queries.variables_without_quantity() == [named[ModelName.DISCHARGE]]

    def test_a_variable_has_the_equation_determining_it(self, queries, named):
        assert (
            queries.equation_determining(model_variable=named[ModelName.FLOW_RATE])
            is named[ModelName.FLOW_FOLLOWS_TILT]
        )
        assert (
            queries.equation_determining(model_variable=named[ModelName.TILT_RATE])
            is None
        )

    def test_a_variable_follows_from_what_its_equation_uses(self, queries, named):
        flow_rate = named[ModelName.FLOW_RATE]

        assert same_fragments(
            queries.direct_inputs(model_variable=flow_rate),
            [
                named[ModelName.TILT],
                named[ModelName.ONSET],
                named[ModelName.VISCOSITY],
                named[ModelName.DISCHARGE],
            ],
        )
        assert same_fragments(
            queries.indirect_inputs(model_variable=flow_rate),
            [
                named[ModelName.TILT_RATE],
                named[ModelName.FILL],
                named[ModelName.CAPACITY],
            ],
        )

    def test_what_follows_from_a_variable_is_what_uses_it(self, queries, named):
        assert queries.variables_following_from(
            model_variable=named[ModelName.TILT]
        ) == [named[ModelName.FLOW_RATE]]

    def test_what_no_equation_determines_comes_from_outside_the_model(
        self, queries, named
    ):
        assert same_fragments(
            queries.independent_variables(),
            [
                named[ModelName.TILT_RATE],
                named[ModelName.VISCOSITY],
                named[ModelName.FILL],
                named[ModelName.CAPACITY],
                named[ModelName.DISCHARGE],
            ],
        )

    def test_a_quantity_has_the_property_giving_it_its_value(self, queries, named):
        capacity = named[ModelName.CAPACITY].parameter

        assert queries.properties_giving(parameter=capacity) == [
            named[ModelName.SOURCE_CAPACITY]
        ]
        assert (
            queries.properties_giving(parameter=named[ModelName.TILT].parameter) == []
        )


# %% the tools
class TestDynamicalModelTools:
    """
    The tools a model reads the physical and dynamical model by.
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

    def outcome(
        self, tool_class, tmp_path, profiles, suite, pouring, **further
    ) -> ToolOutcome:
        """
        :return: What comes of asking a tool of the class about a pouring whose causal
            view and model a language model states in that order.
        """
        knowledge = self.knowledge(
            tmp_path,
            profiles,
            suite,
            [causal_statement(), statement_representing(pouring)],
        )
        return tool_class(profiles=profiles, knowledge=knowledge).run(
            arguments={GeneralKnowledgeInputKey.ACTION: ActionName.POURING, **further}
        )

    def asked(self, tool_class, tmp_path, profiles, suite, pouring, **further) -> dict:
        """
        :return: What a tool of the class answers about that pouring.
        """
        outcome = self.outcome(
            tool_class, tmp_path, profiles, suite, pouring, **further
        )
        assert not outcome.is_error
        return outcome.content

    def test_there_is_one_tool_per_definition_file(self, tmp_path, profiles, suite):
        tools = DynamicalModelToolCatalogue(
            knowledge=self.knowledge(tmp_path, profiles, suite, [])
        ).tools()

        assert [tool.definition_file for tool in tools] == list(DynamicalModelToolFile)
        assert [tool.definition.name for tool in tools] == [
            tool_file.stem for tool_file in DynamicalModelToolFile
        ]

    def test_the_variables_come_by_their_role_with_what_the_model_represents(
        self, tmp_path, profiles, suite, pouring, named
    ):
        answered = self.asked(
            DescribeDynamicalModel, tmp_path, profiles, suite, pouring
        )

        tilt, delivered = answered[DynamicalModelResultKey.STATES]
        assert tilt[GradedValueKey.VALUE] == Symbol.TILT
        assert tilt[GradedValueKey.GRADE] == EvidenceGrade.GENERATED.value
        assert tilt[DynamicalModelResultKey.QUANTITY] == quantity_name(
            ParameterDefinition.POURING_TILT_ANGLE
        )
        assert tilt[DynamicalModelResultKey.PYTHON_FIELD] == (
            ParameterDefinition.POURING_TILT_ANGLE.field_links[
                0
            ].field.python_field_name
        )
        assert delivered[GradedValueKey.VALUE] == Symbol.DELIVERED
        assert [
            in_role[GradedValueKey.VALUE]
            for in_role in answered[DynamicalModelResultKey.INPUTS]
        ] == [Symbol.TILT_RATE]
        assert answered[DynamicalModelResultKey.DISTURBANCES] == []
        assert [
            in_role[GradedValueKey.VALUE]
            for in_role in answered[DynamicalModelResultKey.CONSTANTS]
        ] == [Symbol.VISCOSITY]
        assert answered[DynamicalModelResultKey.REPRESENTS] == [
            named[CausalName.TILT_STARTS_FLOW].mechanism.label
        ]
        assert answered[DynamicalModelResultKey.ASSUMPTIONS] == [
            named[ModelName.MODEL].assumption[0].label
        ]
        assert answered[DynamicalModelResultKey.WITHOUT_QUANTITY] == [Symbol.DISCHARGE]

    def test_an_equation_comes_with_what_it_determines_and_uses(
        self, tmp_path, profiles, suite, pouring, named
    ):
        answered = self.asked(ListModelEquations, tmp_path, profiles, suite, pouring)

        by_label = {
            equation[DynamicalModelResultKey.LABEL]: equation
            for equation in answered[DynamicalModelResultKey.EQUATIONS]
        }
        stated = named[ModelName.FLOW_FOLLOWS_TILT]
        flow = by_label[stated.label]
        assert flow[GradedValueKey.VALUE] == stated.expression_text
        assert flow[DynamicalModelResultKey.KIND] == EquationKind.OUTPUT
        assert flow[DynamicalModelResultKey.DETERMINES] == {
            DynamicalModelResultKey.SYMBOL: Symbol.FLOW_RATE,
            DynamicalModelResultKey.QUANTITY: quantity_name(
                ParameterDefinition.FLOW_RATE
            ),
        }
        assert symbols(flow[DynamicalModelResultKey.USES]) == {
            Symbol.TILT,
            Symbol.ONSET,
            Symbol.VISCOSITY,
            Symbol.DISCHARGE,
        }
        assert {
            label: equation[DynamicalModelResultKey.KIND]
            for label, equation in by_label.items()
        } == {
            named[ModelName.TILT_CHANGES].label: EquationKind.CHANGE,
            named[ModelName.AMOUNT_GROWS].label: EquationKind.CHANGE,
            stated.label: EquationKind.OUTPUT,
            named[ModelName.ONSET_FROM_FILL].label: EquationKind.ALGEBRAIC,
        }
        assert symbols(answered[DynamicalModelResultKey.INDEPENDENT]) == {
            Symbol.TILT_RATE,
            Symbol.VISCOSITY,
            Symbol.FILL,
            Symbol.CAPACITY,
            Symbol.DISCHARGE,
        }

    def test_a_quantity_comes_with_what_it_follows_from_and_leads_to(
        self, tmp_path, profiles, suite, pouring, named
    ):
        answered = self.asked(
            ListQuantityDependencies,
            tmp_path,
            profiles,
            suite,
            pouring,
            **{
                DynamicalModelInputKey.QUANTITY: quantity_name(
                    ParameterDefinition.FLOW_RATE
                )
            },
        )

        (flow_rate,) = answered[DynamicalModelResultKey.VARIABLES]
        assert flow_rate[GradedValueKey.VALUE] == Symbol.FLOW_RATE
        assert (
            flow_rate[DynamicalModelResultKey.ROLE]
            == TermName(iri=VariableRole.OUTPUT.value).local_name
        )
        assert flow_rate[DynamicalModelResultKey.DETERMINED_BY] == (
            named[ModelName.FLOW_FOLLOWS_TILT].expression_text
        )
        assert symbols(flow_rate[DynamicalModelResultKey.FOLLOWS_FROM]) == {
            Symbol.TILT,
            Symbol.ONSET,
            Symbol.VISCOSITY,
            Symbol.DISCHARGE,
        }
        assert symbols(flow_rate[DynamicalModelResultKey.INDIRECTLY_FROM]) == {
            Symbol.TILT_RATE,
            Symbol.FILL,
            Symbol.CAPACITY,
        }
        assert flow_rate[DynamicalModelResultKey.LEADS_TO] == [
            {
                DynamicalModelResultKey.SYMBOL: Symbol.DELIVERED,
                DynamicalModelResultKey.QUANTITY: quantity_name(
                    ParameterDefinition.DELIVERED_AMOUNT
                ),
            }
        ]

    def test_a_quantity_the_model_does_not_involve_has_no_variable(
        self, tmp_path, profiles, suite, pouring
    ):
        answered = self.asked(
            ListQuantityDependencies,
            tmp_path,
            profiles,
            suite,
            pouring,
            **{
                DynamicalModelInputKey.QUANTITY: quantity_name(
                    ParameterDefinition.GRIP_FORCE
                )
            },
        )

        assert answered[DynamicalModelResultKey.VARIABLES] == []

    def test_a_quantity_the_action_does_not_declare_is_an_error_to_correct(
        self, tmp_path, profiles, suite, pouring
    ):
        outcome = self.outcome(
            ListQuantityDependencies,
            tmp_path,
            profiles,
            suite,
            pouring,
            **{DynamicalModelInputKey.QUANTITY: "NoSuchQuantity"},
        )

        assert outcome.is_error
        assert outcome.content[ToolErrorKey.ERROR] == QuantityNotOfAction.__name__

    def test_a_property_comes_with_its_thing_and_the_quantity_it_gives(
        self, tmp_path, profiles, suite, pouring, named
    ):
        wording = DescriptionWording(stereotype=pouring)
        stated = named[ModelName.SOURCE_CAPACITY]

        answered = self.asked(
            ListPhysicalProperties, tmp_path, profiles, suite, pouring
        )

        by_quantity = {
            described[DynamicalModelResultKey.GIVES]: described
            for described in answered[DynamicalModelResultKey.PROPERTIES]
        }
        capacity = by_quantity[quantity_name(ParameterDefinition.SOURCE_CAPACITY)]
        assert (
            capacity[GradedValueKey.VALUE]
            == TermName(iri=PropertyKind.CAPACITY.value).local_name
        )
        assert capacity[DynamicalModelResultKey.OF] == wording.entity(
            specified=stated.describes_entity
        )
        assert (
            capacity[DynamicalModelResultKey.REQUIRED_ORIGIN]
            == TermName(
                iri=ParameterDefinition.SOURCE_CAPACITY.required_origin.value
            ).local_name
        )
        assert set(by_quantity) == {
            quantity_name(ParameterDefinition.SOURCE_CAPACITY),
            quantity_name(ParameterDefinition.MATERIAL_VISCOSITY),
        }

    @pytest.mark.skipif(
        not os.environ.get("ANTHROPIC_API_KEY"),
        reason="asks a live model, which needs a key",
    )
    def test_a_live_model_writes_the_dynamical_model_of_a_pouring(
        self, profiles, suite
    ):
        pouring = stated_pouring(profiles)
        writer = SliceWriter(
            profiles=profiles,
            client=AnthropicClient(model="claude-sonnet-5-5"),
            suite=suite,
            max_repairs=3,
        )

        writer.write(
            stereotype=pouring, description_slice=DescriptionViews.dynamical_model
        )

        assert suite.assess(stereotype=pouring).faults == []
        assert DynamicalModelQueries(stereotype=pouring).model().has_equation
