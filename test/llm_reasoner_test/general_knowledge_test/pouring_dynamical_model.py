"""
The physical and dynamical model of a pouring as a model would state it: the tilt and
the delivered amount are states, the tilt rate is what the robot sets, the flow rate is
observed, the viscosity stays as it is; the flow follows from the tilt past the onset angle, which follows from how
full the source is.
"""

from __future__ import annotations

from enum import StrEnum

from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ApplicabilitySpecification,
    ConditionSpecification,
    ParameterDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.physics_control.dynamics_control import (
    DynamicalModelSpecification,
    VariableAssignment,
    VariableRole,
)
from llm_reasoner.ontology.vocabulary.generated.physics_control.physical_models import (
    ModelEquation,
    ModelVariable,
    PhysicalPropertySpecification,
    PropertyKind,
)

from .pouring_causal_model import quantity_name
from .tested_slices import RoleName, filler_names


# %% names
class ModelName(StrEnum):
    """
    The names the statement gives its model, variables, equations and properties.
    """

    MODEL = "pour_dynamics"
    """
    The dynamical model holding the variables and the equations.
    """

    TILT = "tilt"
    """
    How far the source is tilted.
    """

    TILT_RATE = "tilt_rate"
    """
    How fast the source is tilted.
    """

    FLOW_RATE = "flow_rate"
    """
    How fast the liquid flows out.
    """

    DELIVERED = "delivered"
    """
    How much liquid has reached the destination.
    """

    ONSET = "onset"
    """
    The tilt at which the liquid starts to flow.
    """

    VISCOSITY = "viscosity"
    """
    How much the liquid resists flowing.
    """

    FILL = "fill"
    """
    How much liquid the source holds at the start.
    """

    CAPACITY = "capacity"
    """
    How much liquid the source can hold.
    """

    DISCHARGE = "discharge"
    """
    A coefficient of the flow no quantity of the action names.
    """

    TILT_CHANGES = "tilt_changes"
    """
    The tilt changes at the tilt rate.
    """

    AMOUNT_GROWS = "amount_grows"
    """
    The delivered amount grows at the flow rate.
    """

    FLOW_FOLLOWS_TILT = "flow_follows_tilt"
    """
    The flow rate follows from the tilt past the onset angle.
    """

    ONSET_FROM_FILL = "onset_from_fill"
    """
    The onset angle follows from how full the source is.
    """

    SOURCE_CAPACITY = "source_capacity"
    """
    The capacity of the source gives the source capacity its value.
    """

    MATERIAL_VISCOSITY = "material_viscosity"
    """
    The viscosity of the liquid gives the material viscosity its value.
    """


class Symbol(StrEnum):
    """
    The symbols the statement writes its variables by.
    """

    TILT = "theta"
    """
    The tilt.
    """

    TILT_RATE = "omega"
    """
    The tilt rate.
    """

    FLOW_RATE = "q"
    """
    The flow rate.
    """

    DELIVERED = "V_d"
    """
    The delivered amount.
    """

    ONSET = "theta_0"
    """
    The onset angle.
    """

    VISCOSITY = "mu"
    """
    The viscosity.
    """

    FILL = "V_0"
    """
    The initial fill.
    """

    CAPACITY = "V_c"
    """
    The capacity of the source.
    """

    DISCHARGE = "c"
    """
    The discharge coefficient.
    """


# %% the parts of the statement
def model_variable(
    name: ModelName, symbol: Symbol, quantity: ParameterDefinition | None
) -> dict:
    """
    :return: A variable written by the symbol and standing for the quantity, or for
        none.
    """
    standing_for = {} if quantity is None else {"parameter": quantity_name(quantity)}
    return {
        FragmentKey.IDENTIFIER: name,
        FragmentKey.TYPE: ModelVariable.__name__,
        FragmentKey.LABEL: name.replace("_", " "),
        "symbol": symbol.value,
        **standing_for,
    }


def assignment(name: ModelName, role: VariableRole, position: int) -> dict:
    """
    :return: The role of a single-number variable, written in place, at that position
        among the variables of the role.
    """
    return {
        FragmentKey.TYPE: VariableAssignment.__name__,
        "variable": name,
        "role": role.name,
        "position": position,
        "dimension": 1,
    }


def equation(
    name: ModelName, text: str, determined: ModelName, used: list[ModelName]
) -> dict:
    """
    :return: An equation of that text giving one variable from others.
    """
    return {
        FragmentKey.IDENTIFIER: name,
        FragmentKey.TYPE: ModelEquation.__name__,
        FragmentKey.LABEL: name.replace("_", " "),
        "expression_text": text,
        "expression_language": "plain text",
        "determines_variable": determined,
        "uses_variable": list(used),
    }


def physical_property(
    name: ModelName,
    role: RoleName,
    property_kind: PropertyKind,
    quantity: ParameterDefinition,
) -> dict:
    """
    :return: A property of that kind of what fills the role, giving the quantity its
        value.
    """
    return {
        FragmentKey.IDENTIFIER: name,
        FragmentKey.TYPE: PhysicalPropertySpecification.__name__,
        FragmentKey.LABEL: name.replace("_", " "),
        "describes_entity": filler_names()[role],
        "property_kind": property_kind.name,
        "value_parameter": quantity_name(quantity),
    }


# %% the statement
def dynamical_model_statement(represented_mechanism: str | None = None) -> dict:
    """
    :param represented_mechanism: The name of a mechanism of the causal view the
        description holds already, where the model is to name one it represents.
    :return: A statement of a pouring's physical and dynamical model that holds
        together.
    """
    represented = (
        {}
        if represented_mechanism is None
        else {"realizes_mechanism": [represented_mechanism]}
    )
    return {
        FragmentKey.FRAGMENTS: [
            {
                FragmentKey.IDENTIFIER: ModelName.MODEL,
                FragmentKey.TYPE: DynamicalModelSpecification.__name__,
                FragmentKey.LABEL: "tilting a container until its liquid flows out",
                "has_variable": [
                    ModelName.TILT,
                    ModelName.TILT_RATE,
                    ModelName.FLOW_RATE,
                    ModelName.DELIVERED,
                    ModelName.ONSET,
                    ModelName.VISCOSITY,
                    ModelName.FILL,
                    ModelName.CAPACITY,
                    ModelName.DISCHARGE,
                ],
                "has_assignment": [
                    assignment(ModelName.TILT, VariableRole.STATE, 1),
                    assignment(ModelName.DELIVERED, VariableRole.STATE, 2),
                    assignment(ModelName.TILT_RATE, VariableRole.INPUT, 1),
                    assignment(ModelName.FLOW_RATE, VariableRole.OUTPUT, 1),
                    assignment(ModelName.VISCOSITY, VariableRole.CONSTANT, 1),
                ],
                "algebraic_equation": [ModelName.ONSET_FROM_FILL],
                "evolution_equation": [
                    ModelName.TILT_CHANGES,
                    ModelName.AMOUNT_GROWS,
                ],
                "output_equation": [ModelName.FLOW_FOLLOWS_TILT],
                "assumption": [
                    {
                        FragmentKey.TYPE: ConditionSpecification.__name__,
                        FragmentKey.LABEL: "the liquid flows freely",
                    }
                ],
                "has_applicability": [
                    {
                        FragmentKey.TYPE: ApplicabilitySpecification.__name__,
                        FragmentKey.LABEL: "for a liquid in an open container",
                    }
                ],
                **represented,
            },
            model_variable(
                ModelName.TILT, Symbol.TILT, ParameterDefinition.POURING_TILT_ANGLE
            ),
            model_variable(
                ModelName.TILT_RATE, Symbol.TILT_RATE, ParameterDefinition.TILT_RATE
            ),
            model_variable(
                ModelName.FLOW_RATE, Symbol.FLOW_RATE, ParameterDefinition.FLOW_RATE
            ),
            model_variable(
                ModelName.DELIVERED,
                Symbol.DELIVERED,
                ParameterDefinition.DELIVERED_AMOUNT,
            ),
            model_variable(
                ModelName.ONSET,
                Symbol.ONSET,
                ParameterDefinition.FLOW_ONSET_TILT_ANGLE,
            ),
            model_variable(
                ModelName.VISCOSITY,
                Symbol.VISCOSITY,
                ParameterDefinition.MATERIAL_VISCOSITY,
            ),
            model_variable(
                ModelName.FILL, Symbol.FILL, ParameterDefinition.SOURCE_INITIAL_FILL
            ),
            model_variable(
                ModelName.CAPACITY,
                Symbol.CAPACITY,
                ParameterDefinition.SOURCE_CAPACITY,
            ),
            model_variable(ModelName.DISCHARGE, Symbol.DISCHARGE, None),
            equation(
                ModelName.TILT_CHANGES,
                f"d {Symbol.TILT} / dt = {Symbol.TILT_RATE}",
                ModelName.TILT,
                [ModelName.TILT_RATE],
            ),
            equation(
                ModelName.AMOUNT_GROWS,
                f"d {Symbol.DELIVERED} / dt = {Symbol.FLOW_RATE}",
                ModelName.DELIVERED,
                [ModelName.FLOW_RATE],
            ),
            equation(
                ModelName.FLOW_FOLLOWS_TILT,
                f"{Symbol.FLOW_RATE} = {Symbol.DISCHARGE} * "
                f"({Symbol.TILT} - {Symbol.ONSET}) / {Symbol.VISCOSITY}",
                ModelName.FLOW_RATE,
                [
                    ModelName.TILT,
                    ModelName.ONSET,
                    ModelName.VISCOSITY,
                    ModelName.DISCHARGE,
                ],
            ),
            equation(
                ModelName.ONSET_FROM_FILL,
                f"{Symbol.ONSET} = arccos({Symbol.FILL} / {Symbol.CAPACITY})",
                ModelName.ONSET,
                [ModelName.FILL, ModelName.CAPACITY],
            ),
            physical_property(
                ModelName.SOURCE_CAPACITY,
                RoleName.SOURCE,
                PropertyKind.CAPACITY,
                ParameterDefinition.SOURCE_CAPACITY,
            ),
            physical_property(
                ModelName.MATERIAL_VISCOSITY,
                RoleName.THEME,
                PropertyKind.VISCOSITY,
                ParameterDefinition.MATERIAL_VISCOSITY,
            ),
        ]
    }
