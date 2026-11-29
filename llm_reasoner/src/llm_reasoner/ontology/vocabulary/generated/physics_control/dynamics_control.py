"""
An action as a dynamical system: a physical model whose variables are states that change over time, inputs the agent sets, outputs that can be observed, disturbances from outside and constants, with the equations of change of the states and the equations giving the outputs; and the description of a controller over such a model. A description to be tested; it establishes neither controllability nor fidelity.

Generated from ``dynamics-control.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
from llm_reasoner.ontology.vocabulary.generated.structure import conditions_outcomes
from llm_reasoner.ontology.vocabulary.generated.planning import objectives_tradeoffs
from llm_reasoner.ontology.vocabulary.generated.physics_control import physical_models
from llm_reasoner.ontology.vocabulary.properties import ObjectPropertyDescriptor
from llm_reasoner.ontology.vocabulary.terms import (
    ClassTerm,
    ComplementOf,
    ConceptReference,
    DescriptionEntity,
    EnumeratedClass,
    ExecutedActionClass,
    ExecutedActionField,
    ExternalIndividual,
    FieldExclusion,
    FieldLink,
    FieldLinkKind,
    IntersectionOf,
    NamedClass,
    OpenValuePartition,
    PropertyRestriction,
    PropertyTerm,
    Quantifier,
    UnionOf,
)

# %% value partitions


class ControllerKind(OpenValuePartition):
    """
    Conceptual controller family.
    """

    FEEDBACK_CONTROL = (
        "http://aicor.knowledge/ontologies/dynamics-control.owl#FeedbackControl"
    )
    """
    Feedback Control
    """

    MODEL_PREDICTIVE_CONTROL = (
        "http://aicor.knowledge/ontologies/dynamics-control.owl#ModelPredictiveControl"
    )
    """
    Model Predictive Control
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            ControllerKind.FEEDBACK_CONTROL: "http://aicor.knowledge/ontologies/dynamics-control.owl",
            ControllerKind.MODEL_PREDICTIVE_CONTROL: "http://aicor.knowledge/ontologies/dynamics-control.owl",
        }[self]


class VariableRole(OpenValuePartition):
    """
    What a variable is to a dynamical system: a state, an input, an output, a disturbance or a constant.
    """

    CONSTANT = "http://aicor.knowledge/ontologies/dynamics-control.owl#Constant"
    """
    A variable that keeps one value while the action runs, such as a property of a thing or a setting given beforehand.
    """

    DISTURBANCE = "http://aicor.knowledge/ontologies/dynamics-control.owl#Disturbance"
    """
    A variable acting on the system from outside while the action runs, which the agent does not set and which may change.
    """

    INPUT = "http://aicor.knowledge/ontologies/dynamics-control.owl#Input"
    """
    A variable the agent sets to steer the system.
    """

    OUTPUT = "http://aicor.knowledge/ontologies/dynamics-control.owl#Output"
    """
    A variable that can be observed and that the action is judged or monitored by.
    """

    STATE = "http://aicor.knowledge/ontologies/dynamics-control.owl#State"
    """
    A variable that holds what the system has become so far and changes over time.
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            VariableRole.CONSTANT: "http://aicor.knowledge/ontologies/dynamics-control.owl",
            VariableRole.DISTURBANCE: "http://aicor.knowledge/ontologies/dynamics-control.owl",
            VariableRole.INPUT: "http://aicor.knowledge/ontologies/dynamics-control.owl",
            VariableRole.OUTPUT: "http://aicor.knowledge/ontologies/dynamics-control.owl",
            VariableRole.STATE: "http://aicor.knowledge/ontologies/dynamics-control.owl",
        }[self]


# %% classes


@dataclass(eq=False, kw_only=True)
class AdaptationSpecification(action_description_core.ActionComponent):
    """
    Proposal for updating an existing model parameter under a validity condition.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#AdaptationSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#validWhen",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/dynamics-control.owl#updatesParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    valid_when: action_description_core.ConditionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#validWhen",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    Condition under which it is valid.
    """

    updates_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#updatesParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Parameter to estimate or update.
    """


@dataclass(eq=False, kw_only=True)
class ControllerSpecification(action_description_core.ControlSpecification):
    """
    Controller design description; no executable controller or stability guarantee.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#ControllerSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/dynamics-control.owl#controllerKind",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/dynamics-control.owl#ControllerKind"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/dynamics-control.owl#controlsModel",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/dynamics-control.owl#DynamicalModelSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/dynamics-control.owl#objectiveSet",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#ObjectiveSet"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/dynamics-control.owl#samplingPeriod",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    controller_kind: ControllerKind | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#controllerKind",
            functional=True,
        ).as_dict(),
    )
    """
    Declared controller family.
    """

    controls_model: DynamicalModelSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#controlsModel",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/dynamics-control.owl#DynamicalModelSpecification",
        ).as_dict(),
    )
    """
    Model used by this proposed controller.
    """

    has_adaptation: list[AdaptationSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#hasAdaptation",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/dynamics-control.owl#AdaptationSpecification",
        ).as_dict(),
    )
    """
    Proposed parameter adaptation.
    """

    input_constraint: list[action_description_core.ConstraintSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#inputConstraint",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConstraintSpecification",
        ).as_dict(),
    )
    """
    Input constraint specification.
    """

    objective_set: objectives_tradeoffs.ObjectiveSet | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#objectiveSet",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#ObjectiveSet",
        ).as_dict(),
    )
    """
    Objective and hard-constraint configuration.
    """

    prediction_horizon: list[action_description_core.ParameterSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#predictionHorizon",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Optional time parameter.
    """

    sampling_period: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#samplingPeriod",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Time parameter; no numeric default.
    """

    state_constraint: list[action_description_core.ConstraintSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#stateConstraint",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConstraintSpecification",
        ).as_dict(),
    )
    """
    State constraint specification.
    """


@dataclass(eq=False, kw_only=True)
class DynamicalModelSpecification(physical_models.PhysicalModelSpecification):
    """
    A physical model read as a dynamical system: which of its variables are states, inputs, outputs, disturbances and constants, which equations give the change of the states, which the outputs, and which hold at one time. It establishes neither controllability nor fidelity.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#DynamicalModelSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/dynamics-control.owl#hasAssignment",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/dynamics-control.owl#VariableAssignment"
                    ),
                ),
            ),
            definition=None,
        )

    algebraic_equation: list[physical_models.ModelEquation] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#algebraicEquation",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/physical-models.owl#ModelEquation",
        ).as_dict(),
    )
    """
    An equation holding at one time: it gives one variable from others, with no change over time and no output of the system.
    """

    describes_plant: list[physical_models.PhysicalModelSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#describesPlant",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/physical-models.owl#PhysicalModelSpecification",
        ).as_dict(),
    )
    """
    Existing physical model refined by this dynamic specification.
    """

    evolution_equation: list[physical_models.ModelEquation] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#evolutionEquation",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/physical-models.owl#ModelEquation",
        ).as_dict(),
    )
    """
    An equation of change: it gives how a state variable changes over time from the variables it uses, which may include that state itself.
    """

    has_assignment: list[VariableAssignment] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#hasAssignment",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/dynamics-control.owl#VariableAssignment",
        ).as_dict(),
    )
    """
    The role one of the model's variables plays in the system.
    """

    output_equation: list[physical_models.ModelEquation] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#outputEquation",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/physical-models.owl#ModelEquation",
        ).as_dict(),
    )
    """
    An equation giving an output variable from the states and inputs.
    """


@dataclass(eq=False, kw_only=True)
class VariableAssignment(action_description_core.ActionComponent):
    """
    The role a variable of a model plays in the system, with its place among the variables of that role and how many numbers it consists of.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#VariableAssignment",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/dynamics-control.owl#dimension",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://www.w3.org/2001/XMLSchema#positiveInteger"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/dynamics-control.owl#position",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://www.w3.org/2001/XMLSchema#positiveInteger"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/dynamics-control.owl#role",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/dynamics-control.owl#VariableRole"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/dynamics-control.owl#variable",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/physical-models.owl#ModelVariable"
                    ),
                ),
            ),
            definition=None,
        )

    dimension: int | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#dimension",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#positiveInteger",
        ).as_dict(),
    )
    """
    How many numbers the variable consists of: one for a single number.
    """

    position: int | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#position",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#positiveInteger",
        ).as_dict(),
    )
    """
    The place of the variable among the variables of the same role, counted from one.
    """

    role: VariableRole | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#role",
            functional=True,
        ).as_dict(),
    )
    """
    The role the variable plays: state, input, output, disturbance or constant.
    """

    variable: physical_models.ModelVariable | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/dynamics-control.owl#variable",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/physical-models.owl#ModelVariable",
        ).as_dict(),
    )
    """
    The variable of the model given the role.
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class AlgebraicEquationProperty(physical_models.HasEquationProperty):
    """
    An equation holding at one time: it gives one variable from others, with no change over time and no output of the system.
    """


@dataclass(kw_only=True, eq=False)
class ControlsModelProperty(ObjectPropertyDescriptor):
    """
    Model used by this proposed controller.
    """


@dataclass(kw_only=True, eq=False)
class DescribesPlantProperty(ObjectPropertyDescriptor):
    """
    Existing physical model refined by this dynamic specification.
    """


@dataclass(kw_only=True, eq=False)
class EvolutionEquationProperty(physical_models.HasEquationProperty):
    """
    An equation of change: it gives how a state variable changes over time from the variables it uses, which may include that state itself.
    """


@dataclass(kw_only=True, eq=False)
class HasAdaptationProperty(ObjectPropertyDescriptor):
    """
    Proposed parameter adaptation.
    """


@dataclass(kw_only=True, eq=False)
class HasAssignmentProperty(ObjectPropertyDescriptor):
    """
    The role one of the model's variables plays in the system.
    """


@dataclass(kw_only=True, eq=False)
class InputConstraintProperty(ObjectPropertyDescriptor):
    """
    Input constraint specification.
    """


@dataclass(kw_only=True, eq=False)
class ObjectiveSetProperty(ObjectPropertyDescriptor):
    """
    Objective and hard-constraint configuration.
    """


@dataclass(kw_only=True, eq=False)
class OutputEquationProperty(physical_models.HasEquationProperty):
    """
    An equation giving an output variable from the states and inputs.
    """


@dataclass(kw_only=True, eq=False)
class PredictionHorizonProperty(ObjectPropertyDescriptor):
    """
    Optional time parameter.
    """


@dataclass(kw_only=True, eq=False)
class SamplingPeriodProperty(ObjectPropertyDescriptor):
    """
    Time parameter; no numeric default.
    """


@dataclass(kw_only=True, eq=False)
class StateConstraintProperty(ObjectPropertyDescriptor):
    """
    State constraint specification.
    """


@dataclass(kw_only=True, eq=False)
class UpdatesParameterProperty(ObjectPropertyDescriptor):
    """
    Parameter to estimate or update.
    """


@dataclass(kw_only=True, eq=False)
class VariableProperty(ObjectPropertyDescriptor):
    """
    The variable of the model given the role.
    """


# %% descriptor attachments

AdaptationSpecification.valid_when = conditions_outcomes.ValidWhenProperty(
    domain=AdaptationSpecification, field_name="valid_when"
)
DynamicalModelSpecification.algebraic_equation = AlgebraicEquationProperty(
    domain=DynamicalModelSpecification, field_name="algebraic_equation"
)
ControllerSpecification.controls_model = ControlsModelProperty(
    domain=ControllerSpecification, field_name="controls_model"
)
DynamicalModelSpecification.describes_plant = DescribesPlantProperty(
    domain=DynamicalModelSpecification, field_name="describes_plant"
)
DynamicalModelSpecification.evolution_equation = EvolutionEquationProperty(
    domain=DynamicalModelSpecification, field_name="evolution_equation"
)
ControllerSpecification.has_adaptation = HasAdaptationProperty(
    domain=ControllerSpecification, field_name="has_adaptation"
)
DynamicalModelSpecification.has_assignment = HasAssignmentProperty(
    domain=DynamicalModelSpecification, field_name="has_assignment"
)
ControllerSpecification.input_constraint = InputConstraintProperty(
    domain=ControllerSpecification, field_name="input_constraint"
)
ControllerSpecification.objective_set = ObjectiveSetProperty(
    domain=ControllerSpecification, field_name="objective_set"
)
DynamicalModelSpecification.output_equation = OutputEquationProperty(
    domain=DynamicalModelSpecification, field_name="output_equation"
)
ControllerSpecification.prediction_horizon = PredictionHorizonProperty(
    domain=ControllerSpecification, field_name="prediction_horizon"
)
ControllerSpecification.sampling_period = SamplingPeriodProperty(
    domain=ControllerSpecification, field_name="sampling_period"
)
ControllerSpecification.state_constraint = StateConstraintProperty(
    domain=ControllerSpecification, field_name="state_constraint"
)
AdaptationSpecification.updates_parameter = UpdatesParameterProperty(
    domain=AdaptationSpecification, field_name="updates_parameter"
)
VariableAssignment.variable = VariableProperty(
    domain=VariableAssignment, field_name="variable"
)
