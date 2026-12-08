"""
The views of an action a description is written in, each a slice a language model
writes in one asking.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration

from llm_reasoner.general_knowledge.description.slices import (
    DescriptionSlice,
    ExtendedFields,
    SlicePart,
)
from llm_reasoner.ontology.vocabulary.generated.causality.causal_mechanisms import (
    CausalLink,
    CausalModel,
    EnablingCondition,
    InterventionSpecification,
    MechanismSpecification,
    SuppressionSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ApplicabilitySpecification,
    CapabilityRequirement,
    ConditionSpecification,
    ConstraintSpecification,
    EntitySpecification,
    FailureCriterion,
    GoalSpecification,
    PhaseSpecification,
    PreconditionSpecification,
    SuccessCriterion,
)
from llm_reasoner.ontology.vocabulary.generated.integrations.diagnostic_causal_bridge import (
    DiagnosticCausalAssociation,
)
from llm_reasoner.ontology.vocabulary.generated.observation.sensorimotor_events import (
    ControlPointSpecification,
    EventBoundarySpecification,
    MismatchSpecification,
    SensoryExpectation,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.force_dynamics import (
    ForceDynamicDescription,
    ForceParticipant,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.frame_perspective import (
    FrameDefinition,
    SlotDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.image_schemas import (
    ContactSchema,
    ContainmentSchema,
    ImageSchemaDescription,
    PathElement,
    SourcePathGoalSchema,
    SupportSchema,
)
from llm_reasoner.ontology.vocabulary.generated.physics_control.dynamics_control import (
    DynamicalModelSpecification,
    VariableAssignment,
)
from llm_reasoner.ontology.vocabulary.generated.physics_control.physical_models import (
    ModelEquation,
    ModelVariable,
    PhysicalPropertySpecification,
)
from llm_reasoner.ontology.vocabulary.generated.planning.failure_diagnosis import (
    DiagnosticHypothesis,
    FailureProfile,
    FailureSpecification,
    RecoveryOption,
)
from llm_reasoner.ontology.vocabulary.generated.planning.objectives_tradeoffs import (
    ObjectiveSet,
    ObjectiveTerm,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    AtomicCondition,
    Comparison,
    Conjunction,
    Disjunction,
    Negation,
    OutcomeSpecification,
    ParameterReference,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    ArgumentBinding,
    RelationPattern,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    FailedTerminalPhase,
    FailureTransition,
    PhaseStructure,
    RecoveryTransition,
)


# %% names
class ViewName(StrEnum):
    """
    The views of an action a description is written in.
    """

    PHASES = "phases"
    """
    How the action is controlled through its phases.
    """

    FORCE_DYNAMICS = "force_dynamics"
    """
    How the things of the action stand to one another with respect to force.
    """

    IMAGE_SCHEMAS = "image_schemas"
    """
    The spatial patterns the action is understood through.
    """

    CAUSAL_MODEL = "causal_model"
    """
    How what the robot does brings about what follows from it.
    """

    GOALS_AND_OBJECTIVES = "goals_and_objectives"
    """
    What the action is for, when it counts as done, and what it is to do well.
    """

    FAILURE_AND_RECOVERY = "failure_and_recovery"
    """
    How the action can go wrong, why, and what can be done about it.
    """

    DYNAMICAL_MODEL = "dynamical_model"
    """
    The action as a physical system that changes over time.
    """

    FRAME = "frame"
    """
    The action as a stereotype with slots and what is assumed for them.
    """


class ViewBriefFile(PathEnumeration):
    """
    The files telling a model what each view is.
    """

    PHASES = Path(__file__).parent / "prompts" / "phase_view_brief.md"
    """
    What the phase view is and which parts it is stated in.
    """

    FORCE_DYNAMICS = Path(__file__).parent / "prompts" / "force_dynamics_view_brief.md"
    """
    What the force-dynamic view is and which parts it is stated in.
    """

    IMAGE_SCHEMAS = Path(__file__).parent / "prompts" / "image_schema_view_brief.md"
    """
    What the image-schema view is and which parts it is stated in.
    """

    CAUSAL_MODEL = Path(__file__).parent / "prompts" / "causal_view_brief.md"
    """
    What the causal view is and which parts it is stated in.
    """

    GOALS_AND_OBJECTIVES = Path(__file__).parent / "prompts" / "goal_view_brief.md"
    """
    What the view of goals and objectives is and which parts it is stated in.
    """

    FAILURE_AND_RECOVERY = Path(__file__).parent / "prompts" / "failure_view_brief.md"
    """
    What the view of failure and recovery is and which parts it is stated in.
    """

    DYNAMICAL_MODEL = (
        Path(__file__).parent / "prompts" / "dynamical_model_view_brief.md"
    )
    """
    What the physical and dynamical model is and which parts it is stated in.
    """

    FRAME = Path(__file__).parent / "prompts" / "frame_view_brief.md"
    """
    What the frame of an action is and which parts it is stated in.
    """


class DescriptionFieldOfView(StrEnum):
    """
    The fields of a description the views fill, and the fields of the fragments it
    holds already that they give.
    """

    PHASE_STRUCTURE = "has_phase_structure"
    """
    The graph of the action's phases and transitions.
    """

    EVENT_BOUNDARY = "has_event_boundary"
    """
    The events the action's phases end at.
    """

    CONTROL_POINT = "has_control_point"
    """
    The points where what is sensed is compared with what is expected.
    """

    PERSPECTIVE = "has_perspective"
    """
    The perspectives the action is seen from, such as its force dynamics.
    """

    CAUSAL_MODEL = "has_causal_model"
    """
    How the action brings about what follows from it.
    """

    GOAL = "has_goal"
    """
    What the action is meant to bring about.
    """

    PRECONDITION = "has_precondition"
    """
    What has to hold before the action starts.
    """

    SUCCESS_CRITERION = "has_success_criterion"
    """
    What the action's success is judged by.
    """

    FAILURE_CRITERION = "has_failure_criterion"
    """
    What the action's failure is recognised by.
    """

    OUTCOME = "has_outcome"
    """
    The change the action brings about, from before to after.
    """

    CONSTRAINT = "has_constraint"
    """
    What has to hold while the action is carried out.
    """

    OBJECTIVE_SET = "has_objective_set"
    """
    What the action is to do well, and how that is weighed.
    """

    FAILURE_PROFILE = "has_failure_profile"
    """
    The ways the action can fail, their proposed causes and the responses to them.
    """

    PHYSICAL_PROPERTY = "has_physical_property"
    """
    The physical properties of the action's things that give its quantities values.
    """

    PHYSICAL_MODEL = "has_physical_model"
    """
    The models of what happens physically in the action.
    """

    NARROWING = "has_narrowing"
    """
    What a description sets aside of the description of the action in general.
    """

    ENTRY_CONDITION = "entry_condition"
    """
    What holds on entering a phase.
    """

    EXIT_CONDITION = "exit_condition"
    """
    What holds for leaving a phase.
    """

    INVARIANT_CONDITION = "invariant_condition"
    """
    What holds throughout a phase.
    """

    EXPECTED_OUTCOME = "expected_outcome"
    """
    What a phase is expected to bring about.
    """


class FieldOutsideView(StrEnum):
    """
    The fields a view leaves out of what a model is shown, since they belong to other
    views or to no stereotype.
    """

    CAPABILITY = "requires_capability"
    """
    The abilities a fragment needs, which the view states only where they are required.
    """

    STAGE_ROLE = "stage_role"
    """
    The part a phase plays in a journey.
    """

    EXPRESSION_LANGUAGE = "expression_language"
    """
    The language a condition is written out in as text.
    """

    LEXICAL_EXPRESSION = "lexical_expression"
    """
    A condition written out as text.
    """

    REQUIRED_MINIMUM = "required_minimum"
    """
    The least value an ability has to reach.
    """

    REQUIRED_PROPERTY_KIND = "required_property_kind"
    """
    The kind of property an ability is measured by.
    """

    REQUIRED_UNIT = "required_unit"
    """
    The unit an ability is measured in.
    """

    OBJECTIVE_DIRECTION = "objective_direction"
    """
    The direction of an objective written out as text.
    """

    PRIORITY = "priority"
    """
    The precedence of an objective outside an objective set.
    """

    SUPPORTING_EVIDENCE = "supporting_evidence"
    """
    What was observed in favour of a proposed cause.
    """

    REFUTING_EVIDENCE = "refuting_evidence"
    """
    What was observed against a proposed cause.
    """

    RECOVERY_STRATEGY = "uses_strategy"
    """
    The steps a recovery is carried out in.
    """

    MODEL_ARTIFACT = "has_artifact"
    """
    The solver or geometry file a model is implemented by.
    """

    REFINED_MODEL = "describes_plant"
    """
    Another model a dynamical model refines.
    """

    PARENT_FRAME = "parent_frame"
    """
    The more general frame a frame specialises.
    """

    FILLER_FRAME = "filler_frame"
    """
    The frame describing each filler of a slot, which only a view of an activity states.
    """

    OVERRIDE_REASON = "override_reason"
    """
    Why a frame changes a slot, which only a view of an activity in one home states.
    """

    SLOT_OVERRIDE = "has_override"
    """
    What a frame changes of the slots it takes over.
    """

    SLOT_MAPPING = "has_mapping"
    """
    The path of properties a slot's value is read by.
    """

    DEFAULT_LITERAL = "default_literal"
    """
    A plain value assumed for a slot, which would be a guessed number.
    """

    REPLACEMENT_LITERAL = "replacement_literal"
    """
    A plain value a frame assumes in place of its parent's, which would be a guessed
    number.
    """


# %% the views
@dataclass(frozen=True, kw_only=True)
class DescriptionViews:
    """
    The slices the views of an action are written by.
    """

    @classproperty
    def every_view(cls) -> tuple[DescriptionSlice, ...]:
        """
        Every view a description is written in, in the order :class:`ViewName` lists
        them.
        """
        return (
            cls.phases,
            cls.force_dynamics,
            cls.image_schemas,
            cls.causal_model,
            cls.goals_and_objectives,
            cls.failure_and_recovery,
            cls.dynamical_model,
            cls.frame,
        )

    @classproperty
    def condition_classes(cls) -> tuple[type, ...]:
        """
        The classes a condition is written out in: relations that hold of entities,
        comparisons between quantities, and their combinations.
        """
        return (
            AtomicCondition,
            Negation,
            Conjunction,
            Disjunction,
            Comparison,
            ParameterReference,
            RelationPattern,
            ArgumentBinding,
            EntitySpecification,
        )

    @classproperty
    def phases(cls) -> DescriptionSlice:
        """
        The phase view, after Flanagan, Bowman and Johansson (2006): the phases with
        the mechanical event each ends at, what is sensed at those events, and what a
        mismatch leads to.
        """
        return DescriptionSlice(
            name=ViewName.PHASES,
            brief=ViewBriefFile.PHASES.read_text().strip(),
            parts=(
                SlicePart(
                    description_field=DescriptionFieldOfView.PHASE_STRUCTURE,
                    required_classes=(PhaseStructure,),
                ),
                SlicePart(
                    description_field=DescriptionFieldOfView.EVENT_BOUNDARY,
                    required_classes=(EventBoundarySpecification,),
                ),
                SlicePart(
                    description_field=DescriptionFieldOfView.CONTROL_POINT,
                    required_classes=(ControlPointSpecification,),
                ),
            ),
            stated_classes=(
                PhaseStructure,
                EventBoundarySpecification,
                RecoveryTransition,
                FailureTransition,
                FailedTerminalPhase,
                ControlPointSpecification,
                SensoryExpectation,
                MismatchSpecification,
                CapabilityRequirement,
                ConditionSpecification,
                OutcomeSpecification,
                *cls.condition_classes,
            ),
            extended_fields=(
                ExtendedFields(
                    fragment_class=PhaseSpecification,
                    field_names=(
                        DescriptionFieldOfView.ENTRY_CONDITION,
                        DescriptionFieldOfView.EXIT_CONDITION,
                        DescriptionFieldOfView.INVARIANT_CONDITION,
                        DescriptionFieldOfView.EXPECTED_OUTCOME,
                    ),
                ),
            ),
            left_out_fields=tuple(FieldOutsideView),
        )

    @classproperty
    def force_dynamics(cls) -> DescriptionSlice:
        """
        The force-dynamic view, after Talmy (1988): for each opposition that matters
        to the action, which thing tends toward what, which opposes it, which prevails
        and what comes of it, in which phases.
        """
        return DescriptionSlice(
            name=ViewName.FORCE_DYNAMICS,
            brief=ViewBriefFile.FORCE_DYNAMICS.read_text().strip(),
            parts=(
                SlicePart(
                    description_field=DescriptionFieldOfView.PERSPECTIVE,
                    required_classes=(ForceDynamicDescription,),
                ),
            ),
            stated_classes=(
                ForceDynamicDescription,
                ForceParticipant,
                ApplicabilitySpecification,
                *cls.condition_classes,
            ),
            left_out_fields=tuple(FieldOutsideView),
        )

    @classproperty
    def image_schemas(cls) -> DescriptionSlice:
        """
        The image-schema view, after Johnson (1987) and Lakoff (1987): what is inside
        what, what rests on what, what touches what and along which path a thing
        moves, each in the phases it holds in.
        """
        return DescriptionSlice(
            name=ViewName.IMAGE_SCHEMAS,
            brief=ViewBriefFile.IMAGE_SCHEMAS.read_text().strip(),
            parts=(
                SlicePart(
                    description_field=DescriptionFieldOfView.PERSPECTIVE,
                    required_classes=(ImageSchemaDescription,),
                ),
            ),
            stated_classes=(
                ContainmentSchema,
                SourcePathGoalSchema,
                SupportSchema,
                ContactSchema,
                PathElement,
                EntitySpecification,
            ),
            left_out_fields=tuple(FieldOutsideView),
        )

    @classproperty
    def causal_model(cls) -> DescriptionSlice:
        """
        The causal view: the chains of cause and effect from what the robot does to
        what comes of it in the world, each link through a mechanism, and what is done
        to keep an unwanted effect from coming about.
        """
        return DescriptionSlice(
            name=ViewName.CAUSAL_MODEL,
            brief=ViewBriefFile.CAUSAL_MODEL.read_text().strip(),
            parts=(
                SlicePart(
                    description_field=DescriptionFieldOfView.CAUSAL_MODEL,
                    required_classes=(CausalModel,),
                ),
            ),
            stated_classes=(
                CausalModel,
                CausalLink,
                MechanismSpecification,
                EnablingCondition,
                SuppressionSpecification,
                InterventionSpecification,
                OutcomeSpecification,
                ConditionSpecification,
                ApplicabilitySpecification,
                *cls.condition_classes,
            ),
            left_out_fields=tuple(FieldOutsideView),
        )

    @classproperty
    def goals_and_objectives(cls) -> DescriptionSlice:
        """
        The view of goals and objectives: what the action is meant to bring about,
        what has to hold before and while it is carried out, what its success and its
        failure are judged by, and what it is to do well at the expense of what.
        """
        return DescriptionSlice(
            name=ViewName.GOALS_AND_OBJECTIVES,
            brief=ViewBriefFile.GOALS_AND_OBJECTIVES.read_text().strip(),
            parts=(
                SlicePart(
                    description_field=DescriptionFieldOfView.GOAL,
                    required_classes=(GoalSpecification,),
                ),
                SlicePart(
                    description_field=DescriptionFieldOfView.PRECONDITION,
                    required_classes=(PreconditionSpecification,),
                ),
                SlicePart(
                    description_field=DescriptionFieldOfView.SUCCESS_CRITERION,
                    required_classes=(SuccessCriterion,),
                ),
                SlicePart(
                    description_field=DescriptionFieldOfView.FAILURE_CRITERION,
                    required_classes=(FailureCriterion,),
                ),
                SlicePart(
                    description_field=DescriptionFieldOfView.OUTCOME,
                    required_classes=(OutcomeSpecification,),
                ),
                SlicePart(
                    description_field=DescriptionFieldOfView.CONSTRAINT,
                    required_classes=(ConstraintSpecification,),
                ),
                SlicePart(
                    description_field=DescriptionFieldOfView.OBJECTIVE_SET,
                    required_classes=(ObjectiveSet,),
                ),
            ),
            stated_classes=(
                GoalSpecification,
                PreconditionSpecification,
                SuccessCriterion,
                FailureCriterion,
                OutcomeSpecification,
                ConstraintSpecification,
                ObjectiveSet,
                ObjectiveTerm,
                ConditionSpecification,
                *cls.condition_classes,
            ),
            left_out_fields=tuple(FieldOutsideView),
        )

    @classproperty
    def failure_and_recovery(cls) -> DescriptionSlice:
        """
        The view of failure and recovery: the ways the action can go wrong, what each
        is recognised by and in which phases, what may have caused it, and what is
        done about it, with the transition the action then goes on by.
        """
        return DescriptionSlice(
            name=ViewName.FAILURE_AND_RECOVERY,
            brief=ViewBriefFile.FAILURE_AND_RECOVERY.read_text().strip(),
            parts=(
                SlicePart(
                    description_field=DescriptionFieldOfView.FAILURE_PROFILE,
                    required_classes=(FailureProfile,),
                ),
            ),
            stated_classes=(
                FailureProfile,
                FailureSpecification,
                DiagnosticHypothesis,
                DiagnosticCausalAssociation,
                RecoveryOption,
                FailureCriterion,
                CapabilityRequirement,
                ConditionSpecification,
                ApplicabilitySpecification,
                *cls.condition_classes,
            ),
            left_out_fields=tuple(FieldOutsideView),
        )

    @classproperty
    def dynamical_model(cls) -> DescriptionSlice:
        """
        The physical and dynamical model: which property of which thing gives a
        quantity its value, and the action as a system of states, inputs, outputs and
        disturbances with the equations saying what follows from what.
        """
        return DescriptionSlice(
            name=ViewName.DYNAMICAL_MODEL,
            brief=ViewBriefFile.DYNAMICAL_MODEL.read_text().strip(),
            parts=(
                SlicePart(
                    description_field=DescriptionFieldOfView.PHYSICAL_PROPERTY,
                    required_classes=(PhysicalPropertySpecification,),
                ),
                SlicePart(
                    description_field=DescriptionFieldOfView.PHYSICAL_MODEL,
                    required_classes=(DynamicalModelSpecification,),
                ),
            ),
            stated_classes=(
                PhysicalPropertySpecification,
                DynamicalModelSpecification,
                ModelVariable,
                VariableAssignment,
                ModelEquation,
                ConditionSpecification,
                ApplicabilitySpecification,
                *cls.condition_classes,
            ),
            left_out_fields=tuple(FieldOutsideView),
        )

    @classproperty
    def frame(cls) -> DescriptionSlice:
        """
        The frame of the action, after Minsky (1974): its slots, what each stands
        for, which have to be filled, what is assumed for a slot when nothing is said,
        and the conditions the fillers have to meet together.
        """
        return DescriptionSlice(
            name=ViewName.FRAME,
            brief=ViewBriefFile.FRAME.read_text().strip(),
            parts=(
                SlicePart(
                    description_field=DescriptionFieldOfView.PERSPECTIVE,
                    required_classes=(FrameDefinition,),
                ),
            ),
            stated_classes=(
                FrameDefinition,
                SlotDefinition,
                ConditionSpecification,
                *cls.condition_classes,
            ),
            left_out_fields=tuple(FieldOutsideView),
        )
