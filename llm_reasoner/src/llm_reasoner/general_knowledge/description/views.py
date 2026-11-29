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
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    CapabilityRequirement,
    ConditionSpecification,
    EntitySpecification,
    PhaseSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.observation.sensorimotor_events import (
    ControlPointSpecification,
    EventBoundarySpecification,
    MismatchSpecification,
    SensoryExpectation,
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


class ViewBriefFile(PathEnumeration):
    """
    The files telling a model what each view is.
    """

    PHASES = Path(__file__).parent / "prompts" / "phase_view_brief.md"
    """
    What the phase view is and which parts it is stated in.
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


# %% the views
@dataclass(frozen=True, kw_only=True)
class DescriptionViews:
    """
    The slices the views of an action are written by.
    """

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
                AtomicCondition,
                Negation,
                Conjunction,
                Disjunction,
                Comparison,
                ParameterReference,
                RelationPattern,
                ArgumentBinding,
                OutcomeSpecification,
                EntitySpecification,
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
