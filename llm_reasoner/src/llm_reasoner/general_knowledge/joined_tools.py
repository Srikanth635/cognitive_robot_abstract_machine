"""
The tools answering about one part of an action from every view at once: what all the
views say of one phase, of one quantity, or of what fills one role, as language models
stated it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any

from llm_reasoner.general_knowledge.causal_tools import CausalAnswers
from llm_reasoner.general_knowledge.description.joined_queries import JoinedQueries
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.slices import DescriptionSlice
from llm_reasoner.general_knowledge.description.stereotype_queries import (
    StereotypeQueries,
)
from llm_reasoner.general_knowledge.description.store import KeptDescription
from llm_reasoner.general_knowledge.description.views import DescriptionViews
from llm_reasoner.general_knowledge.description_tools import (
    DescriptionViewTool,
    ViewAnswers,
)
from llm_reasoner.general_knowledge.dynamical_model_tools import (
    DynamicalModelAnswers,
    DynamicalModelInputKey,
    QuantityAskingTool,
)
from llm_reasoner.general_knowledge.exceptions import RoleNotOfAction
from llm_reasoner.general_knowledge.failure_tools import FailureAnswers
from llm_reasoner.general_knowledge.force_dynamic_tools import ForceDynamicAnswers
from llm_reasoner.general_knowledge.frame_tools import FrameAnswers
from llm_reasoner.general_knowledge.goal_tools import GoalAnswers
from llm_reasoner.general_knowledge.image_schema_tools import ImageSchemaAnswers
from llm_reasoner.general_knowledge.phase_tools import (
    DescribePhase,
    PhaseInputKey,
    PhaseViewAnswers,
)
from llm_reasoner.general_knowledge.tools import GeneralKnowledgeInputKey
from llm_reasoner.general_knowledge.view_agreement_tools import ViewAgreementAnswers
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
)
from llm_reasoner.tools import ToolOutcome


# %% names
class JoinedToolFile(PathEnumeration):
    """
    The files defining the tools answering from every view at once, each named for
    its tool.
    """

    DESCRIBE_PHASE_ACROSS_VIEWS = (
        Path(__file__).parent / "tool_definitions" / "describe_phase_across_views.json"
    )
    """
    What every view says of one phase.
    """

    DESCRIBE_QUANTITY_ACROSS_VIEWS = (
        Path(__file__).parent
        / "tool_definitions"
        / "describe_quantity_across_views.json"
    )
    """
    What every view says of one quantity.
    """

    DESCRIBE_ROLE_ACROSS_VIEWS = (
        Path(__file__).parent / "tool_definitions" / "describe_role_across_views.json"
    )
    """
    What every view says of what fills one role.
    """


class JoinedInputKey(StrEnum):
    """
    The keys of the inputs the tools take beside the action that no view's own tool
    takes.
    """

    ROLE = "role"
    """
    The name of the role asked about.
    """


class JoinedResultKey(StrEnum):
    """
    The keys of what the tools answering from every view at once answer.
    """

    PHASE_VIEW = "phase_view"
    """
    What the phase view says of a phase.
    """

    FORCE_DYNAMICS = "force_dynamics"
    """
    The force-dynamic patterns of a phase or of a thing.
    """

    IMAGE_SCHEMAS = "image_schemas"
    """
    The image schemas of a phase or of a thing.
    """

    CAUSAL_LINKS = "causal_links"
    """
    The causal links applying during a phase, or depending on a quantity.
    """

    FAILURES = "failures"
    """
    The failures that may occur during a phase.
    """

    RECOVERIES = "recoveries"
    """
    The recoveries whose transition leaves a phase.
    """

    DISAGREEMENTS = "disagreements"
    """
    Where the views say different things about a phase.
    """

    QUANTITY = "quantity"
    """
    The name of the quantity asked about.
    """

    REQUIRED_ORIGIN = "required_origin"
    """
    Where the value of a quantity has to come from.
    """

    PYTHON_FIELD = "python_field"
    """
    The field of the executed action that sets a quantity.
    """

    FRAME_SLOTS = "frame_slots"
    """
    The slots of the frame standing for a quantity or a role.
    """

    MODEL_VARIABLES = "model_variables"
    """
    The variables of the dynamical model standing for a quantity.
    """

    PHYSICAL_PROPERTIES = "physical_properties"
    """
    The physical properties giving a quantity its value, or stated of a thing.
    """

    OBJECTIVES = "objectives"
    """
    The objective terms making a quantity as small or as large as it can be.
    """

    EVENTS = "events"
    """
    The events predicted from a quantity, or happening to a thing.
    """

    CONDITIONS = "conditions"
    """
    What the conditions of every view say of a quantity or a thing, each once.
    """

    ROLE = "role"
    """
    The name of the role asked about.
    """


# %% what the tools answer with
@dataclass(kw_only=True)
class JoinedAnswers(ViewAnswers):
    """
    One kept description, as the tools answering from every view at once state it.
    """

    @property
    def queries(self) -> JoinedQueries:
        """
        The queries joining the views of the description.
        """
        return JoinedQueries(stereotype=self.kept.stereotype)

    def worded_conditions(
        self, *, conditions: list[ConditionSpecification]
    ) -> list[str | None]:
        """
        :param conditions: Conditions of the description.
        :return: Each condition as the expression it states, or as its label.
        """
        return [self.condition_words(stated=condition) for condition in conditions]


# %% the tools
@dataclass(kw_only=True)
class DescribePhaseAcrossViews(DescriptionViewTool):
    """
    Answers what every view says of one phase of an action. A call naming a phase the
    description does not hold returns that as an error the model can correct.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return JoinedToolFile.DESCRIBE_PHASE_ACROSS_VIEWS

    @classproperty
    def views(cls) -> tuple[DescriptionSlice, ...]:
        return (
            DescriptionViews.phases,
            DescriptionViews.force_dynamics,
            DescriptionViews.image_schemas,
            DescriptionViews.causal_model,
            DescriptionViews.failure_and_recovery,
        )

    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any] | ToolOutcome:
        phase_view = DescribePhase(
            profiles=self.profiles, knowledge=self.knowledge
        ).answer_about_description(kept=kept, arguments=arguments)
        if isinstance(phase_view, ToolOutcome):
            return phase_view
        phase = PhaseViewAnswers(kept=kept).phases_by_name()[
            arguments[PhaseInputKey.PHASE]
        ]
        force_dynamics = ForceDynamicAnswers(kept=kept)
        image_schemas = ImageSchemaAnswers(kept=kept)
        causal = CausalAnswers(kept=kept)
        failures = FailureAnswers(kept=kept)
        agreement = ViewAgreementAnswers(kept=kept)
        return {
            JoinedResultKey.PHASE_VIEW: phase_view,
            JoinedResultKey.FORCE_DYNAMICS: [
                force_dynamics.pattern(stated=stated)
                for stated in force_dynamics.queries.patterns_at(phase=phase)
            ],
            JoinedResultKey.IMAGE_SCHEMAS: [
                image_schemas.schema(stated=stated)
                for stated in image_schemas.queries.schemas_at(phase=phase)
            ],
            JoinedResultKey.CAUSAL_LINKS: [
                causal.link(stated=stated)
                for stated in causal.queries.links_during(phase=phase)
            ],
            JoinedResultKey.FAILURES: [
                failures.failure(stated=stated)
                for stated in failures.queries.failures_occurring_during(phase=phase)
            ],
            JoinedResultKey.RECOVERIES: [
                failures.recovery(stated=stated)
                for stated in failures.queries.recoveries_resuming_out_of(phase=phase)
            ],
            JoinedResultKey.DISAGREEMENTS: [
                agreement.disagreement(found=found)
                for found in JoinedQueries(
                    stereotype=kept.stereotype
                ).disagreements_about(phase=phase)
            ],
        }


@dataclass(kw_only=True)
class DescribeQuantityAcrossViews(QuantityAskingTool):
    """
    Answers what every view says of one quantity of an action.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return JoinedToolFile.DESCRIBE_QUANTITY_ACROSS_VIEWS

    @classproperty
    def views(cls) -> tuple[DescriptionSlice, ...]:
        return (
            DescriptionViews.phases,
            DescriptionViews.causal_model,
            DescriptionViews.goals_and_objectives,
            DescriptionViews.failure_and_recovery,
            DescriptionViews.dynamical_model,
            DescriptionViews.frame,
        )

    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any] | ToolOutcome:
        quantity = self.quantity_asked_about(arguments=arguments)
        if isinstance(quantity, ToolOutcome):
            return quantity
        parameter = StereotypeQueries(stereotype=kept.stereotype).parameter_naming(
            quantity=quantity
        )
        answers = JoinedAnswers(kept=kept)
        phases = PhaseViewAnswers(kept=kept)
        causal = CausalAnswers(kept=kept)
        goals = GoalAnswers(kept=kept)
        model = DynamicalModelAnswers(kept=kept)
        frame = FrameAnswers(kept=kept)
        return {
            JoinedResultKey.QUANTITY: arguments[DynamicalModelInputKey.QUANTITY],
            JoinedResultKey.REQUIRED_ORIGIN: answers.required_origin_name(
                parameter=parameter
            ),
            JoinedResultKey.PYTHON_FIELD: answers.setting_field_name(
                parameter=parameter
            ),
            JoinedResultKey.FRAME_SLOTS: [
                frame.slot(stated=stated)
                for stated in frame.queries.slots_standing_for_quantity(
                    quantity=quantity
                )
            ],
            JoinedResultKey.MODEL_VARIABLES: [
                model.dependence(model_variable=standing)
                for standing in model.queries.variables_standing_for(quantity=quantity)
            ],
            JoinedResultKey.PHYSICAL_PROPERTIES: [
                model.physical_property(stated=stated)
                for stated in model.queries.properties_giving(parameter=parameter)
            ],
            JoinedResultKey.OBJECTIVES: [
                goals.term(stated=stated)
                for stated in goals.queries.terms_optimising(quantity=quantity)
            ],
            JoinedResultKey.CAUSAL_LINKS: [
                causal.link(stated=stated)
                for stated in answers.queries.links_depending_on(parameter=parameter)
            ],
            JoinedResultKey.EVENTS: [
                phases.event(boundary=boundary)
                for boundary in phases.queries.boundaries_predicted_from(
                    quantity=quantity
                )
            ],
            JoinedResultKey.CONDITIONS: answers.worded_conditions(
                conditions=answers.queries.conditions_about_quantity(
                    parameter=parameter
                )
            ),
        }


@dataclass(kw_only=True)
class DescribeRoleAcrossViews(DescriptionViewTool):
    """
    Answers what every view says of what fills one role of an action. A call naming a
    role the description does not hold returns that as an error the model can correct.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return JoinedToolFile.DESCRIBE_ROLE_ACROSS_VIEWS

    @classproperty
    def views(cls) -> tuple[DescriptionSlice, ...]:
        return (
            DescriptionViews.phases,
            DescriptionViews.force_dynamics,
            DescriptionViews.image_schemas,
            DescriptionViews.dynamical_model,
            DescriptionViews.frame,
        )

    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any] | ToolOutcome:
        roles = {
            type(specification.specifies_role).__name__: specification
            for specification in kept.stereotype.description.has_role_specification
        }
        role_name = arguments[JoinedInputKey.ROLE]
        if role_name not in roles:
            return ToolOutcome.from_exception(
                error=RoleNotOfAction(
                    role_name=role_name,
                    action_class_name=arguments[GeneralKnowledgeInputKey.ACTION],
                    role_names=list(roles),
                )
            )
        filler = roles[role_name].has_entity_specification
        answers = JoinedAnswers(kept=kept)
        phases = PhaseViewAnswers(kept=kept)
        force_dynamics = ForceDynamicAnswers(kept=kept)
        image_schemas = ImageSchemaAnswers(kept=kept)
        model = DynamicalModelAnswers(kept=kept)
        frame = FrameAnswers(kept=kept)
        patterns = {
            id(stated): stated
            for stated in (
                *force_dynamics.queries.patterns_about(agonist=filler),
                *force_dynamics.queries.patterns_opposed_by(antagonist=filler),
            )
        }
        return {
            JoinedResultKey.ROLE: role_name,
            JoinedResultKey.FRAME_SLOTS: [
                frame.slot(stated=stated)
                for stated in frame.queries.slots_standing_for_role(
                    role_specification=roles[role_name]
                )
            ],
            JoinedResultKey.FORCE_DYNAMICS: [
                force_dynamics.pattern(stated=stated) for stated in patterns.values()
            ],
            JoinedResultKey.IMAGE_SCHEMAS: [
                image_schemas.schema(stated=stated)
                for stated in image_schemas.queries.schemas_involving(involved=filler)
            ],
            JoinedResultKey.EVENTS: [
                phases.event(boundary=boundary)
                for boundary in phases.queries.boundaries_concerning(concerned=filler)
            ],
            JoinedResultKey.PHYSICAL_PROPERTIES: [
                model.physical_property(stated=stated)
                for stated in model.queries.properties_describing(described=filler)
            ],
            JoinedResultKey.CONDITIONS: answers.worded_conditions(
                conditions=answers.queries.conditions_about_entity(involved=filler)
            ),
        }


# %% the catalogue
@dataclass(kw_only=True)
class JoinedToolCatalogue:
    """
    The tools answering about one part of an action from every view at once.
    """

    knowledge: DescriptionKnowledge
    """
    Gives the descriptions the tools answer from.
    """

    def tools(self) -> list[DescriptionViewTool]:
        """
        :return: One tool per lookup, in the order of the files defining them.
        """
        tool_classes: list[type[DescriptionViewTool]] = [
            DescribePhaseAcrossViews,
            DescribeQuantityAcrossViews,
            DescribeRoleAcrossViews,
        ]
        return [
            tool_class(
                profiles=self.knowledge.writer.profiles, knowledge=self.knowledge
            )
            for tool_class in tool_classes
        ]
