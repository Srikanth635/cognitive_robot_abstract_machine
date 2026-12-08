"""
The views an activity's description is written in, and the writer having a language
model state one of them from the instructions written for the activity.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration

from llm_reasoner.general_knowledge.description.slice_judge import FragmentCheck
from llm_reasoner.general_knowledge.description.slice_writer import (
    DescribedSubject,
    SliceWriter,
    WrittenSlice,
)
from llm_reasoner.general_knowledge.description.slices import (
    DescriptionSlice,
    ExtendedFields,
    SlicePart,
)
from llm_reasoner.general_knowledge.description.views import (
    DescriptionFieldOfView,
    FieldOutsideView,
)
from llm_reasoner.ontology.vocabulary.generated.compositions.composite_actions import (
    ActivityStep,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
    EntitySpecification,
    RoleSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.frame_perspective import (
    FrameDefinition,
    SlotDefinition,
    SlotOverride,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    AtomicCondition,
    Conjunction,
    Disjunction,
    Negation,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    ArgumentBinding,
    DestinationRole,
    InstrumentRole,
    RelationPattern,
    SourceRole,
    SupportRole,
    ThemeRole,
)
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.draft_plan import SlotStandings, StepsCheck
from llm_reasoner.planner.exceptions import InstructionsOfAnotherActivity
from llm_reasoner.planner.goal_check import GoalCheck
from llm_reasoner.planner.home_kinds import HomeKindCheck, HomeKinds
from llm_reasoner.planner.instructions import WrittenInstructions
from llm_reasoner.prompt_structure import PromptBlock


# %% names
class ActivityViewName(StrEnum):
    """
    The views an activity's description is written in.
    """

    NEEDS = "needs"
    """
    The things that take part in the activity, how many of each, and which belong
    together.
    """

    ARRANGEMENT = "arrangement"
    """
    Where the things lie relative to one another once the activity is done.
    """

    HOME = "home"
    """
    What the things one home holds change of what the activity needs.
    """

    STEPS = "steps"
    """
    What is done to bring the things of the activity to their places in one home.
    """


class ActivityViewFile(PathEnumeration):
    """
    The files holding what a model writing a view of an activity is told.
    """

    ROLE = Path(__file__).parent / "prompts" / "activity_writer_role.md"
    """
    What the model is, what it is given and what a description of an activity is.
    """

    NEEDS = Path(__file__).parent / "prompts" / "activity_needs_brief.md"
    """
    What the view of an activity's needs is and what stating it means.
    """

    ARRANGEMENT = Path(__file__).parent / "prompts" / "activity_arrangement_brief.md"
    """
    What the view of an activity's arrangement is and what stating it means.
    """

    HOME = Path(__file__).parent / "prompts" / "activity_home_brief.md"
    """
    What the view of an activity in one home is and what stating it means.
    """

    STEPS = Path(__file__).parent / "prompts" / "activity_steps_brief.md"
    """
    What the view of an activity's steps is and what stating it means.
    """


class ActivityDescriptionField(StrEnum):
    """
    The fields of an activity's description its views fill beside the perspectives.
    """

    ROLE_SPECIFICATION = "has_role_specification"
    """
    What each thing taking part is in the activity.
    """

    STEP = "has_step"
    """
    The steps the activity is carried out by.
    """


class StepFieldOutsideView(StrEnum):
    """
    The fields of a step the view of steps leaves out of what a model is shown.
    """

    PERSPECTIVE = "has_perspective"
    """
    The frames of a step, which a step of an activity does not state.
    """

    SUB_ACTION = "has_sub_action_description"
    """
    The descriptions a step is made of, which the kind of its action gives.
    """

    RELATION_PATTERN = "has_relation_pattern"
    """
    The relations a step applies, which the conditions of the frames state.
    """


class ArrangedFrameField(StrEnum):
    """
    The field of a frame the view of arrangement gives the frames stated before it.
    """

    FILLER_CONDITION = "filler_condition"
    """
    The conditions the fillers of the frame's slots meet together.
    """


class ActivityPromptSection(StrEnum):
    """
    The section a writer of an activity's views adds to what its model is told.
    """

    ACTIVITY = "activity"
    """
    The activity whose description is being written, with its instructions.
    """


class DescribedActivityKey(StrEnum):
    """
    The key of what the model is told of the activity beside its instructions.
    """

    NAME = "name"
    """
    The activity, in the caller's words.
    """


# %% the views
class ActivityViews:
    """
    The views of an activity, each a slice a model states in one asking.
    """

    @classproperty
    def needs(cls) -> DescriptionSlice:
        """
        The view of what the activity needs: a frame for the activity, a frame for
        every set of things it gives each person or place, and what each thing is in
        the activity.
        """
        return DescriptionSlice(
            name=ActivityViewName.NEEDS,
            brief=ActivityViewFile.NEEDS.read_text().strip(),
            parts=(
                SlicePart(
                    description_field=DescriptionFieldOfView.PERSPECTIVE,
                    required_classes=(FrameDefinition,),
                ),
                SlicePart(
                    description_field=ActivityDescriptionField.ROLE_SPECIFICATION,
                    required_classes=(RoleSpecification,),
                ),
            ),
            stated_classes=(
                FrameDefinition,
                SlotDefinition,
                RoleSpecification,
                EntitySpecification,
                ThemeRole,
                SupportRole,
                DestinationRole,
                SourceRole,
                InstrumentRole,
            ),
            left_out_fields=tuple(
                left_out
                for left_out in FieldOutsideView
                if left_out is not FieldOutsideView.FILLER_FRAME
            ),
        )

    @classproperty
    def arrangement(cls) -> DescriptionSlice:
        """
        The view of how the things of the activity are arranged: for every frame the
        view of needs stated, the positions its fillers have relative to one another.
        """
        return DescriptionSlice(
            name=ActivityViewName.ARRANGEMENT,
            brief=ActivityViewFile.ARRANGEMENT.read_text().strip(),
            parts=(),
            stated_classes=(
                ConditionSpecification,
                AtomicCondition,
                Negation,
                Conjunction,
                Disjunction,
                RelationPattern,
                ArgumentBinding,
            ),
            extended_fields=(
                ExtendedFields(
                    fragment_class=FrameDefinition,
                    field_names=(ArrangedFrameField.FILLER_CONDITION,),
                ),
            ),
            left_out_fields=tuple(FieldOutsideView),
        )

    @classmethod
    def home(cls, *, kinds: HomeKinds) -> DescriptionSlice:
        """
        :param kinds: What one home holds.
        :return: The view of the activity in that home: for every frame stated before,
            a frame specialising it that says what of the home fills each slot.
        """
        shown_here = (
            FieldOutsideView.PARENT_FRAME,
            FieldOutsideView.SLOT_OVERRIDE,
            FieldOutsideView.OVERRIDE_REASON,
        )
        return DescriptionSlice(
            name=ActivityViewName.HOME,
            brief="\n".join(
                (ActivityViewFile.HOME.read_text().strip(), kinds.worded())
            ),
            parts=(
                SlicePart(
                    description_field=DescriptionFieldOfView.PERSPECTIVE,
                    required_classes=(FrameDefinition,),
                ),
            ),
            stated_classes=(FrameDefinition, SlotOverride),
            left_out_fields=tuple(
                left_out for left_out in FieldOutsideView if left_out not in shown_here
            ),
        )

    @classmethod
    def steps(cls, *, standings: SlotStandings) -> DescriptionSlice:
        """
        :param standings: How every slot of the activity stands in one home.
        :return: The view of the steps that bring the things still to bring to their
            places in that home.
        """
        return DescriptionSlice(
            name=ActivityViewName.STEPS,
            brief="\n".join(
                (ActivityViewFile.STEPS.read_text().strip(), standings.worded())
            ),
            parts=(
                SlicePart(
                    description_field=ActivityDescriptionField.STEP,
                    required_classes=(ActivityStep,),
                ),
            ),
            stated_classes=(ActivityStep,),
            left_out_fields=(*FieldOutsideView, *StepFieldOutsideView),
        )


# %% the writer
@dataclass(kw_only=True)
class ActivityViewWriter:
    """
    Has a language model write one view of an activity from the instructions written
    for it.

    .. note:: What the model states is its own knowledge and stays a hypothesis; only
        whether it fits the ontologies' rules is checked here.
    """

    writer: SliceWriter
    """
    Asks the model, judges what it states and adds it to the stereotype.
    """

    def write(
        self,
        *,
        stereotype: ActivityStereotype,
        instructions: WrittenInstructions,
        view: DescriptionSlice,
        further_checks: Sequence[FragmentCheck] = (),
    ) -> WrittenSlice:
        """
        :param stereotype: The stereotype of an activity, which the view is added to.
        :param instructions: The instructions written for that activity.
        :param view: The view to write.
        :param further_checks: What the stated fragments have to pass beyond the
            ontologies' rules.
        :return: The view as the model wrote it; the stereotype now holds its
            fragments.
        :raises InstructionsOfAnotherActivity: When the instructions were written for
            another task than the activity.
        :raises AnswerRepairsExhausted: When the model's statement is refused after
            the repairs allowed, in which case the stereotype is as it was.
        """
        if instructions.task != stereotype.activity:
            raise InstructionsOfAnotherActivity(
                activity=stereotype.activity, instructed_task=instructions.task
            )
        return self.writer.write_about(
            stereotype=stereotype,
            description_slice=view,
            subject=DescribedSubject(
                role=ActivityViewFile.ROLE.read_text().strip(),
                told=PromptBlock(
                    section=ActivityPromptSection.ACTIVITY,
                    body=json.dumps(
                        {
                            DescribedActivityKey.NAME: stereotype.activity,
                            **instructions.to_statement(),
                        }
                    ),
                ),
            ),
            further_checks=further_checks,
        )

    def write_for_home(
        self,
        *,
        stereotype: ActivityStereotype,
        instructions: WrittenInstructions,
        kinds: HomeKinds,
    ) -> WrittenSlice:
        """
        :param stereotype: A copy of the stereotype of an activity kept for one home,
            which the view of the home is added to.
        :param instructions: The instructions written for that activity.
        :param kinds: What the home holds.
        :return: The view of the home as the model wrote it, every kind it names being
            one the home holds.
        :raises InstructionsOfAnotherActivity: When the instructions were written for
            another task than the activity.
        :raises AnswerRepairsExhausted: When the model's statement is refused after
            the repairs allowed, in which case the stereotype is as it was.
        """
        return self.write(
            stereotype=stereotype,
            instructions=instructions,
            view=ActivityViews.home(kinds=kinds),
            further_checks=[HomeKindCheck(kinds=kinds)],
        )

    def write_steps(
        self,
        *,
        stereotype: ActivityStereotype,
        instructions: WrittenInstructions,
        goal_check: GoalCheck,
    ) -> WrittenSlice:
        """
        :param stereotype: The stereotype of an activity as written for one home,
            which the steps are added to.
        :param instructions: The instructions written for that activity.
        :param goal_check: How far the activity is done in the home.
        :return: The steps as the model wrote them, every needed thing still to bring
            having a step that comes after the things it is located by.
        :raises InstructionsOfAnotherActivity: When the instructions were written for
            another task than the activity.
        :raises AnswerRepairsExhausted: When the model's statement is refused after
            the repairs allowed, in which case the stereotype is as it was.
        """
        standings = SlotStandings.from_goal_check(
            stereotype=stereotype, goal_check=goal_check
        )
        return self.write(
            stereotype=stereotype,
            instructions=instructions,
            view=ActivityViews.steps(standings=standings),
            further_checks=[StepsCheck(standings=standings)],
        )
