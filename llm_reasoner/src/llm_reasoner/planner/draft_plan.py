"""
The draft of how an activity is carried out in one home: the steps to carry out for the
activity and for each of its sets, drawn from how far it is done.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.ontology.vocabulary.generated.compositions.composite_actions import (
    ActivityStep,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ActionKind,
)
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.frame_checks import FrameCheck, GoalCheck, SlotState

from llm_reasoner.planner.steps_view import StepOrder


# %% the steps to carry out
@dataclass(frozen=True, kw_only=True)
class StepToCarryOut:
    """
    One step of an activity to carry out once: for the activity as a whole, or for one
    of its sets.
    """

    step: ActivityStep
    """
    The step.
    """

    step_name: str
    """
    The name the description refers to the step by.
    """

    action_kind: ActionKind | None
    """
    The kind of action the step carries out.
    """

    set_number: int | None
    """
    Which set the step is carried out for, counted from zero; ``None`` for the activity
    as a whole.
    """

    slot_keys: tuple[str, ...]
    """
    The keys of the open slots the step brings things for.
    """

    @classmethod
    def from_step(
        cls,
        *,
        stereotype: ActivityStereotype,
        step: ActivityStep,
        set_number: int | None,
        slot_keys: tuple[str, ...],
    ) -> StepToCarryOut:
        """
        :param stereotype: The description of the activity the step belongs to.
        :return: The step to carry out for the set, or for the activity as a whole,
            named as the description names it.
        """
        return cls(
            step=step,
            step_name=stereotype.identifier(fragment=step),
            action_kind=step.has_action_kind,
            set_number=set_number,
            slot_keys=slot_keys,
        )


@dataclass(frozen=True, kw_only=True)
class DraftPlan:
    """
    The steps to carry out for an activity in a home as it stands: a draft, drawn anew
    whenever the home has changed.
    """

    steps: list[StepToCarryOut]
    """
    The steps, in the order they are carried out.
    """

    @classmethod
    def from_description(
        cls, *, stereotype: ActivityStereotype, goal_check: GoalCheck
    ) -> DraftPlan:
        """
        :param stereotype: The description of an activity as written for a home, with
            its steps.
        :param goal_check: How far the activity is done in that home.
        :return: The steps whose things are still to bring, in the order of the steps.
            Steps of a set that follow one another are carried out for one set, then
            for the next; a step for the activity as a whole keeps its place among them.
        """
        steps: list[StepToCarryOut] = []
        steps_of_sets: list[ActivityStep] = []
        for step in StepOrder.from_steps(
            steps=list(stereotype.description.has_step)
        ).steps:
            open_slots = cls._open_slots(step=step, frame_check=goal_check.activity)
            if open_slots:
                steps.extend(
                    cls._carried_out_set_by_set(
                        stereotype=stereotype,
                        steps=steps_of_sets,
                        goal_check=goal_check,
                    )
                )
                steps_of_sets.clear()
                steps.append(
                    StepToCarryOut.from_step(
                        stereotype=stereotype,
                        step=step,
                        set_number=None,
                        slot_keys=open_slots,
                    )
                )
            steps_of_sets.append(step)
        steps.extend(
            cls._carried_out_set_by_set(
                stereotype=stereotype, steps=steps_of_sets, goal_check=goal_check
            )
        )
        return cls(steps=steps)

    @classmethod
    def _carried_out_set_by_set(
        cls,
        *,
        stereotype: ActivityStereotype,
        steps: list[ActivityStep],
        goal_check: GoalCheck,
    ) -> list[StepToCarryOut]:
        """
        :param steps: Steps that follow one another, in their order.
        :return: For each set in turn, the steps whose things are still to bring there.
        """
        return [
            StepToCarryOut.from_step(
                stereotype=stereotype,
                step=step,
                set_number=set_number,
                slot_keys=open_slots,
            )
            for set_number, frame_check in enumerate(goal_check.sets)
            for step in steps
            if (open_slots := cls._open_slots(step=step, frame_check=frame_check))
        ]

    @staticmethod
    def _open_slots(*, step: ActivityStep, frame_check: FrameCheck) -> tuple[str, ...]:
        """
        :return: The keys of the open slots of the frame whose things the step brings.
        """
        return tuple(
            check.slot_key
            for check in frame_check.slots
            if check.state is SlotState.OPEN
            and any(
                check.slot.stands_for_role is acted_on
                for acted_on in step.has_role_specification
            )
        )
