"""
The draft of how an activity is carried out in one home: how every slot stands as a
model is told it, the check that stated steps fit that, and the steps to carry out for
the activity and for each of its sets.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.general_knowledge.description.fragment_decoder import StatedFragments
from llm_reasoner.general_knowledge.description.slice_judge import FragmentCheck
from llm_reasoner.ontology.vocabulary.generated.compositions.composite_actions import (
    ActivityStep,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ActionKind,
    RoleSpecification,
)
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.goal_check import FrameCheck, GoalCheck, SlotCheck, SlotState


# %% how the slots stand
@dataclass(frozen=True, kw_only=True)
class SlotStanding:
    """
    How one slot of an activity stands in a home, over the activity or over every set
    the slot belongs to.
    """

    role_specification: RoleSpecification
    """
    What the slot's thing is in the activity, which a step names to act on the thing.
    """

    role_specification_name: str
    """
    The name the description refers to :attr:`role_specification` by.
    """

    frame_label: str
    """
    What the frame of the slot stands for, in words.
    """

    checks: tuple[SlotCheck, ...]
    """
    How the slot stands in the activity, or in each set in turn.
    """

    is_of_a_set: bool
    """
    Whether the slot belongs to a set the activity lays several times.
    """

    @property
    def slot_key(self) -> str:
        """
        The key of the slot.
        """
        return self.checks[0].slot_key

    @property
    def frame_count(self) -> int:
        """
        How many times the slot is to be filled: once, or once for each set.
        """
        return len(self.checks)

    @property
    def open_count(self) -> int:
        """
        In how many of them the slot is open.
        """
        return sum(check.state is SlotState.OPEN for check in self.checks)

    @property
    def is_left_out(self) -> bool:
        """
        Whether the home fills the slot with nothing.
        """
        return self.checks[0].state is SlotState.LEFT_OUT

    @property
    def is_to_do(self) -> bool:
        """
        Whether a thing still has to be brought for the slot somewhere.
        """
        return self.open_count > 0

    @property
    def is_needed(self) -> bool:
        """
        Whether the activity is not done without the slot filled.
        """
        return self.checks[0].is_needed

    def worded(self) -> str:
        """
        :return: The standing as one line a model reads.
        """
        check = self.checks[0]
        if self.is_left_out:
            standing = "left out: this home fills it with nothing"
        elif not self.is_to_do:
            standing = "laid"
        elif self.is_of_a_set:
            standing = f"open in {self.open_count} of {self.frame_count} sets"
        else:
            standing = "open"
        return (
            f'- {check.slot_key} (role specification "{self.role_specification_name}"'
            f", in {self.frame_label}, "
            f"{'needed' if check.is_needed else 'optional'}, filled here by "
            f"{', '.join(check.kinds) or 'nothing'}): {standing}; located by "
            f"{', '.join(check.located_by) or 'nothing'}"
        )


@dataclass(frozen=True, kw_only=True)
class SlotStandings:
    """
    How every slot of an activity stands in a home.
    """

    standings: list[SlotStanding]
    """
    The slots, those of the activity as a whole first, then those of its sets.
    """

    @classmethod
    def from_goal_check(
        cls, *, stereotype: ActivityStereotype, goal_check: GoalCheck
    ) -> SlotStandings:
        """
        :param stereotype: The description of an activity as written for a home.
        :param goal_check: How far the activity is done in that home.
        :return: How every slot stands, the sets of one frame taken together.
        """
        by_slot: dict[int, list[tuple[FrameCheck, SlotCheck, bool]]] = {}
        frames = [
            (goal_check.activity, False),
            *((each, True) for each in goal_check.sets),
        ]
        for frame_check, is_of_a_set in frames:
            for check in frame_check.slots:
                by_slot.setdefault(id(check.slot), []).append(
                    (frame_check, check, is_of_a_set)
                )
        return cls(
            standings=[
                SlotStanding(
                    role_specification=found[0][1].slot.stands_for_role,
                    role_specification_name=stereotype.identifier(
                        fragment=found[0][1].slot.stands_for_role
                    ),
                    frame_label=found[0][0].frame_label,
                    checks=tuple(check for _, check, _ in found),
                    is_of_a_set=found[0][2],
                )
                for found in by_slot.values()
            ]
        )

    def standing_of(
        self, *, role_specification: RoleSpecification
    ) -> SlotStanding | None:
        """
        :param role_specification: What a thing is in the activity.
        :return: How the slot standing for it stands, or ``None`` when no slot does.
        """
        return next(
            (
                standing
                for standing in self.standings
                if standing.role_specification is role_specification
            ),
            None,
        )

    def worded(self) -> str:
        """
        :return: The standings as lines of text, one slot to a line.
        """
        return "\n".join(standing.worded() for standing in self.standings)


# %% the order of steps
@dataclass(frozen=True, kw_only=True)
class StepOrder:
    """
    The steps of an activity in the order each directly precedes the next.
    """

    steps: list[ActivityStep]
    """
    The steps, the first one first; steps no chain reaches come last.
    """

    @classmethod
    def from_steps(cls, *, steps: list[ActivityStep]) -> StepOrder:
        """
        :param steps: The steps of an activity, in any order.
        :return: The steps as their chain orders them.
        """
        followers = {
            id(follower) for step in steps for follower in step.directly_precedes
        }
        ordered: list[ActivityStep] = []
        for first in (step for step in steps if id(step) not in followers):
            current: ActivityStep | None = first
            while current is not None and current not in ordered:
                ordered.append(current)
                current = next(iter(current.directly_precedes), None)
        return cls(steps=[*ordered, *(step for step in steps if step not in ordered)])

    def comes_before(self, *, earlier: ActivityStep, later: ActivityStep) -> bool:
        """
        :return: Whether the one step is carried out before the other.
        """
        return self.steps.index(earlier) < self.steps.index(later)


# %% the check of stated steps
@dataclass(kw_only=True)
class StepsCheck(FragmentCheck):
    """
    Checks the steps a statement holds against how the activity stands in a home:
    every step brings things that are still to bring, every needed thing still to
    bring has a step, and a thing comes after the things it is located by.
    """

    standings: SlotStandings
    """
    How every slot of the activity stands in the home.
    """

    def problems(self, *, decoded: StatedFragments) -> list[str]:
        steps = [
            fragment
            for fragment in decoded.fragments
            if isinstance(fragment, ActivityStep)
        ]
        return [
            *(
                f"fragment '{decoded.identifiers[id(step)]}': {problem}"
                for step in steps
                for problem in self._step_problems(step=step)
            ),
            *self._slots_without_a_step(steps=steps),
            *self._order_problems(steps=steps, decoded=decoded),
        ]

    def _standings_acted_on(self, *, step: ActivityStep) -> list[SlotStanding]:
        """
        :return: The standings of the slots whose things the step brings.
        """
        return [
            standing
            for standing in (
                self.standings.standing_of(role_specification=acted_on)
                for acted_on in step.has_role_specification
            )
            if standing is not None
        ]

    def _step_problems(self, *, step: ActivityStep) -> list[str]:
        """
        :return: Everything wrong with what the step brings, in words.
        """
        acted_on = self._standings_acted_on(step=step)
        problems = [
            f"the slot '{standing.slot_key}' is left out in this home, so nothing is "
            "brought for it; state no step for it"
            for standing in acted_on
            if standing.is_left_out
        ]
        problems.extend(
            f"the slot '{standing.slot_key}' is laid already; state no step for it"
            for standing in acted_on
            if not standing.is_left_out and not standing.is_to_do
        )
        if len(acted_on) < len(step.has_role_specification) or not acted_on:
            problems.append(
                "it has to name, as its role specifications, only role "
                "specifications listed for a slot, and at least one"
            )
        return problems

    def _slots_without_a_step(self, *, steps: list[ActivityStep]) -> list[str]:
        """
        :return: For every needed slot still to fill that no step brings a thing for,
            that it lacks a step.
        """
        brought = {
            id(standing)
            for step in steps
            for standing in self._standings_acted_on(step=step)
        }
        return [
            f"the slot '{standing.slot_key}' is needed and open, and no step brings "
            f"its thing; state a step naming '{standing.role_specification_name}'"
            for standing in self.standings.standings
            if standing.is_needed and standing.is_to_do and id(standing) not in brought
        ]

    def _order_problems(
        self, *, steps: list[ActivityStep], decoded: StatedFragments
    ) -> list[str]:
        """
        :return: For every step that brings a thing before a step bringing something
            the thing is located by, that the two are in the wrong order.
        """
        order = StepOrder.from_steps(steps=steps)
        bringing = {
            standing.slot_key: step
            for step in steps
            for standing in self._standings_acted_on(step=step)
        }
        return [
            f"fragment '{decoded.identifiers[id(step)]}' brings the thing of the slot "
            f"'{standing.slot_key}', which is located by that of '{located_by}': it "
            f"has to come after '{decoded.identifiers[id(bringing[located_by])]}'"
            for step in steps
            for standing in self._standings_acted_on(step=step)
            for located_by in standing.checks[0].located_by
            if located_by in bringing
            and bringing[located_by] is not step
            and not order.comes_before(earlier=bringing[located_by], later=step)
        ]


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
