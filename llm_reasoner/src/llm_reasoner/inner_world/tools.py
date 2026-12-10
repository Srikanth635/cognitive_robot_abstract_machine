"""
The tools a language model tries actions in hypothetical worlds by: which kinds of
action there are and what they take, a trial of actions run one after another, and what
came of a trial.
"""

from __future__ import annotations

import inspect
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from pathlib import Path

from coraplex.robot_plans.actions.base import Action
from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_part_mixins import HasTwoFingers
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)
from typing_extensions import Any

from llm_reasoner.belief_state.exceptions import GripperWithoutTwoFingers
from llm_reasoner.belief_state.tools import (
    BeliefStateInputKey,
    BeliefStateResultKey,
    BeliefStateTool,
    HandleInput,
    DescribeGraspStrategy,
    DescribeIndividual,
    DescribeSupportEdge,
    ListGraspCandidates,
    ListIndividuals,
    ListKinds,
    ListThingsHeldByGripper,
    MeasureGrasp,
    ProposeGrasp,
)
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValue, ValueSetup
from llm_reasoner.inner_world.action_kinds import ActionKind, ActionKinds
from llm_reasoner.inner_world.expectations import Expectation
from llm_reasoner.inner_world.liquid import LiquidFilling
from llm_reasoner.inner_world.rejections import (
    ActionKindNotTriable,
    ExpectationOfNoAction,
    FillingNotAContainer,
    NoSurfaceWithFriction,
    UnknownActionFields,
    UnknownActionKind,
    UnknownTrial,
)
from llm_reasoner.inner_world.physics_readiness import (
    PhysicsReadiness,
    SurfaceFriction,
)
from llm_reasoner.inner_world.run_observations import GraspOutcomeRecording
from llm_reasoner.inner_world.trials import (
    Trial,
    TrialReading,
    TrialRequest,
    TrialResultKey,
    TrialRunner,
    TriedAction,
)
from llm_reasoner.rejection import Rejection
from llm_reasoner.tools import Tool, ToolDefinition, ToolOutcome


# %% names
class InnerWorldToolFile(PathEnumeration):
    """
    The files defining the inner world's tools, each named for the tool it defines.
    """

    LIST_ACTION_KINDS = (
        Path(__file__).parent / "tool_definitions" / "list_action_kinds.json"
    )
    """
    The kinds of action there are.
    """

    DESCRIBE_ACTION_KIND = (
        Path(__file__).parent / "tool_definitions" / "describe_action_kind.json"
    )
    """
    The fields of one kind of action.
    """

    LIST_FIELD_CANDIDATES = (
        Path(__file__).parent / "tool_definitions" / "list_field_candidates.json"
    )
    """
    The individuals a field of a kind of action takes.
    """

    TRY_ACTIONS = Path(__file__).parent / "tool_definitions" / "try_actions.json"
    """
    A trial of actions in a hypothetical world.
    """

    READ_TRIAL = Path(__file__).parent / "tool_definitions" / "read_trial.json"
    """
    Every event and liquid sample of a trial.
    """

    DESCRIBE_CONTACT_FRICTION = (
        Path(__file__).parent / "tool_definitions" / "describe_contact_friction.json"
    )
    """
    The friction a trial gives the contact between a thing and an arm's fingers.
    """


class InnerWorldInputKey(StrEnum):
    """
    The keys of the inputs the inner world's tools take.
    """

    KIND = "kind"
    """
    The name of a kind of action.
    """

    FIELD = "field"
    """
    The name of a field of a kind of action.
    """

    FIELDS = "fields"
    """
    The values of an action's fields, by field name.
    """

    TRIALS = "trials"
    """
    The trials asked for together.
    """

    ACTIONS = "actions"
    """
    The actions of a trial, in the order they are to run.
    """

    RESTS_ON = "rests_on"
    """
    The numbers of the earlier calls a trial rests on.
    """

    EXPECTS = "expects"
    """
    What the actions of a trial are expected to report.
    """

    FILLING = "filling"
    """
    The container filled with a liquid before a trial starts.
    """

    CONTAINER = "container"
    """
    The handle of the container filled.
    """

    FILL_SHARE = "fill_share"
    """
    The share of the space inside the container the liquid fills.
    """

    TRIAL = "trial"
    """
    The number of a trial.
    """


class InnerWorldResultKey(StrEnum):
    """
    The keys of what the inner world's tools answer about kinds of action.
    """

    ACTION_KINDS = "action_kinds"
    """
    The kinds of action there are.
    """

    KIND = "kind"
    """
    The name of a kind of action, or of an individual's kind.
    """

    TRIABLE = "triable"
    """
    Whether a kind of action can be tried.
    """

    SUMMARY = "summary"
    """
    What a kind of action does, as its class states it first.
    """

    FIELDS = "fields"
    """
    The fields of a kind of action.
    """

    FIELD = "field"
    """
    The name of a field.
    """

    TYPE = "type"
    """
    The type of a field.
    """

    FORM = "form"
    """
    What a model states for a field.
    """

    REQUIRED = "required"
    """
    Whether a field has to be stated.
    """

    MAY_BE_EMPTY = "may_be_empty"
    """
    Whether a field may be stated as null.
    """

    DESCRIPTION = "description"
    """
    What a field holds, as its class states it.
    """

    CANDIDATES = "candidates"
    """
    The individuals a field takes.
    """

    HANDLE = "handle"
    """
    The handle of an individual.
    """

    NAME = "name"
    """
    The name the world gives an individual.
    """


# %% the tools' common ground
class InnerWorldTool(Tool, ABC):
    """
    A tool trying actions in hypothetical worlds, or telling what can be tried.
    """

    @classproperty
    @abstractmethod
    def definition_file(cls) -> InnerWorldToolFile:
        """
        The file defining the tool.
        """

    @cached_property
    def definition(self) -> ToolDefinition:
        return ToolDefinition.from_file(path=self.definition_file)


@dataclass(kw_only=True)
class ActionKindTool(InnerWorldTool, ABC):
    """
    A tool answering about one kind of action, named by its call.
    """

    kinds: ActionKinds
    """
    The kinds of action there are.
    """

    @abstractmethod
    def answer_about_kind(
        self, *, kind: ActionKind, arguments: Mapping[str, Any]
    ) -> ToolOutcome:
        """
        :param kind: The kind the call names.
        :param arguments: The input of the call.
        :return: What the tool answers.
        """

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        kind_name = arguments[InnerWorldInputKey.KIND]
        if kind_name not in self.kinds.by_name:
            return ToolOutcome.from_rejection(
                rejection=UnknownActionKind(kind_name=kind_name)
            )
        return self.answer_about_kind(
            kind=self.kinds.by_name[kind_name], arguments=arguments
        )


# %% what can be tried
@dataclass(kw_only=True)
class ListActionKinds(InnerWorldTool):
    """
    Answers every kind of action, whether it can be tried and what it does.
    """

    kinds: ActionKinds
    """
    The kinds of action there are.
    """

    @classproperty
    def definition_file(cls) -> InnerWorldToolFile:
        return InnerWorldToolFile.LIST_ACTION_KINDS

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        return ToolOutcome(
            content={
                InnerWorldResultKey.ACTION_KINDS: [
                    {
                        InnerWorldResultKey.KIND: name,
                        InnerWorldResultKey.TRIABLE: kind.is_triable,
                        InnerWorldResultKey.SUMMARY: (
                            inspect.getdoc(kind.kind) or ""
                        ).split("\n\n")[0],
                    }
                    for name, kind in self.kinds.by_name.items()
                ]
            }
        )


@dataclass(kw_only=True)
class DescribeActionKind(ActionKindTool):
    """
    Answers the fields of one kind of action and what a model states for each.
    """

    @classproperty
    def definition_file(cls) -> InnerWorldToolFile:
        return InnerWorldToolFile.DESCRIBE_ACTION_KIND

    def answer_about_kind(
        self, *, kind: ActionKind, arguments: Mapping[str, Any]
    ) -> ToolOutcome:
        return ToolOutcome(
            content={
                InnerWorldResultKey.KIND: kind.kind.__name__,
                InnerWorldResultKey.TRIABLE: kind.is_triable,
                InnerWorldResultKey.FIELDS: [
                    {
                        InnerWorldResultKey.FIELD: field_of_kind.slot.attribute_name,
                        InnerWorldResultKey.TYPE: field_of_kind.slot.type_name,
                        InnerWorldResultKey.FORM: field_of_kind.form.value,
                        InnerWorldResultKey.REQUIRED: field_of_kind.is_required,
                        InnerWorldResultKey.MAY_BE_EMPTY: field_of_kind.slot.may_be_empty,
                        InnerWorldResultKey.DESCRIPTION: field_of_kind.slot.docstring,
                    }
                    for field_of_kind in kind.fields
                ],
            }
        )


@dataclass(kw_only=True)
class ListFieldCandidates(ActionKindTool):
    """
    Answers the individuals of the believed world one field of a kind of action takes,
    giving each a handle.
    """

    belief_state: BeliefState
    """
    The world as the robot believes it, whose handles name the individuals.
    """

    @classproperty
    def definition_file(cls) -> InnerWorldToolFile:
        return InnerWorldToolFile.LIST_FIELD_CANDIDATES

    def answer_about_kind(
        self, *, kind: ActionKind, arguments: Mapping[str, Any]
    ) -> ToolOutcome:
        fields_by_name = {
            field_of_kind.slot.attribute_name: field_of_kind
            for field_of_kind in kind.fields
        }
        field_name = arguments[InnerWorldInputKey.FIELD]
        if field_name not in fields_by_name:
            return ToolOutcome.from_rejection(
                rejection=UnknownActionFields(
                    kind_name=kind.kind.__name__,
                    field_names=[field_name],
                    known_field_names=sorted(fields_by_name),
                )
            )
        candidates = fields_by_name[field_name].slot.candidates or []
        return ToolOutcome(
            content={
                InnerWorldResultKey.CANDIDATES: [
                    self._candidate_entry(candidate=candidate)
                    for candidate in candidates
                ]
            }
        )

    def _candidate_entry(self, *, candidate: Any) -> dict[str, str]:
        """
        :param candidate: A referent a field takes.
        :return: Its handle and kind, with the name the world gives it, or for a grasp,
            which has no name, the handle of the thing it takes hold of.
        """
        handles = self.belief_state.handles
        entry = {
            InnerWorldResultKey.HANDLE: handles.handle_of(individual=candidate),
            InnerWorldResultKey.KIND: type(candidate).__name__,
        }
        if isinstance(candidate, GraspCandidate):
            entry[BeliefStateResultKey.GRASPABLE] = handles.handle_of(
                individual=candidate.graspable
            )
            return entry
        entry[InnerWorldResultKey.NAME] = str(candidate.name)
        return entry


# %% trials
@dataclass(kw_only=True)
class TryActions(InnerWorldTool):
    """
    Runs trials, the actions of each one after another in a hypothetical world of
    its own starting as the robot believes the world is now, and answers how each went.
    """

    kinds: ActionKinds
    """
    The kinds of action there are.
    """

    runner: TrialRunner
    """
    Runs the trials and keeps them.
    """

    reading: TrialReading
    """
    What a model reads of a trial.
    """

    @classproperty
    def definition_file(cls) -> InnerWorldToolFile:
        return InnerWorldToolFile.TRY_ACTIONS

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        requests = []
        expectations_by_trial = []
        for stated in arguments[InnerWorldInputKey.TRIALS]:
            request = self._stated_trial(stated=stated)
            if isinstance(request, Rejection):
                return ToolOutcome.from_rejection(rejection=request)
            expectations = [
                Expectation.from_json(stated=expected)
                for expected in stated.get(InnerWorldInputKey.EXPECTS, [])
            ]
            action_count = len(request.tried_actions)
            for expectation in expectations:
                if not 1 <= expectation.action_position <= action_count:
                    return ToolOutcome.from_rejection(
                        rejection=ExpectationOfNoAction(
                            action_position=expectation.action_position,
                            action_count=action_count,
                        )
                    )
            requests.append(request)
            expectations_by_trial.append(expectations)
        trials = self.runner.run_trials(requests=requests)
        for trial in trials:
            self._keep_grasp_outcomes(trial=trial)
        return ToolOutcome(
            content={
                TrialResultKey.TRIALS: [
                    self._told_trial(trial=trial, expectations=expectations)
                    for trial, expectations in zip(trials, expectations_by_trial)
                ]
            }
        )

    def _told_trial(
        self, *, trial: Trial, expectations: list[Expectation]
    ) -> dict[str, Any]:
        """
        :param trial: A trial that was run.
        :param expectations: What was expected of it before it ran.
        :return: How each action of the trial went and, where anything was expected,
            each expectation with what the trial reported for it.
        """
        told = self.reading.summary(trial=trial)
        if expectations:
            told[TrialResultKey.EXPECTATIONS] = [
                expectation.checked_against(action_results=told[TrialResultKey.ACTIONS])
                for expectation in expectations
            ]
        return told

    def _keep_grasp_outcomes(self, *, trial: Trial) -> None:
        """
        Keeps what every pick-up of the trial did to its thing with the grasp it was
        tried by, in the belief state the actions were built over.

        :param trial: A trial that was run.
        """
        for tried, report in zip(trial.tried_actions, trial.reports):
            pick_up = GraspOutcomeRecording.pick_up_within(action=tried.action)
            if pick_up is None or report.grasp_outcome is None:
                continue
            self.kinds.belief_state.grasps.keep_outcome(
                grasp=pick_up.grasp_candidate, outcome=report.grasp_outcome
            )

    def _stated_trial(self, *, stated: Mapping[str, Any]) -> TrialRequest | Rejection:
        """
        :param stated: A trial as the model states it.
        :return: The trial asked for, or why one of its actions or its filling cannot
            be built.
        """
        tried_actions = []
        for stated_action in stated[InnerWorldInputKey.ACTIONS]:
            action = self._stated_action(stated=stated_action)
            if isinstance(action, Rejection):
                return action
            tried_actions.append(
                TriedAction(
                    action=action,
                    stated_fields=dict(stated_action[InnerWorldInputKey.FIELDS]),
                )
            )
        filling = self._filling(stated=stated.get(InnerWorldInputKey.FILLING))
        if isinstance(filling, Rejection):
            return filling
        return TrialRequest(tried_actions=tried_actions, filling=filling)

    def _stated_action(self, *, stated: Mapping[str, Any]) -> Action | Rejection:
        """
        :param stated: An action as the model states it.
        :return: The action of the believed world, or why it cannot be built.
        """
        kind_name = stated[InnerWorldInputKey.KIND]
        if kind_name not in self.kinds.by_name:
            return UnknownActionKind(kind_name=kind_name)
        kind = self.kinds.by_name[kind_name]
        if not kind.is_triable:
            return ActionKindNotTriable(kind_name=kind_name)
        return kind.action_from_values(stated=stated[InnerWorldInputKey.FIELDS])

    def _filling(
        self, *, stated: Mapping[str, Any] | None
    ) -> LiquidFilling | Rejection | None:
        """
        :param stated: The filling as the model states it, if it states one.
        :return: The filling, or why the container named cannot be filled.
        """
        if stated is None:
            return None
        handle = stated[InnerWorldInputKey.CONTAINER]
        handles = self.reading.belief_state.handles
        if handles.naming_error(handle=handle) is not None or not isinstance(
            handles.individual_of(handle=handle), KinematicStructureEntity
        ):
            return FillingNotAContainer(handle=handle)
        return LiquidFilling(
            container_id=handles.individual_of(handle=handle).id,
            fill_share=stated[InnerWorldInputKey.FILL_SHARE],
        )


@dataclass(kw_only=True)
class ReadTrial(InnerWorldTool):
    """
    Answers every event detected and every sample of the liquid of one trial run
    before.
    """

    runner: TrialRunner
    """
    Keeps the trials run.
    """

    reading: TrialReading
    """
    What a model reads of a trial.
    """

    @classproperty
    def definition_file(cls) -> InnerWorldToolFile:
        return InnerWorldToolFile.READ_TRIAL

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        number = arguments[InnerWorldInputKey.TRIAL]
        if not 1 <= number <= len(self.runner.trials):
            return ToolOutcome.from_rejection(
                rejection=UnknownTrial(
                    trial_number=number, trial_count=len(self.runner.trials)
                )
            )
        return ToolOutcome(
            content=self.reading.detail(trial=self.runner.trials[number - 1])
        )


# %% the friction of a contact
class ContactFrictionKey(StrEnum):
    """
    The keys of what is told of the friction of a contact.
    """

    THING = "thing"
    """
    The handle of the thing asked about.
    """

    ARM = "arm"
    """
    The handle of the arm asked about.
    """

    CONTACT_FRICTION = "contact_friction"
    """
    What a trial gives the contact between the thing and the arm's fingers.
    """

    THING_SURFACES = "thing_surfaces"
    """
    The frictions of the thing's surfaces.
    """

    FINGER_SURFACES = "finger_surfaces"
    """
    The frictions of the surfaces of the gripper's fingers.
    """

    SLIDING_FRICTION = "sliding_friction"
    """
    The sliding friction of a surface.
    """

    STATED_BY_THE_WORLD = "stated_by_the_world"
    """
    Whether the world states the friction, or a trial assumes it.
    """

    SLIDING_FRICTION_OF_CONTACT = "sliding_friction_of_contact"
    """
    The friction of a contact between a surface of the thing and one of a finger.
    """

    ANGLE_OFF_SQUARE_HELD = "angle_off_square_held"
    """
    How far off square a surface may be before a finger slides along it.
    """

    SMALLEST = "smallest"
    """
    The smallest a value is over the surfaces in contact.
    """

    LARGEST = "largest"
    """
    The largest a value is over the surfaces in contact.
    """


class ContactFrictionMethod(StrEnum):
    """
    How the friction of a contact is found, in the words a model is told.
    """

    AS_A_TRIAL_PREPARES_ITS_WORLD = (
        "the friction each collision shape states in the believed world or is given "
        "when a trial prepares its world for physics; a contact takes the larger of "
        "the frictions of its two surfaces, and a surface is held while its angle off "
        "square stays below the angle whose tangent is that friction"
    )
    """
    Read from the believed world and from how a trial prepares its world.
    """


@dataclass(kw_only=True)
class DescribeContactFriction(BeliefStateTool):
    """
    Answers the friction a trial gives the contact between a thing and the fingers of
    an arm's gripper, and how far off square a surface is still held by it, graded
    *Derived*.
    """

    @classproperty
    def definition_file(cls) -> InnerWorldToolFile:
        return InnerWorldToolFile.DESCRIBE_CONTACT_FRICTION

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return [
            HandleInput(key=BeliefStateInputKey.HANDLE, accepted_kinds=(IsGraspable,)),
            HandleInput(key=BeliefStateInputKey.ARM_HANDLE, accepted_kinds=(Arm,)),
        ]

    def answer_checked_call(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        handles = self.belief_state.handles
        thing_handle = arguments[BeliefStateInputKey.HANDLE]
        arm_handle = arguments[BeliefStateInputKey.ARM_HANDLE]
        gripper = handles.individual_of(handle=arm_handle).end_effector
        if not isinstance(gripper, HasTwoFingers):
            return ToolOutcome.from_exception(
                error=GripperWithoutTwoFingers(arm_handle=arm_handle)
            )
        readiness = PhysicsReadiness(world=self.belief_state.world)
        thing_surfaces = readiness.surface_frictions(
            bodies=list(handles.individual_of(handle=thing_handle).bodies)
        )
        finger_surfaces = readiness.surface_frictions(
            bodies=[body for finger in gripper.fingers for body in finger.bodies]
        )
        for handle, surfaces in (
            (thing_handle, thing_surfaces),
            (arm_handle, finger_surfaces),
        ):
            if not surfaces:
                return ToolOutcome.from_rejection(
                    rejection=NoSurfaceWithFriction(handle=handle)
                )
        thing_frictions = [surface.sliding for surface in thing_surfaces]
        finger_frictions = [surface.sliding for surface in finger_surfaces]
        smallest = max(min(thing_frictions), min(finger_frictions))
        largest = max(max(thing_frictions), max(finger_frictions))
        return ToolOutcome(
            content={
                ContactFrictionKey.THING: thing_handle,
                ContactFrictionKey.ARM: arm_handle,
                ContactFrictionKey.CONTACT_FRICTION: GradedValue(
                    value={
                        ContactFrictionKey.THING_SURFACES: self._told_surfaces(
                            surfaces=thing_surfaces
                        ),
                        ContactFrictionKey.FINGER_SURFACES: self._told_surfaces(
                            surfaces=finger_surfaces
                        ),
                        ContactFrictionKey.SLIDING_FRICTION_OF_CONTACT: {
                            ContactFrictionKey.SMALLEST: smallest,
                            ContactFrictionKey.LARGEST: largest,
                        },
                        ContactFrictionKey.ANGLE_OFF_SQUARE_HELD: {
                            ContactFrictionKey.SMALLEST: math.atan(smallest),
                            ContactFrictionKey.LARGEST: math.atan(largest),
                        },
                    },
                    grade=EvidenceGrade.DERIVED,
                    setup=ValueSetup(
                        method=ContactFrictionMethod.AS_A_TRIAL_PREPARES_ITS_WORLD
                    ),
                ).to_statement(),
            }
        )

    @staticmethod
    def _told_surfaces(*, surfaces: list[SurfaceFriction]) -> list[dict[str, Any]]:
        """
        :param surfaces: The frictions of the collision shapes of a thing or of fingers.
        :return: Each different friction among them once, as a model is told it.
        """
        return [
            {
                ContactFrictionKey.SLIDING_FRICTION: surface.sliding,
                ContactFrictionKey.STATED_BY_THE_WORLD: surface.stated_by_the_world,
            }
            for surface in dict.fromkeys(surfaces)
        ]


# %% the catalogue
@dataclass(kw_only=True)
class InnerWorldToolCatalogue:
    """
    Every tool the inner world is asked by, over one belief state and the hypothetical
    worlds of one process: its own, then those of the belief state it reads what the
    robot believes by, to choose what to try.
    """

    belief_state: BeliefState
    """
    The world as the robot believes it now.
    """

    runner: TrialRunner
    """
    Runs the trials and keeps them.
    """

    @classproperty
    def belief_state_tool_types(cls) -> list[type[BeliefStateTool]]:
        """
        The belief state's tools the inner world reads by, and proposes grasps and
        slides to try by: what exists, where it stands, which gripper holds what, which
        grasps a thing offers, where it may be grasped, what a grasp meets and where
        the edge of what a thing rests on lies.
        """
        return [
            ListKinds,
            ListIndividuals,
            DescribeIndividual,
            ListThingsHeldByGripper,
            ListGraspCandidates,
            DescribeGraspStrategy,
            ProposeGrasp,
            MeasureGrasp,
            DescribeSupportEdge,
        ]

    def tools(self) -> list[Tool]:
        """
        :return: One tool per capability of the inner world, in the order of the files
            defining them, then the belief state's tools of
            :attr:`belief_state_tool_types`.
        """
        kinds = ActionKinds(belief_state=self.belief_state)
        reading = TrialReading(belief_state=self.belief_state)
        return [
            ListActionKinds(kinds=kinds),
            DescribeActionKind(kinds=kinds),
            ListFieldCandidates(kinds=kinds, belief_state=self.belief_state),
            TryActions(kinds=kinds, runner=self.runner, reading=reading),
            ReadTrial(runner=self.runner, reading=reading),
            DescribeContactFriction(belief_state=self.belief_state),
            *(
                tool_type(belief_state=self.belief_state)
                for tool_type in self.belief_state_tool_types
            ),
        ]
