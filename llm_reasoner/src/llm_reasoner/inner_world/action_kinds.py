"""
The kinds of action a hypothetical world can try, what a model states for each field of
one, and the action built from what it states.
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property

import coraplex.robot_plans.actions
from coraplex.robot_plans.actions.base import Action
from krrood.class_diagrams.utils import classes_of_package
from krrood.entity_query_language.factories import the
from krrood_spatial_math.spatial_types import Pose, Pose2D
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)
from typing_extensions import Any

from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.inner_world.rejections import (
    MissingActionFields,
    UnknownActionFields,
)
from llm_reasoner.rejection import Rejection
from llm_reasoner.resolver.reflection import Slot, SlotKind, SlotReflector
from llm_reasoner.resolver.rejections import SlotValueRejected
from llm_reasoner.resolver.slot_values import StatedSlotValue


# %% names
class FieldValueForm(StrEnum):
    """
    What a model states for a field of an action, as the model is told.
    """

    INDIVIDUAL = "the handle of an individual of the field's type"
    """
    The field takes an individual of the believed world.
    """

    KIND = "the name of a kind of the field's type"
    """
    The field takes a kind rather than an individual.
    """

    PLAIN = "a number, a boolean, a text or the name of a member of the field's type"
    """
    The field takes a value a model may state outright.
    """

    POSE = (
        "a pose: an object with x, y and z in metres and roll, pitch and yaw in "
        "radians, the angles 0 unless given, in the frame of the body whose handle "
        "frame gives, the world's frame unless given"
    )
    """
    The field takes a position and orientation in space.
    """

    PLANAR_POSE = (
        "a pose on the floor: an object with x and y in metres and yaw in radians, "
        "yaw 0 unless given, in the frame of the body whose handle frame gives, the "
        "world's frame unless given"
    )
    """
    The field takes a position and heading on the floor.
    """

    NOT_STATABLE = "nothing a model can state yet"
    """
    The field takes a value of a structure no model states, or a list.
    """


class PoseKey(StrEnum):
    """
    The keys of a pose a model states.
    """

    FRAME = "frame"
    """
    The handle of the body the pose is given in.
    """

    X = "x"
    """
    The position along the frame's x axis.
    """

    Y = "y"
    """
    The position along the frame's y axis.
    """

    Z = "z"
    """
    The position along the frame's z axis.
    """

    ROLL = "roll"
    """
    The rotation about the frame's x axis.
    """

    PITCH = "pitch"
    """
    The rotation about the frame's y axis.
    """

    YAW = "yaw"
    """
    The rotation about the frame's z axis.
    """


class FieldValueProblem(StrEnum):
    """
    Why a field of an action does not take a value a model states, as the model is told.
    """

    MAY_NOT_BE_EMPTY = "The field needs a value."
    """
    The field is given nothing, which it does not allow.
    """

    NOT_STATABLE = "The field takes nothing a model can state yet; leave it out."
    """
    The field is given a value although no value of it can be stated.
    """

    NOT_A_POSE = (
        "Expected an object of numbers under the keys x, y, z, roll, pitch and yaw as "
        "the field's form says, and optionally the handle of a body under frame."
    )
    """
    A field taking a pose is given something else.
    """

    FRAME_NAMES_NO_BODY = "The frame is no handle of a body of the believed world."
    """
    A pose is given in a frame that names no body.
    """


# %% a pose a model states
@dataclass(frozen=True, kw_only=True)
class StatedPose:
    """
    A pose a model states for a field taking a pose, in the frame of a body of the
    believed world or in the world's own frame.
    """

    field_form: FieldValueForm
    """
    Whether the field takes a pose or a pose on the floor.
    """

    offered: Any
    """
    The pose as the model states it.
    """

    belief_state: BeliefState
    """
    The world as the robot believes it, whose handles name the frame.
    """

    @property
    def required_keys(self) -> set[PoseKey]:
        """
        The keys the pose has to state.
        """
        if self.field_form is FieldValueForm.PLANAR_POSE:
            return {PoseKey.X, PoseKey.Y}
        return {PoseKey.X, PoseKey.Y, PoseKey.Z}

    @property
    def known_keys(self) -> set[PoseKey]:
        """
        The keys the pose may state.
        """
        if self.field_form is FieldValueForm.PLANAR_POSE:
            return {PoseKey.FRAME, PoseKey.X, PoseKey.Y, PoseKey.YAW}
        return set(PoseKey)

    def problem(self) -> FieldValueProblem | None:
        """
        :return: What is wrong with the pose, or ``None`` when nothing is.
        """
        if not isinstance(self.offered, Mapping):
            return FieldValueProblem.NOT_A_POSE
        keys = set(self.offered)
        numbers = [self.offered[key] for key in keys - {PoseKey.FRAME}]
        if not self.required_keys <= keys <= self.known_keys or not all(
            isinstance(number, (int, float)) and not isinstance(number, bool)
            for number in numbers
        ):
            return FieldValueProblem.NOT_A_POSE
        if PoseKey.FRAME in keys and not isinstance(
            self._named_frame(), KinematicStructureEntity
        ):
            return FieldValueProblem.FRAME_NAMES_NO_BODY
        return None

    def decode(self) -> Pose | Pose2D:
        """
        :return: The pose; it has to have no problem.
        """
        frame = (
            self.belief_state.world.root
            if PoseKey.FRAME not in self.offered
            else self._named_frame()
        )
        if self.field_form is FieldValueForm.PLANAR_POSE:
            return Pose2D.from_xy_yaw(
                x=self.offered[PoseKey.X],
                y=self.offered[PoseKey.Y],
                yaw=self.offered.get(PoseKey.YAW, 0.0),
                reference_frame=frame,
            )
        return Pose.from_xyz_rpy(
            x=self.offered[PoseKey.X],
            y=self.offered[PoseKey.Y],
            z=self.offered[PoseKey.Z],
            roll=self.offered.get(PoseKey.ROLL, 0.0),
            pitch=self.offered.get(PoseKey.PITCH, 0.0),
            yaw=self.offered.get(PoseKey.YAW, 0.0),
            reference_frame=frame,
        )

    def _named_frame(self) -> Any:
        """
        :return: The individual the frame's handle names, or ``None`` when it names
            none.
        """
        handle = self.offered[PoseKey.FRAME]
        handles = self.belief_state.handles
        if not isinstance(handle, str) or handles.naming_error(handle=handle):
            return None
        return handles.individual_of(handle=handle)


# %% a field of an action
@dataclass(frozen=True, kw_only=True)
class ActionField:
    """
    A field of a kind of action that a model may state a value for.
    """

    slot: Slot
    """
    The field as the resolver reflects it, an individual's candidates being every
    individual of the believed world of its type.
    """

    is_list: bool
    """
    Whether the field holds a list.
    """

    belief_state: BeliefState
    """
    The world as the robot believes it, whose handles name individuals.
    """

    @property
    def is_required(self) -> bool:
        """
        Whether the field has to be stated, its kind declaring no default for it.
        """
        return self.slot.declared_default is None

    @property
    def form(self) -> FieldValueForm:
        """
        What a model states for the field.
        """
        if self.is_list:
            return FieldValueForm.NOT_STATABLE
        if self.slot.kind is SlotKind.SORTAL:
            return FieldValueForm.KIND
        if self.slot.kind is SlotKind.VALUE:
            return FieldValueForm.PLAIN
        if Pose2D in self.slot.decodable_types:
            return FieldValueForm.PLANAR_POSE
        if Pose in self.slot.decodable_types:
            return FieldValueForm.POSE
        if self.slot.candidates:
            return FieldValueForm.INDIVIDUAL
        return FieldValueForm.NOT_STATABLE

    def rejection(self, *, offered: Any) -> SlotValueRejected | None:
        """
        :param offered: The value a model states for the field.
        :return: Why the field does not take the value, or ``None`` when it does.
        """
        problem = self._problem(offered=offered)
        if problem is not None:
            return SlotValueRejected(
                slot_path=self.slot.path, value=offered, reason=problem
            )
        if offered is None or self.form in (
            FieldValueForm.POSE,
            FieldValueForm.PLANAR_POSE,
        ):
            return None
        return StatedSlotValue(
            slot=self.slot, offered=offered, handles=self.belief_state.handles
        ).rejection()

    def decode(self, *, offered: Any) -> Any:
        """
        :param offered: A value the field takes.
        :return: The value as the field holds it.
        """
        if offered is None:
            return None
        if self.form in (FieldValueForm.POSE, FieldValueForm.PLANAR_POSE):
            return StatedPose(
                field_form=self.form, offered=offered, belief_state=self.belief_state
            ).decode()
        return StatedSlotValue(
            slot=self.slot, offered=offered, handles=self.belief_state.handles
        ).decode()

    def _problem(self, *, offered: Any) -> str | None:
        """
        :return: What is wrong with the value for the field beyond what the resolver
            checks, or ``None`` when nothing is.
        """
        if offered is None:
            return (
                None if self.slot.may_be_empty else FieldValueProblem.MAY_NOT_BE_EMPTY
            )
        if self.form is FieldValueForm.NOT_STATABLE:
            return FieldValueProblem.NOT_STATABLE
        if self.form in (FieldValueForm.POSE, FieldValueForm.PLANAR_POSE):
            return StatedPose(
                field_form=self.form, offered=offered, belief_state=self.belief_state
            ).problem()
        return None


# %% a kind of action
@dataclass(kw_only=True)
class ActionKind:
    """
    A kind of action of coraplex, as a model states one to try.
    """

    kind: type[Action]
    """
    The class of the action.
    """

    belief_state: BeliefState
    """
    The world as the robot believes it, whose individuals the fields take.
    """

    @cached_property
    def fields(self) -> list[ActionField]:
        """
        The fields a model may state, those whose name begins with an underscore left
        out.
        """
        written_types = {
            declared.name: declared.type
            for declared in dataclasses.fields(self.kind)
            if declared.init and not declared.name.startswith("_")
        }
        query = the(self.kind)(**{name: ... for name in written_types})
        individuals = self.belief_state.source.individuals()
        return [
            ActionField(
                slot=dataclasses.replace(
                    slot,
                    candidates=[
                        individual
                        for individual in individuals
                        if isinstance(individual, tuple(slot.decodable_types))
                    ],
                )
                if slot.kind is SlotKind.REFERENT
                else slot,
                is_list=str(written_types[slot.attribute_name]).startswith("list["),
                belief_state=self.belief_state,
            )
            for slot in SlotReflector().reflect(expression=query)
        ]

    @property
    def is_triable(self) -> bool:
        """
        Whether a model can state a value for every field the kind requires.
        """
        return all(
            field_of_kind.form is not FieldValueForm.NOT_STATABLE
            for field_of_kind in self.fields
            if field_of_kind.is_required
        )

    def action_from_values(self, *, stated: Mapping[str, Any]) -> Action | Rejection:
        """
        :param stated: The values a model states, by field name; a field left out
            keeps the default its kind declares.
        :return: The action, or why it cannot be built from the values.
        """
        fields_by_name = {
            field_of_kind.slot.attribute_name: field_of_kind
            for field_of_kind in self.fields
        }
        unknown = sorted(set(stated) - set(fields_by_name))
        if unknown:
            return UnknownActionFields(
                kind_name=self.kind.__name__,
                field_names=unknown,
                known_field_names=sorted(fields_by_name),
            )
        missing = sorted(
            name
            for name, field_of_kind in fields_by_name.items()
            if field_of_kind.is_required and name not in stated
        )
        if missing:
            return MissingActionFields(
                kind_name=self.kind.__name__, field_names=missing
            )
        for name, offered in stated.items():
            rejection = fields_by_name[name].rejection(offered=offered)
            if rejection is not None:
                return rejection
        return self.kind(
            **{
                name: fields_by_name[name].decode(offered=offered)
                for name, offered in stated.items()
            }
        )


@dataclass(kw_only=True)
class ActionKinds:
    """
    Every concrete kind of action of coraplex, by the name of its class.
    """

    belief_state: BeliefState
    """
    The world as the robot believes it, whose individuals the fields take.
    """

    @cached_property
    def by_name(self) -> dict[str, ActionKind]:
        """
        The kinds, by the names of their classes, in alphabetical order.
        """
        kinds = [
            kind
            for kind in classes_of_package(coraplex.robot_plans.actions)
            if issubclass(kind, Action) and not inspect.isabstract(kind)
        ]
        return {
            kind.__name__: ActionKind(kind=kind, belief_state=self.belief_state)
            for kind in sorted(set(kinds), key=lambda kind: kind.__name__)
        }
