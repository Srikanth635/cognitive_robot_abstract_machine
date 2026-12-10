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
import llm_reasoner.plans
from coraplex.robot_plans.actions.base import Action
from krrood.class_diagrams.utils import classes_of_package
from krrood.entity_query_language.factories import the
from krrood_spatial_math.spatial_types import Pose, Pose2D
from typing_extensions import Any

from llm_reasoner.belief_state.poses import StatedPose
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


# %% a field of an action
@dataclass(frozen=True, kw_only=True)
class ActionField:
    """
    A field of a kind of action that a model may state a value for.
    """

    slot: Slot
    """
    The field as the resolver reflects it, its candidates, when it takes an individual,
    being every referent of the believed world of its type.
    """

    is_list: bool
    """
    Whether the field holds a list.
    """

    belief_state: BeliefState
    """
    The world as the robot believes it, whose handles name the referents.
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
            return self._stated_pose(offered=offered).decode()
        return StatedSlotValue(
            slot=self.slot, offered=offered, handles=self.belief_state.handles
        ).decode()

    def _stated_pose(self, *, offered: Any) -> StatedPose:
        """
        :param offered: A pose a model states for the field, which takes a pose.
        :return: The pose as stated, in the believed world.
        """
        return StatedPose(
            pose_type=Pose2D if self.form is FieldValueForm.PLANAR_POSE else Pose,
            statement=offered,
            handles=self.belief_state.handles,
            world_frame=self.belief_state.world.root,
        )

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
            return self._stated_pose(offered=offered).problem()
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
    The world as the robot believes it, whose referents the fields take.
    """

    @cached_property
    def _written_types(self) -> dict[str, Any]:
        """
        The type each field a model may state is written with, by the field's name;
        fields whose name begins with an underscore are left out.
        """
        return {
            declared.name: declared.type
            for declared in dataclasses.fields(self.kind)
            if declared.init and not declared.name.startswith("_")
        }

    @cached_property
    def _reflected_slots(self) -> list[Slot]:
        """
        The fields a model may state as the resolver reflects them, without candidates.
        """
        query = the(self.kind)(**{name: ... for name in self._written_types})
        return SlotReflector().reflect(expression=query)

    @property
    def fields(self) -> list[ActionField]:
        """
        The fields a model may state, each field that takes an individual with the
        referents the believed world holds of its type now, so that one that came to be
        since the fields were last read can be stated too.
        """
        referents = self.belief_state.referents()
        return [
            ActionField(
                slot=dataclasses.replace(
                    slot,
                    candidates=[
                        referent
                        for referent in referents
                        if isinstance(referent, tuple(slot.decodable_types))
                    ],
                )
                if slot.kind is SlotKind.REFERENT
                else slot,
                is_list=str(self._written_types[slot.attribute_name]).startswith(
                    "list["
                ),
                belief_state=self.belief_state,
            )
            for slot in self._reflected_slots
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
    Every concrete kind of action of coraplex and of the reasoner's plans, by the name
    of its class.
    """

    belief_state: BeliefState
    """
    The world as the robot believes it, whose referents the fields take.
    """

    @cached_property
    def by_name(self) -> dict[str, ActionKind]:
        """
        The kinds, by the names of their classes, in alphabetical order.
        """
        kinds = [
            kind
            for package in (coraplex.robot_plans.actions, llm_reasoner.plans)
            for kind in classes_of_package(package)
            if issubclass(kind, Action) and not inspect.isabstract(kind)
        ]
        return {
            kind.__name__: ActionKind(kind=kind, belief_state=self.belief_state)
            for kind in sorted(set(kinds), key=lambda kind: kind.__name__)
        }
