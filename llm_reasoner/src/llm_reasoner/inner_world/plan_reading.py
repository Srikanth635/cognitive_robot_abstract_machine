"""
Reading a plan a model states into the robot's actions: each action named by its kind
and given values for its fields, the individuals among them named by their handles in
the belief state. A plan that cannot be read is refused as a value.
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

from coraplex.robot_plans.actions.base import Action
from krrood.class_diagrams.class_diagram import WrappedClass
from krrood.class_diagrams.wrapped_field import WrappedField
from krrood_spatial_math.spatial_types import Pose2D
from semantic_digital_twin.world_description.world_entity import WorldEntity
from typing_extensions import Any

from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.rejection import Rejection
from llm_reasoner.resolver.reflection import Slot, SlotKind, SlotReflector
from llm_reasoner.resolver.rejections import SlotValueRejected
from llm_reasoner.resolver.slot_values import SlotValueProblem, StatedSlotValue


# %% how a plan is stated
class PlanKey(StrEnum):
    """
    The keys of an action as a plan states it.
    """

    ACTION = "action"
    """
    The name of the action's kind.
    """

    PARAMETERS = "parameters"
    """
    The values of the action's fields, by field name.
    """


class PlanarPoseKey(StrEnum):
    """
    The keys of a pose on the floor as a plan states it, in the believed world's root
    frame.
    """

    X = "x"
    """
    The position along the root frame's x axis, in meters.
    """

    Y = "y"
    """
    The position along the root frame's y axis, in meters.
    """

    YAW = "yaw"
    """
    The heading about the root frame's z axis, in radians.
    """


# %% why a plan is refused
@dataclass(frozen=True, kw_only=True)
class StatedActionMalformed(Rejection):
    """
    An action of the plan is not an object naming its kind and giving its parameters
    as an object.
    """

    action_index: int
    """
    The position of the action in the plan, counted from zero.
    """

    stated: Any
    """
    The action as the plan states it.
    """


@dataclass(frozen=True, kw_only=True)
class UnknownActionKind(Rejection):
    """
    An action of the plan names a kind that is not among those a plan may use.
    """

    action_index: int
    """
    The position of the action in the plan, counted from zero.
    """

    action: str
    """
    The kind the action names.
    """

    known_actions: list[str]
    """
    The kinds a plan may use.
    """


@dataclass(frozen=True, kw_only=True)
class UnknownActionField(Rejection):
    """
    An action of the plan gives a value for a field its kind does not have.
    """

    action_index: int
    """
    The position of the action in the plan, counted from zero.
    """

    action: str
    """
    The kind of the action.
    """

    field_name: str
    """
    The field the action names.
    """

    known_fields: list[str]
    """
    The fields the kind has.
    """


@dataclass(frozen=True, kw_only=True)
class MissingActionField(Rejection):
    """
    An action of the plan leaves out a field its kind declares no default for.
    """

    action_index: int
    """
    The position of the action in the plan, counted from zero.
    """

    action: str
    """
    The kind of the action.
    """

    field_name: str
    """
    The field left out.
    """


@dataclass(frozen=True, kw_only=True)
class FieldCannotBeGiven(Rejection):
    """
    An action of the plan gives a value for a field whose type a plan cannot state.
    """

    field_path: str
    """
    Where the field is in the plan.
    """

    field_type: str
    """
    The type the field declares.
    """


@dataclass(frozen=True, kw_only=True)
class PlanarPoseMalformed(Rejection):
    """
    A pose on the floor is not an object of exactly its coordinates, each a number.
    """

    field_path: str
    """
    Where the pose is in the plan.
    """

    stated: Any
    """
    The pose as the plan states it.
    """

    expected_keys: list[str]
    """
    The coordinates a pose on the floor is given by.
    """


# %% reading one field
@dataclass(frozen=True, kw_only=True)
class FieldReader(ABC):
    """
    Reads the value a plan states for one field of an action.
    """

    field_path: str
    """
    Where the field is in the plan.
    """

    @abstractmethod
    def rejection(self, *, stated: Any) -> Rejection | None:
        """
        :param stated: The value as the plan states it.
        :return: Why the field does not take the value, or ``None`` when it does.
        """

    @abstractmethod
    def read(self, *, stated: Any) -> Any:
        """
        :param stated: The value as the plan states it, which the field takes.
        :return: The value in the field's own type.
        """


@dataclass(frozen=True, kw_only=True)
class SlotFieldReader(FieldReader):
    """
    Reads a field as the resolver reads a slot: a plain value or the handle of one of
    the slot's candidates.
    """

    slot: Slot
    """
    The field as a slot.
    """

    belief_state: BeliefState
    """
    Names the individuals by their handles.
    """

    def rejection(self, *, stated: Any) -> Rejection | None:
        return self._stated_slot_value(stated=stated).rejection()

    def read(self, *, stated: Any) -> Any:
        return self._stated_slot_value(stated=stated).decode()

    def _stated_slot_value(self, *, stated: Any) -> StatedSlotValue:
        """
        :return: The value, offered for the slot.
        """
        return StatedSlotValue(
            slot=self.slot, offered=stated, handles=self.belief_state.handles
        )


@dataclass(frozen=True, kw_only=True)
class ListFieldReader(FieldReader):
    """
    Reads a field holding a list, each element as another reader reads it.
    """

    element_reader: FieldReader
    """
    Reads each element of the list.
    """

    def rejection(self, *, stated: Any) -> Rejection | None:
        if not isinstance(stated, list):
            return SlotValueRejected(
                slot_path=self.field_path,
                value=stated,
                reason=SlotValueProblem.NOT_OF_THE_SLOTS_TYPE,
            )
        return next(
            (
                rejection
                for element in stated
                if (rejection := self.element_reader.rejection(stated=element))
                is not None
            ),
            None,
        )

    def read(self, *, stated: Any) -> Any:
        return [self.element_reader.read(stated=element) for element in stated]


@dataclass(frozen=True, kw_only=True)
class OptionalFieldReader(FieldReader):
    """
    Reads a field that may be given nothing, any other value as another reader reads
    it.
    """

    given_reader: FieldReader
    """
    Reads a value other than nothing.
    """

    def rejection(self, *, stated: Any) -> Rejection | None:
        if stated is None:
            return None
        return self.given_reader.rejection(stated=stated)

    def read(self, *, stated: Any) -> Any:
        if stated is None:
            return None
        return self.given_reader.read(stated=stated)


@dataclass(frozen=True, kw_only=True)
class PlanarPoseFieldReader(FieldReader):
    """
    Reads a pose on the floor from its coordinates in the believed world's root frame.
    """

    belief_state: BeliefState
    """
    Holds the world whose root frame the coordinates are given in.
    """

    def rejection(self, *, stated: Any) -> Rejection | None:
        expected_keys = [key.value for key in PlanarPoseKey]
        has_its_coordinates = isinstance(stated, dict) and set(stated) == set(
            expected_keys
        )
        if has_its_coordinates and all(
            isinstance(coordinate, (int, float)) and not isinstance(coordinate, bool)
            for coordinate in stated.values()
        ):
            return None
        return PlanarPoseMalformed(
            field_path=self.field_path, stated=stated, expected_keys=expected_keys
        )

    def read(self, *, stated: Any) -> Pose2D:
        return Pose2D.from_xy_yaw(
            x=stated[PlanarPoseKey.X],
            y=stated[PlanarPoseKey.Y],
            yaw=stated[PlanarPoseKey.YAW],
            reference_frame=self.belief_state.world.root,
        )


# %% reading one action
@dataclass(frozen=True, kw_only=True)
class ActionKindReader:
    """
    Reads actions of one kind from the values a plan states for its fields.
    """

    action_kind: type[Action]
    """
    The kind of the actions read.
    """

    belief_state: BeliefState
    """
    Names the individuals by their handles.
    """

    @property
    def init_fields(self) -> dict[str, dataclasses.Field]:
        """
        The fields a plan may give values for, by name.
        """
        return {
            declared.name: declared
            for declared in dataclasses.fields(self.action_kind)
            if declared.init
        }

    def read_action(
        self, *, action_index: int, parameters: dict[str, Any]
    ) -> Action | Rejection:
        """
        :param action_index: The position of the action in the plan.
        :param parameters: The values of the action's fields, by field name.
        :return: The action, its fields not given keeping their defaults, or why it
            cannot be read.
        """
        rejection = self._field_names_rejection(
            action_index=action_index, parameters=parameters
        )
        if rejection is not None:
            return rejection
        readers = {
            name: self.field_reader(
                declared=self.init_fields[name],
                field_path=f"actions[{action_index}].{name}",
            )
            for name in parameters
        }
        for name, reader in readers.items():
            if isinstance(reader, Rejection):
                return reader
            rejection = reader.rejection(stated=parameters[name])
            if rejection is not None:
                return rejection
        return self.action_kind(
            **{
                name: reader.read(stated=parameters[name])
                for name, reader in readers.items()
            }
        )

    def field_reader(
        self, *, declared: dataclasses.Field, field_path: str
    ) -> FieldReader | FieldCannotBeGiven:
        """
        :param declared: A field of the kind.
        :param field_path: Where the field is in the plan.
        :return: The reader of the values a plan states for the field, or why a plan
            cannot state them.
        """
        wrapped = WrappedField(
            clazz=WrappedClass(clazz=self.action_kind), field=declared
        )
        reader = self._endpoint_reader(
            declared=declared, endpoint=wrapped.type_endpoint, field_path=field_path
        )
        if isinstance(reader, FieldCannotBeGiven):
            return reader
        if wrapped.is_container:
            reader = ListFieldReader(field_path=field_path, element_reader=reader)
        if wrapped.is_optional:
            reader = OptionalFieldReader(field_path=field_path, given_reader=reader)
        return reader

    def _field_names_rejection(
        self, *, action_index: int, parameters: dict[str, Any]
    ) -> UnknownActionField | MissingActionField | None:
        """
        :return: Why the fields the action names do not fit its kind: a field the kind
            does not have, or one without default left out; ``None`` when they fit.
        """
        init_fields = self.init_fields
        unknown = next((name for name in parameters if name not in init_fields), None)
        if unknown is not None:
            return UnknownActionField(
                action_index=action_index,
                action=self.action_kind.__name__,
                field_name=unknown,
                known_fields=list(init_fields),
            )
        missing = next(
            (
                name
                for name, declared in init_fields.items()
                if name not in parameters and self._has_no_default(declared=declared)
            ),
            None,
        )
        if missing is None:
            return None
        return MissingActionField(
            action_index=action_index,
            action=self.action_kind.__name__,
            field_name=missing,
        )

    def _endpoint_reader(
        self, *, declared: dataclasses.Field, endpoint: type, field_path: str
    ) -> FieldReader | FieldCannotBeGiven:
        """
        :param endpoint: The type of the field's values, past any list or optional.
        :return: The reader of one value of that type, or why a plan cannot state one.
        """
        if endpoint is Pose2D:
            return PlanarPoseFieldReader(
                field_path=field_path, belief_state=self.belief_state
            )
        if SlotReflector.is_generatable(declared_type=endpoint):
            return self._slot_reader(
                declared=declared,
                endpoint=endpoint,
                field_path=field_path,
                kind=SlotKind.VALUE,
                candidates=None,
            )
        if isinstance(endpoint, type) and issubclass(endpoint, WorldEntity):
            return self._slot_reader(
                declared=declared,
                endpoint=endpoint,
                field_path=field_path,
                kind=SlotKind.REFERENT,
                candidates=self.belief_state.source.individuals_of(kind=endpoint),
            )
        return FieldCannotBeGiven(field_path=field_path, field_type=str(endpoint))

    def _slot_reader(
        self,
        *,
        declared: dataclasses.Field,
        endpoint: type,
        field_path: str,
        kind: SlotKind,
        candidates: list[Any] | None,
    ) -> SlotFieldReader:
        """
        :return: The reader of the field as a slot of the kind given.
        """
        return SlotFieldReader(
            field_path=field_path,
            slot=Slot(
                path=field_path,
                declared_type=endpoint,
                kind=kind,
                owner=self.action_kind,
                attribute_name=declared.name,
                candidates=candidates,
            ),
            belief_state=self.belief_state,
        )

    @staticmethod
    def _has_no_default(*, declared: dataclasses.Field) -> bool:
        """
        :return: Whether the field has to be given, its kind declaring no default.
        """
        return (
            declared.default is dataclasses.MISSING
            and declared.default_factory is dataclasses.MISSING
        )


# %% reading a plan
@dataclass(frozen=True, kw_only=True)
class PlanReader:
    """
    Reads the plans a model states into actions of the kinds a plan may use.
    """

    action_kinds: list[type[Action]]
    """
    The kinds of action a plan may use.
    """

    belief_state: BeliefState
    """
    The believed world, whose individuals a plan names by their handles.
    """

    def read_actions(self, *, stated_actions: list[Any]) -> list[Action] | Rejection:
        """
        :param stated_actions: The actions of the plan, as the plan states them.
        :return: The actions, in the plan's order, or why the first that cannot be read
            is refused.
        """
        actions = []
        for action_index, stated in enumerate(stated_actions):
            action = self._read_action(action_index=action_index, stated=stated)
            if isinstance(action, Rejection):
                return action
            actions.append(action)
        return actions

    def _read_action(self, *, action_index: int, stated: Any) -> Action | Rejection:
        """
        :return: The action as stated, or why it cannot be read.
        """
        if not (
            isinstance(stated, dict)
            and isinstance(stated.get(PlanKey.ACTION), str)
            and isinstance(stated.get(PlanKey.PARAMETERS), dict)
        ):
            return StatedActionMalformed(action_index=action_index, stated=stated)
        kinds_by_name = {kind.__name__: kind for kind in self.action_kinds}
        action_kind = kinds_by_name.get(stated[PlanKey.ACTION])
        if action_kind is None:
            return UnknownActionKind(
                action_index=action_index,
                action=stated[PlanKey.ACTION],
                known_actions=list(kinds_by_name),
            )
        return ActionKindReader(
            action_kind=action_kind, belief_state=self.belief_state
        ).read_action(action_index=action_index, parameters=stated[PlanKey.PARAMETERS])
