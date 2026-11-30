"""
Reading a plan a model states into the robot's actions: each action named by its kind
and given values for its fields, the individuals among them named by their handles in
the belief state. A plan that cannot be read is refused as a value.
"""

from __future__ import annotations

import dataclasses
import enum
import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

from coraplex.robot_plans.actions.base import Action
from krrood.class_diagrams.class_diagram import WrappedClass
from krrood.class_diagrams.wrapped_field import WrappedField
from krrood_spatial_math.spatial_types import Pose2D
from semantic_digital_twin.world_description.world_entity import WorldEntity
from typing_extensions import Any

from llm_reasoner.attribute_docstrings import AttributeDocstrings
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


class StatedForm(StrEnum):
    """
    How a plan states the value of a field, as a model is told; a placeholder stands
    for what differs between fields.
    """

    TRUTH_VALUE = "true or false"
    """
    A field holding a truth value.
    """

    NUMBER = "a number"
    """
    A field holding an integer or a real number.
    """

    TEXT = "text"
    """
    A field holding text.
    """

    ENUMERATION_MEMBER = "one of {members}"
    """
    A field holding a member of an enumeration, stated by its name.
    """

    HANDLE = "the handle of an individual of kind {kind}"
    """
    A field holding an individual of the believed world.
    """

    LIST = "a list, each element {element}"
    """
    A field holding a list.
    """

    OPTIONAL = "{given}, or null"
    """
    A field that may be given nothing.
    """

    PLANAR_POSE = (
        '{{"x": meters, "y": meters, "yaw": radians}} in the frame of the world\'s root'
    )
    """
    A field holding a pose on the floor.
    """

    NOT_STATABLE = "cannot be given in a plan"
    """
    A field whose type a plan cannot state.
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

    @abstractmethod
    def stated_form(self) -> str:
        """
        :return: How a plan states a value the field takes, as a model is told.
        """

    @abstractmethod
    def named_individuals(self, *, stated: Any) -> list[Any]:
        """
        :param stated: The value as the plan states it, which the field takes.
        :return: The individuals of the believed world the value names.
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

    def named_individuals(self, *, stated: Any) -> list[Any]:
        if self.slot.kind is not SlotKind.REFERENT:
            return []
        return [self.read(stated=stated)]

    def stated_form(self) -> str:
        declared_type = self.slot.declared_type
        if self.slot.kind is SlotKind.REFERENT:
            return StatedForm.HANDLE.format(kind=declared_type.__name__)
        if issubclass(declared_type, enum.Enum):
            return StatedForm.ENUMERATION_MEMBER.format(
                members=", ".join(member.name for member in declared_type)
            )
        if declared_type is bool:
            return StatedForm.TRUTH_VALUE
        if declared_type is str:
            return StatedForm.TEXT
        return StatedForm.NUMBER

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

    def stated_form(self) -> str:
        return StatedForm.LIST.format(element=self.element_reader.stated_form())

    def named_individuals(self, *, stated: Any) -> list[Any]:
        return [
            individual
            for element in stated
            for individual in self.element_reader.named_individuals(stated=element)
        ]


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

    def stated_form(self) -> str:
        return StatedForm.OPTIONAL.format(given=self.given_reader.stated_form())

    def named_individuals(self, *, stated: Any) -> list[Any]:
        if stated is None:
            return []
        return self.given_reader.named_individuals(stated=stated)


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

    def stated_form(self) -> str:
        return StatedForm.PLANAR_POSE.format()

    def named_individuals(self, *, stated: Any) -> list[Any]:
        return []


# %% what a model is told of an action
@dataclass(frozen=True, kw_only=True)
class ActionFieldDescription:
    """
    What a model is told of a field of a kind of action.
    """

    field_name: str
    """
    The name a plan gives the field's value under.
    """

    docstring: str | None
    """
    What the field is, as its kind documents it.
    """

    stated_form: str
    """
    How a plan states a value of the field.
    """

    required: bool
    """
    Whether a plan has to give the field a value, its kind declaring no default.
    """

    default: Any
    """
    The value the field keeps when a plan leaves it out, as a plan would state it;
    ``None`` when it is required or its default is made anew for every action.
    """


@dataclass(frozen=True, kw_only=True)
class ActionDescription:
    """
    What a model is told of a kind of action a plan may use.
    """

    action: str
    """
    The name a plan names the kind by.
    """

    docstring: str | None
    """
    What an action of the kind does, as the kind documents it.
    """

    fields: list[ActionFieldDescription]
    """
    The fields a plan may give values for.
    """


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

    def describe(self) -> ActionDescription:
        """
        :return: What a model is told of the kind: what it does and how a plan gives
            each of its fields a value.
        """
        docstrings = {}
        declaring_classes = [
            declaring_class
            for declaring_class in reversed(self.action_kind.__mro__)
            if dataclasses.is_dataclass(declaring_class)
        ]
        for declaring_class in declaring_classes:
            docstrings.update(
                AttributeDocstrings(described_class=declaring_class).by_attribute_name()
            )
        return ActionDescription(
            action=self.action_kind.__name__,
            docstring=inspect.getdoc(self.action_kind),
            fields=[
                ActionFieldDescription(
                    field_name=name,
                    docstring=docstrings.get(name),
                    stated_form=self._stated_form(declared=declared),
                    required=self._has_no_default(declared=declared),
                    default=self._stated_default(declared=declared),
                )
                for name, declared in self.init_fields.items()
            ],
        )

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

    def named_individuals(self, *, parameters: dict[str, Any]) -> list[Any]:
        """
        :param parameters: The values of the fields of an action the kind reads.
        :return: The individuals of the believed world the values name, in the order
            of the fields given.
        """
        return [
            individual
            for name, stated in parameters.items()
            for individual in self.field_reader(
                declared=self.init_fields[name], field_path=name
            ).named_individuals(stated=stated)
        ]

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

    def _stated_form(self, *, declared: dataclasses.Field) -> str:
        """
        :return: How a plan states a value of the field.
        """
        reader = self.field_reader(declared=declared, field_path=declared.name)
        if isinstance(reader, FieldCannotBeGiven):
            return StatedForm.NOT_STATABLE
        return reader.stated_form()

    @staticmethod
    def _stated_default(*, declared: dataclasses.Field) -> Any:
        """
        :return: The field's default as a plan would state it: an enumeration member
            by its name, any other value that is no plain value by its text; ``None``
            when the field declares no fixed default.
        """
        default = declared.default
        if default is dataclasses.MISSING:
            return None
        if isinstance(default, enum.Enum):
            return default.name
        if default is None or isinstance(default, (bool, int, float, str)):
            return default
        return str(default)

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

    @property
    def action_kinds_by_name(self) -> dict[str, type[Action]]:
        """
        The kinds of action a plan may use, by the names a plan names them by.
        """
        return {kind.__name__: kind for kind in self.action_kinds}

    def describe_actions(self) -> list[ActionDescription]:
        """
        :return: What a model is told of each kind of action a plan may use, in the
            order of :attr:`action_kinds`.
        """
        return [
            ActionKindReader(
                action_kind=kind, belief_state=self.belief_state
            ).describe()
            for kind in self.action_kinds
        ]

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

    def named_individuals(self, *, stated_actions: list[Any]) -> list[list[Any]]:
        """
        :param stated_actions: The actions of a plan that was read.
        :return: The individuals of the believed world each action names, in the
            plan's order.
        """
        return [
            ActionKindReader(
                action_kind=self.action_kinds_by_name[stated[PlanKey.ACTION]],
                belief_state=self.belief_state,
            ).named_individuals(parameters=stated[PlanKey.PARAMETERS])
            for stated in stated_actions
        ]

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
        action_kind = self.action_kinds_by_name.get(stated[PlanKey.ACTION])
        if action_kind is None:
            return UnknownActionKind(
                action_index=action_index,
                action=stated[PlanKey.ACTION],
                known_actions=list(self.action_kinds_by_name),
            )
        return ActionKindReader(
            action_kind=action_kind, belief_state=self.belief_state
        ).read_action(action_index=action_index, parameters=stated[PlanKey.PARAMETERS])
