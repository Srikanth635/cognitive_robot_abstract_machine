"""
Reads from an action of Coraplex what it leaves open, and what CRAM's own documentation
says of it.

Nothing about any single action is written in here.
"""

from __future__ import annotations

import dataclasses
import re
import types
from enum import Enum

from coraplex.robot_plans.actions.base import Action
from coraplex.robot_plans.mixins import MovesToolCenterPoint
from giskardpy.motion_statechart.cruise_velocities import DefaultCruiseVelocity
from giskardpy.motion_statechart.mixins import HasPositionThresholdParameter
from krrood.class_diagrams.utils import get_type_hints_of_object
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Any, Union, get_args, get_origin
from kr_systems.careful_execution.what_cram_says import described, summary

from kr_systems.coordinator import OpenNumber
from kr_systems.coordinator.cram.action.measuring import Observable

# %% the fields of an action


def field_type(action: type[Action], name: str) -> Any:
    """
    :return: The type of a field, without that it may be left out.
    """
    kind = get_type_hints_of_object(action)[name]
    if not _is_union(kind):
        return kind
    return next(each for each in get_args(kind) if each is not types.NoneType)


def required_exactness(action: type[Action]) -> float:
    """
    :return: How exact the action has to be, in m. If it does not say so itself, it is
        as exact as the hand usually is.
    """
    said = action if issubclass(action, HasPositionThresholdParameter) else None
    fields = dataclasses.fields(said or MovesToolCenterPoint)
    return next(each.default for each in fields if each.name == "position_threshold")


class CarefulSpeed(Enum):
    """
    How fast something may move if a system broke that could have warned, in m/s.
    """

    TOUCHING = 0.02
    """
    While something is touched or set down. The most fragile things that the physics
    system knows, such as an egg, bear to land fifteen times as fast.
    """

    IN_THE_AIR = 0.05
    """
    While nothing is touched. It is also the lowest speed that the physics system asks
    for.
    """

    @property
    def fields(self) -> tuple[str, ...]:
        """
        The fields of Coraplex for the hand that it is for, if they are not all others.
        """
        if self is CarefulSpeed.IN_THE_AIR:
            return ()
        return (
            "placing_cruise_linear_velocity",
            "final_approach_cruise_linear_velocity",
        )


def open_speeds(action: type[Action], arm: Arm) -> list[OpenNumber]:
    """
    The hand can go up to the speed that Giskard takes by itself, and the fingers up to
    the limit of their joints. At the least, a movement gets each second as far as the
    action has to be exact, since slower could not be told from standing still.

    :return: The speeds that the action has a field for and leaves open.
    """
    found = []
    for each in dataclasses.fields(action):
        if not _is_open_speed(action, each):
            continue
        is_of_hand = "cruise" in each.name
        high = (
            float(DefaultCruiseVelocity.TRANSLATION)
            if is_of_hand
            else _finger_speed_limit(arm)
        )
        moved = "hand" if is_of_hand else "fingers"
        touches = not is_of_hand or each.name in CarefulSpeed.TOUCHING.fields
        careful = CarefulSpeed.TOUCHING if touches else CarefulSpeed.IN_THE_AIR
        found.append(
            OpenNumber(
                name=each.name,
                words=f"{described(action, each.name)} It is a speed of the {moved}.",
                low=required_exactness(action),
                high=high,
                usual=high,
                unit="m/s",
                shown_by=Observable.FORCE,
                careful_most=careful.value,
            )
        )
    return found


def _is_open_speed(action: type[Action], field: dataclasses.Field) -> bool:
    """
    :return: Whether a field is a speed that may be left out.
    """
    if not field.init or not field.name.endswith("_velocity"):
        return False
    kind = get_type_hints_of_object(action)[field.name]
    is_optional_number = _is_union(kind) and {*get_args(kind)} == {
        float,
        types.NoneType,
    }
    return field.default is None and is_optional_number


def _is_union(kind: Any) -> bool:
    """
    :return: Whether a type is one of several.
    """
    return get_origin(kind) in (Union, types.UnionType)


def _finger_speed_limit(arm: Arm) -> float:
    """
    :return: How fast the slowest finger joint of an arm can move.
    """
    opened = arm.end_effector.default_configuration(state_type=GripperState.OPEN)
    joints = opened.joint_state.connections
    return float(min(each.raw_dof.limits.upper.velocity for each in joints))


# %% the things in the fields


def body_behind(value: Any) -> Any:
    """
    :param value: What stands in a field of an action.
    :return: The body that it is about. Whatever is about no body is given back as it is.
    """
    if isinstance(value, GraspCandidate):
        return value.graspable.root
    if isinstance(value, HasRootBody):
        return value.root
    return value


def possible_names(thing: HasRootBody) -> set[str]:
    """
    :return: What somebody may call a thing in a task: by its name, or by what sort of
        thing it is, for which CRAM has the class and its synonyms.
    """
    kind = type(thing)
    parts = re.findall(r"[A-Z][a-z0-9]*|[a-z0-9]+", kind.__name__)
    joined = " ".join(parts)
    names = {thing.root.name.name, kind.__name__, joined, *parts, *kind._synonyms}
    return names | {each.lower() for each in names}
