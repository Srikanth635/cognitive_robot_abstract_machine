"""
Finds out why a try with forces has failed: what touched what, which movement did not get
on, and which of the numbers that were decided stood in it.

Somebody looks on during the try. What becomes of it is up to the coordinator, see
:mod:`~kr_systems.coordinator.failing`::

    watch = WatchedTry.join(one=one, executor=executor)
    try:
        executor.execute()
    except PlanFailure as failure:
        step.learn_from_try(
            worked=False, source=watch.source, causes=watch.causes(failure=failure)
        )
"""

from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import dataclass, field

import mujoco
import numpy as np
from coraplex.plans.executors import PhysicallySimulatedPlanExecutor
from coraplex.plans.failures import MotionMadeNoProgress, ObjectNotHeld
from coraplex.robot_plans.actions.base import Action
from coraplex.robot_plans.actions.core.navigation import DrivesBase
from cramph.data_types import LifeCycleValue
from cramph.executor import TickingExecutorExtension
from cramph.node import StatechartNode
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianOrientation
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor
from typing_extensions import TYPE_CHECKING, Any, Iterator, Self

from kr_systems.coordinator import Cause, Decision, Open, OpenNumber, Rather, Source, Trouble
from kr_systems.coordinator.structure import WentWrong
from kr_systems.coordinator.cram.action.measuring import Observable
from kr_systems.coordinator.cram.systems.physics import SettingName
from kr_systems.coordinator.cram.action.ways import NumberName

if TYPE_CHECKING:
    from kr_systems.coordinator.cram.action.one_action import OneAction


def simulation_with_forces() -> Source:
    """
    :return: MuJoCo. It shows what slips, tips over or is in the way.
    """
    shown = {Observable.PLACE, Observable.POSTURE}
    return Source(name="MuJoCo", shows=frozenset(shown), is_simulation=True)


@dataclass(frozen=True, kw_only=True)
class SeenTouch:
    """
    Two bodies that touched each other in a try.
    """

    moving: str
    """
    The name of the part of the robot, or of the thing that the action is about.
    """

    other: str
    """
    The name of what was touched.
    """

    is_resting: bool
    """
    Whether the other one carries it, as a shelf does.
    """

    movement: str
    """
    The class of the innermost action that ran.
    """

    is_driving: bool
    """
    Whether the base was driving.
    """

    second: float
    """
    When it was, in seconds from the beginning of the try.
    """

    def __str__(self) -> str:
        """
        :return: The touch in words.
        """
        return (
            f"{self.moving} touched {self.other} during {self.movement}, "
            f"{self.second:.1f} s after the beginning"
        )


@dataclass(kw_only=True)
class WatchedTry(TickingExecutorExtension):
    """
    Looks on while an action is tried in MuJoCo.
    """

    one: OneAction
    """
    The action, with what was decided for it.
    """

    simulation: MujocoSim
    """
    The running simulation.
    """

    source: Source = field(default_factory=simulation_with_forces)
    """
    Who has seen it.
    """

    least_force: float = 0.5
    """
    How hard two bodies press on each other at least to count, in N.
    """

    steepest_support: float = 0.7
    """
    From which vertical part of the direction on, between 0 and 1, something counts as
    carrying what stands on it.
    """

    free_from: float = 0.005
    """
    From which distance on the robot counts as free from something that it has touched,
    in m.
    """

    touches: list[SeenTouch] = field(default_factory=list, init=False)
    """
    What was touched and had not been before the try, each pair once, the first one
    first.
    """

    running: list[StatechartNode] = field(default_factory=list, init=False, repr=False)
    """
    The nodes of the plan that ran when it was last looked at.
    """

    _seen: set[tuple[int, int]] | None = field(default=None, init=False, repr=False)
    """
    The pairs that are known already.
    """

    @classmethod
    def join(cls, *, one: OneAction, executor: PhysicallySimulatedPlanExecutor) -> Self:
        """
        :return: Somebody who looks on from now on.
        """
        watch = cls(one=one, simulation=executor.simulation)
        executor.extensions.append(watch)
        return watch

    # %% while it runs

    def after_tick(self, *, executor: Any) -> None:
        """
        Notes what touches each other now and did not before.
        """
        pairs = self._pairs()
        if self._seen is None:
            self._seen = {*pairs}
            return
        new = {each: rests for each, rests in pairs.items() if each not in self._seen}
        if not new:
            return
        self._seen |= {*new}
        running = [
            each
            for each in executor.statechart.nodes
            if each.life_cycle_state is LifeCycleValue.RUNNING
        ]
        actions = [each for each in running if isinstance(each, Action)]
        innermost = max(actions, key=_depth, default=None)
        for (moving, other), is_resting in new.items():
            self.touches.append(
                SeenTouch(
                    moving=self._name(body=moving),
                    other=self._name(body=other),
                    is_resting=is_resting,
                    movement="" if innermost is None else type(innermost).__name__,
                    is_driving=any(isinstance(each, DrivesBase) for each in actions),
                    second=float(self._data.time),
                )
            )

    def _pairs(self) -> dict[tuple[int, int], bool]:
        """
        :return: By what moves and what it touches, whether that only carries it. What
            the robot does with the thing itself is not among them.
        """
        model, data, force = self._model, self._data, np.zeros(6)
        found: dict[tuple[int, int], bool] = {}
        for number in range(data.ncon):
            contact = data.contact[number]
            first, second = (int(each) for each in model.geom_bodyid[contact.geom])
            if first in self._others and second not in self._others:
                first, second = second, first
            if first in self._others or second not in self._others:
                continue
            mujoco.mj_contactForce(model, data, number, force)
            if force[0] < self.least_force:
                continue
            is_steep = abs(contact.frame[2]) >= self.steepest_support
            rests = first == self._thing and is_steep
            found[first, second] = found.get((first, second), True) and rests
        return found

    @property
    def _model(self) -> mujoco.MjModel:
        """
        What MuJoCo knows of the bodies.
        """
        return self.simulation.simulator._mj_model

    @property
    def _data(self) -> mujoco.MjData:
        """
        Where they are now, and what presses on what.
        """
        return self.simulation.simulator._mj_data

    def _name(self, *, body: int) -> str:
        """
        :return: What a body is called.
        """
        return self._model.body(body).name

    @functools.cached_property
    def _thing(self) -> int:
        """
        The number of the thing in MuJoCo, or -1.
        """
        name = self.one.thing.root.name.name
        return mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, name)

    @functools.cached_property
    def _others(self) -> frozenset[int]:
        """
        The numbers of what is neither the robot, nor the thing, nor a floor.
        """
        robot, world = self.one.arm._robot, self.one.context.world
        floors = world.get_semantic_annotations_by_type(semantic_annotation_type=Floor)
        own = {each.name.name for each in robot.bodies} | {
            each.name.name for some in floors for each in some.bodies
        }
        names = {each: self._name(body=each) for each in range(1, self._model.nbody)}
        return frozenset(
            each
            for each, name in names.items()
            if name not in own and each != self._thing
        )

    # %% once it has failed

    def causes(self, *, failure: Exception | None = None) -> list[Cause]:
        """
        A movement that does not get on was told something that it cannot do, if just
        that was decided for it. Otherwise it is what was touched first.

        :param failure: What ended the plan; none if it ended by itself, and not as
            wanted.
        :return: What most likely made the try fail; nothing if nobody can tell.
        """
        stalled = []
        if isinstance(failure, MotionMadeNoProgress):
            stalled = failure.no_progress.stalled_tasks
        has_arrived = bool(stalled) and not any(
            isinstance(each, DrivesBase) for each in _behind(stalled)
        )
        found = self._from_numbers(stalled=stalled) if has_arrived else []
        if found:
            return found
        touches = self._unwanted_touches
        if touches:
            return self._from_touch(touch=touches[-1 if has_arrived else 0])
        return self._from_the_rest(failure=failure, stalled=stalled)

    @property
    def leaning_at_the_end(self) -> list[SeenTouch]:
        """
        What the robot has touched and is still not free from after an action that was
        done.

        As far as the action goes, that is no failure, but no other can begin from
        there.
        """
        thing = self.one.thing.root.name.name
        return [
            each
            for each in self.touches
            if each.moving != thing and self._distance(touch=each) < self.free_from
        ]

    def _distance(self, *, touch: SeenTouch) -> float:
        """
        :return: How far two bodies that touched each other are apart by now, in m, and
            no more than what counts as free.
        """
        moving, other = (
            np.flatnonzero(self._model.geom_bodyid == self._model.body(name).id)
            for name in (touch.moving, touch.other)
        )
        return min(
            mujoco.mj_geomDistance(
                self._model, self._data, one, another, self.free_from, None
            )
            for one in moving
            for another in other
        )

    @property
    def _unwanted_touches(self) -> list[SeenTouch]:
        """
        What was touched first on a drive, since nothing is to be touched then, and what
        was touched first otherwise, without what only carries the thing.
        """
        on_a_drive = [each for each in self.touches if each.is_driving]
        otherwise = [
            each for each in self.touches if not (each.is_driving or each.is_resting)
        ]
        return [*on_a_drive[:1], *otherwise[:1]]

    def _from_touch(self, *, touch: SeenTouch) -> list[Cause]:
        """
        On a drive, too little room was left.

        Otherwise it is where the thing goes, or how it is held.
        """
        went_wrong = WentWrong(
            trouble=Trouble.TOUCHED,
            movement=touch.movement,
            moving=self._role(name=touch.moving),
            other=self._role(name=touch.other),
        )
        clearance = self._decision(name=NumberName.OBSTACLE_CLEARANCE)
        is_about_the_drive = touch.is_driving and clearance is not None
        decision = clearance if is_about_the_drive else self._choice
        if decision is None:
            return []
        return [
            Cause(
                decision=decision,
                went_wrong=went_wrong,
                rather=Rather.HIGHER if is_about_the_drive else Rather.ANOTHER,
                because=str(touch),
            )
        ]

    def _from_numbers(self, *, stalled: list[StatechartNode]) -> list[Cause]:
        """
        :return: The numbers that were decided and stand in a movement that did not get
            on. Of several that fit, it is the one that is called most alike. How fast
            something moves along says nothing about a turn.
        """
        found: dict[str, Cause] = {}
        action = self.one.follower.node
        for task in stalled:
            is_turning = isinstance(task, CartesianOrientation)
            for node in _up_to(node=task, end=action):
                for name, value in _numbers_in(node=node):
                    if is_turning and "linear" in name:
                        continue
                    fitting = [
                        each
                        for each in self._numbers_in_question()
                        if math.isclose(each.number, value, rel_tol=1e-6)
                    ]
                    if not fitting:
                        continue
                    alike = [_words_shared(each.field, name) for each in fitting]
                    if max(alike) == 0:
                        continue
                    decision = fitting[alike.index(max(alike))]
                    found.setdefault(
                        decision.field,
                        self._not_carried_out(decision=decision, node=node),
                    )
        return [*found.values()]

    def _not_carried_out(self, *, decision: Decision, node: StatechartNode) -> Cause:
        """
        :return: That a movement did not get on with a number. A speed was too low then,
            since friction and what gives way hold it back.
        """
        number = self.one.step.open_field(name=decision.field)
        is_speed = self._is_speed(number=number)
        movement = type(node).__name__
        return Cause(
            decision=decision,
            went_wrong=WentWrong(trouble=Trouble.NOT_CARRIED_OUT, movement=movement),
            rather=Rather.HIGHER if is_speed else Rather.ANOTHER,
            because=f"{movement} did not get on with {decision.number:g} for "
            f"{decision.field}, and nothing was in its way",
        )

    def _from_the_rest(
        self, *, failure: Exception | None, stalled: list[StatechartNode]
    ) -> list[Cause]:
        """
        :return: That it did not end as wanted with what was chosen, without anybody
            knowing more.
        """
        choice = self._choice
        if choice is None:
            return []
        is_lost = isinstance(failure, ObjectNotHeld)
        press = self.one.step.settings.get(SettingName.PRESS)
        movement = type(stalled[0]).__name__ if stalled else ""
        trouble = Trouble.LOST if is_lost else Trouble.NOT_AS_WANTED
        because = "it did not end as wanted" if failure is None else str(failure)
        return [
            Cause(
                decision=press if is_lost and press is not None else choice,
                went_wrong=WentWrong(trouble=trouble, movement=movement),
                rather=Rather.HIGHER if is_lost else Rather.ANOTHER,
                because=because,
            )
        ]

    # %% what was decided

    @property
    def _choice(self) -> Decision | None:
        """
        What was chosen for the open field, if anything was.
        """
        decision = self.one.step.decisions.get(self.one.open)
        return decision if decision is not None and decision.is_made else None

    def _decision(self, *, name: str) -> Decision | None:
        """
        :return: What was decided for a number, also if it stayed as usual.
        """
        decision = self.one.step.decisions.get(name)
        return decision if decision is not None and decision.is_made else None

    def _numbers_in_question(self) -> Iterator[Decision]:
        """
        :return: The decisions for the numbers that somebody gave a reason for. A speed
            that is as high as usual was not too low, so it is not among them.
        """
        for name in self.one.numbers_decided:
            decision = self.one.step.decisions[name]
            number = self.one.step.open_field(name=name)
            if self._is_speed(number=number) and decision.number >= number.usual:
                continue
            yield decision

    @staticmethod
    def _is_speed(*, number: Open) -> bool:
        """
        :return: Whether a number says how fast something goes.
        """
        return isinstance(number, OpenNumber) and number.unit.endswith("/s")

    def _role(self, *, name: str) -> str:
        """
        :return: What stands for a body in what is kept: the role of the thing, "the
            robot", or the sort of thing that it is part of.
        """
        if name == self.one.thing.root.name.name:
            return next(iter(self.one.things)).replace("_", " ")
        world, robot = self.one.context.world, self.one.arm._robot
        if any(each.name.name == name for each in robot.bodies):
            return "the robot"
        kinds = {
            type(each).__name__
            for each in world.semantic_annotations
            if isinstance(each, HasRootBody) and each.root.name.name == name
        }
        return " and ".join(sorted(kinds)) or "something around"


# %% looking at a plan


def _depth(node: StatechartNode) -> int:
    """
    :return: How many nodes are above a node of a plan.
    """
    return sum(1 for _ in _above(node))


def _above(node: StatechartNode) -> Iterator[StatechartNode]:
    """
    :return: Everything above a node, the closest one first.
    """
    while node.parent_node is not None:
        node = node.parent_node
        yield node


def _behind(nodes: list[StatechartNode]) -> Iterator[StatechartNode]:
    """
    :return: All of the nodes with everything above them.
    """
    for each in nodes:
        yield each
        yield from _above(each)


def _up_to(
    *, node: StatechartNode, end: StatechartNode | None
) -> Iterator[StatechartNode]:
    """
    :return: A node and what is above it, below the action itself, in which all of its
        numbers stand.
    """
    for each in (node, *_above(node)):
        if each is end:
            return
        yield each


def _numbers_in(*, node: StatechartNode) -> Iterator[tuple[str, float]]:
    """
    :return: By the name of the field, the numbers that stand in a node.
    """
    for each in dataclasses.fields(node):
        value = getattr(node, each.name, None)
        if isinstance(value, int | float) and not isinstance(value, bool):
            yield each.name, float(value)


def _words_shared(one: str, other: str) -> int:
    """
    :return: How many words two names of fields have in common.
    """
    return len({*one.split("_")} & {*other.split("_")})
