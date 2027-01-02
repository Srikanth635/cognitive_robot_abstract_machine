"""
What goes along with a plan while it runs: the numbers and careful ways that were decided
are written into its actions, and what really ran is seen and learned from.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field

from kr_systems.careful_execution.touch_nothing_on_the_way import TouchNothingOnTheWay
from kr_systems.coordinator.cram.grasping.closing import CloseToWidthAsFastAsDecided
from kr_systems.coordinator.cram.grasping.pressing import PressesAsDecided
from kr_systems.coordinator.cram.action.why_it_failed import WatchedTry
from kr_systems.cram_interface.plans import (
    ConfigurationTransformation,
    PhysicallySimulatedPlanExecutor,
    PlanExecutor,
    PlanRewriting,
    PlanTransformation,
)
from kr_systems.cram_interface.simulation import MujocoSim
from kr_systems.cram_interface.statecharts import (
    Executor,
    LifeCycleValue,
    StatechartNode,
    TickingExecutorExtension,
)
from kr_systems import Happening
from kr_systems.language_model_backend.held_by_forces import HeldByForces
from typing_extensions import TYPE_CHECKING, ClassVar, Self

if TYPE_CHECKING:
    from kr_systems.language_model_backend.backend import SharedByCopies


@dataclass(kw_only=True)
class AsThought(PlanTransformation[StatechartNode], ABC):
    """
    Hands a node of the plan to what was decided for it, whatever statement it came
    from.

    The statements are only filled while the plan runs, so nobody can say beforehand
    which careful ways there will be.
    """

    is_before_expanding: ClassVar[bool]
    """
    Whether it changes the settings of a node, and not what is around it.
    """

    shared: SharedByCopies = field(repr=False)
    """
    What the backend has decided so far.
    """

    def __deepcopy__(self, memo: dict) -> Self:
        """
        Trials share it with the plan, so that nothing gets lost in a copy.
        """
        return self

    def _fitting(self, *, plan_node: StatechartNode) -> list[PlanTransformation]:
        """
        :return: What was decided to be added to a node.
        """
        return [
            each
            for thought in self.shared.thoughts
            if not thought.is_over
            for each in thought.transformations
            if isinstance(each, ConfigurationTransformation) is self.is_before_expanding
            and each.matches_node(plan_node=plan_node)
            and each.is_applicable(plan_node=plan_node)
        ]

    def is_applicable(self, *, plan_node: StatechartNode) -> bool:
        return bool(self._fitting(plan_node=plan_node))

    def apply(self, *, plan_node: StatechartNode) -> None:
        for each in self._fitting(plan_node=plan_node):
            each.apply(plan_node=plan_node)


@dataclass(kw_only=True)
class ConfiguredAsThought(AsThought, ConfigurationTransformation[StatechartNode]):
    """
    Writes what was decided into an action before it expands.
    """

    is_before_expanding: ClassVar[bool] = True
    """
    Whether it changes the settings of a node, and not what is around it.
    """


@dataclass(kw_only=True)
class DoneAsThought(AsThought, PlanTransformation[StatechartNode]):
    """
    Puts the careful ways around what an action expands into.
    """

    is_before_expanding: ClassVar[bool] = False
    """
    Whether it changes the settings of a node, and not what is around it.
    """


@dataclass(kw_only=True)
class Onlooker(TickingExecutorExtension):
    """
    Sees which of the actions that were offered really runs, and has each judged as soon
    as it is over, before the next one changes the world.
    """

    shared: SharedByCopies = field(repr=False)
    """
    What the backend has decided so far.
    """

    def after_tick(self, *, executor: Executor) -> None:
        """
        Looks at every statement that is not over.
        """
        for thought in [*self.shared.thoughts]:
            if thought.is_over or not thought.is_at_home:
                continue
            for each in thought.followers:
                each.after_tick(executor=executor)
            node = thought.one.follower.node
            if node is not None and node.life_cycle_state is LifeCycleValue.SUCCEEDED:
                thought.finish(done=True)


@dataclass(kw_only=True)
class PressesAsThought(TickingExecutorExtension):
    """
    Lets the fingers press as hard as was decided for whichever action takes something.
    """

    shared: SharedByCopies = field(repr=False)
    """
    What the backend has decided so far.
    """

    simulation: MujocoSim
    """
    The running simulation.
    """

    def after_tick(self, *, executor: Executor) -> None:
        """
        Looks at everything that is taken and is not over.
        """
        thoughts = [
            each
            for each in self.shared.thoughts
            if not each.is_over and each.is_at_home
        ]
        for thought in thoughts:
            if Happening.TAKEN in thought.one.happens:
                pressing = PressesAsDecided(one=thought.one, simulation=self.simulation)
                pressing.after_tick(executor=executor)


@dataclass(kw_only=True)
class WatchedAsThought(TickingExecutorExtension):
    """
    Has somebody look on what touches what, for the statement that is next.
    """

    shared: SharedByCopies = field(repr=False)
    """
    What the backend has decided so far.
    """

    simulation: MujocoSim
    """
    The running simulation.
    """

    def after_tick(self, *, executor: Executor) -> None:
        """
        Looks at the first statement that is not over.
        """
        thought = next(
            (
                each
                for each in self.shared.thoughts
                if not each.is_over and each.is_at_home
            ),
            None,
        )
        if thought is None:
            return
        if thought.watch is None:
            thought.watch = WatchedTry(one=thought.one, simulation=self.simulation)
        thought.watch.after_tick(executor=executor)


@dataclass(kw_only=True)
class WeighsAsThought(TickingExecutorExtension):
    """
    Has whatever is carried weighed, for every statement that is not over.
    """

    shared: SharedByCopies = field(repr=False)
    """
    What the backend has decided so far.
    """

    simulation: MujocoSim
    """
    The running simulation.
    """

    def after_tick(self, *, executor: Executor) -> None:
        """
        Looks at the forces on the thing of each statement.
        """
        for thought in self.shared.thoughts:
            if thought.is_over or not thought.is_at_home:
                continue
            one = thought.one
            weighing = one.weighing or one.weigh_in(simulation=self.simulation)
            weighing.after_tick(executor=executor)


def join(*, shared: SharedByCopies, executor: PlanExecutor) -> None:
    """
    Has the plan of an executor, and everything that it tries in a copy of the world,
    carried out as it was decided.
    """
    added = [
        ConfiguredAsThought(shared=shared),
        DoneAsThought(shared=shared),
        TouchNothingOnTheWay(),
    ]
    context, supplied = executor.context, executor.supplied_context_extensions
    rewriting = context.get_extension(extension_type=PlanRewriting)
    if rewriting is None:
        context.add_extension(extension=PlanRewriting(transformations=[*added]))
    else:
        rewriting.transformations[:0] = added
    for_trials = next(
        (each for each in supplied if isinstance(each, PlanRewriting)), None
    )
    if for_trials is None:
        supplied.append(PlanRewriting(transformations=[*added]))
    elif for_trials is not rewriting:
        for_trials.transformations[:0] = added
    shared.helpers.look_along_the_way.join(executor=executor)
    shared.helpers.reach_before_trying.join(executor=executor)
    if isinstance(executor, PhysicallySimulatedPlanExecutor):
        CloseToWidthAsFastAsDecided.take_over(executor=executor)
        seen = {"shared": shared, "simulation": executor.simulation}
        executor.extensions += [
            PressesAsThought(**seen),
            WatchedAsThought(**seen),
            WeighsAsThought(**seen),
            HeldByForces(shared=shared),
        ]
    executor.extensions.append(Onlooker(shared=shared))
    for each in shared.coordinator.listeners:
        each.join(executor=executor)
