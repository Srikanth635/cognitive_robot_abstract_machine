"""
Running actions of the robot in a hypothetical world: coraplex performs each there under
physics, and the run says how it went.

Nothing of it reaches the believed world.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.executors import PhysicallySimulatedPlanExecutor, PlanOutcome
from coraplex.robot_plans.actions.base import Action
from cramph.context import StatechartContext
from cramph.executor import Executor, StatechartExecutor, TickingExecutorExtension
from cramph.statechart import Statechart
from semantic_digital_twin.collision_checking.collision_matrix import CollisionRule
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
    AllowSelfCollisions,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor
from semantic_digital_twin.world import World
from typing_extensions import TYPE_CHECKING

from llm_reasoner.inner_world.failure_details import FailureDetail
from llm_reasoner.inner_world.trajectories import Trajectory

if TYPE_CHECKING:
    from llm_reasoner.inner_world.isaac_hypothetical_world import (
        IsaacHypotheticalWorld,
    )


# %% how an action went
@dataclass(frozen=True, kw_only=True)
class ActionRun:
    """
    How an action of the robot went in a hypothetical world.
    """

    action: Action
    """
    The action as it was run: a copy of the one given, whose robot parts and objects are
    those of the hypothetical world.
    """

    outcome: PlanOutcome
    """
    Whether the action succeeded, and why it failed if it did not.
    """

    duration: float
    """
    How many simulated seconds the action took from its start to its end, the settling
    before it left out.
    """

    trajectory: Trajectory
    """
    Where every degree of freedom of the hypothetical world was while the action ran.
    """

    failure_detail: FailureDetail | None
    """
    Why the action failed, as data; ``None`` if it succeeded.
    """


# %% recording where everything is
@dataclass(kw_only=True)
class TrajectoryRecording(TickingExecutorExtension):
    """
    Records where every degree of freedom of the world an action is run in is: once the
    action is compiled, before every tick but the first, and when it is told the run
    ended.
    """

    world: World
    """
    The world the action is run in.
    """

    _times: list[float] = field(default_factory=list, init=False)
    """
    The seconds of the run recorded so far.
    """

    _positions: list[np.ndarray] = field(default_factory=list, init=False)
    """
    The positions of the degrees of freedom at each second in :attr:`_times`.
    """

    def after_compile(self, *, executor: Executor) -> None:
        self._record(time=0.0)

    def after_recompile(self, *, executor: StatechartExecutor) -> None:
        """
        Differs from :meth:`~cramph.executor.TickingExecutorExtension.after_recompile`
        in recording nothing, since the run goes on.
        """
        return None

    def before_tick(self, *, executor: StatechartExecutor) -> None:
        if executor.tick_count > 0:
            self._record(time=executor.time)

    def record_end_of_run(self, *, time: float) -> None:
        """
        Record where the run left the world, unless it ended before its first tick.

        :param time: The second of the run it ended at, counted from its start.
        """
        if time > self._times[-1]:
            self._record(time=time)

    def _record(self, *, time: float) -> None:
        """
        :param time: The second of the run the world is at, counted from its start.
        """
        self._times.append(time)
        self._positions.append(self.world.state.positions.copy())

    def recorded_trajectory(self) -> Trajectory:
        """
        :return: The trajectory recorded so far.
        """
        return Trajectory(
            times=np.array(self._times),
            degree_of_freedom_ids=list(self.world.state.ids),
            positions=np.array(self._positions),
        )


# %% running actions
@dataclass(kw_only=True)
class ActionRunner:
    """
    Runs actions of a robot in a hypothetical world, one after the other, each from
    where the one before left the world, the robot keeping clear of its surroundings but
    the floor it drives on.
    """

    hypothetical: IsaacHypotheticalWorld
    """
    The world the actions are run in.
    """

    robot: AbstractRobot
    """
    The robot performing the actions, of the believed world or of a copy of it.
    """

    settling_time: timedelta = field(default_factory=lambda: timedelta(seconds=1))
    """
    The simulated time the world is left to itself before each action starts, so that
    the action starts with the world at rest.
    """

    self_collisions_avoided: bool = False
    """
    Whether the robot also keeps its own bodies clear of each other while the actions
    are run.
    """

    def run_action(self, *, action: Action) -> ActionRun:
        """
        :param action: The action, of the believed world or of a copy of it; it is left
            as it is.
        :return: How the action went in :attr:`hypothetical`.

        .. note:: A pose among the action's parameters keeps the reference frame it was
            given with, since rebinding an action leaves poses as they are.
        """
        world = self.hypothetical.world
        simulation = self.hypothetical.simulation
        robot = world.rebind_world_entities(self.robot)
        action_in_the_hypothetical_world = action.rebound_to(world=world)
        simulation.step_simulation(self.settling_time)
        recording = TrajectoryRecording(world=world)
        executor = PhysicallySimulatedPlanExecutor(
            context=StatechartContext.with_extensions(
                world=world,
                extensions=[RobotAccess(robot=robot), StatementGrounding()],
            ),
            simulation=simulation,
            collision_avoidance=True,
            extensions=[recording],
        )
        statechart = Statechart(context=executor.context)
        statechart.add_node(node=action_in_the_hypothetical_world)
        executor.compile(statechart=statechart)
        allowed = self._allowed_contacts(robot=robot)
        world.collision_manager.put_temporary_rules_in_force(allowed)
        outcome = executor.attempt()
        recording.record_end_of_run(time=executor.time)
        world.collision_manager.take_temporary_rules_out_of_force(allowed)
        return ActionRun(
            action=action_in_the_hypothetical_world,
            outcome=outcome,
            duration=executor.time,
            trajectory=recording.recorded_trajectory(),
            failure_detail=(
                None
                if outcome.failure is None
                else FailureDetail.from_failure(
                    failure=outcome.failure, statechart=statechart
                )
            ),
        )

    def _allowed_contacts(self, *, robot: AbstractRobot) -> list[CollisionRule]:
        """
        :param robot: The robot of :attr:`hypothetical`.
        :return: What the robot may touch while an action is run: the floors, and its
            own bodies unless :attr:`self_collisions_avoided`.
        """
        rules: list[CollisionRule] = [
            AllowCollisionBetweenGroups(
                body_group_a=robot.bodies_with_collision,
                body_group_b=[
                    floor.root
                    for floor in self.hypothetical.world.get_semantic_annotations_by_type(
                        Floor
                    )
                ],
            )
        ]
        if not self.self_collisions_avoided:
            rules.append(AllowSelfCollisions(robot=robot))
        return rules
