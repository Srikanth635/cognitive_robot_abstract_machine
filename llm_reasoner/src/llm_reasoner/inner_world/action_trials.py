"""
Trying actions of the robot in a hypothetical world, alone or as a plan: coraplex
performs them there in MuJoCo while the watched bodies are observed, and nothing of them
reaches the believed world.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np

from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.executors import PhysicallySimulatedPlanExecutor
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

from llm_reasoner.inner_world.failure_evidence import FailureEvidence
from llm_reasoner.inner_world.simulated_world import SimulatedWorld
from llm_reasoner.inner_world.monitors import SituationMonitor, WatchedBodies
from llm_reasoner.inner_world.situations import SimulatedRun
from llm_reasoner.neems.trajectories import Trajectory, TrajectoryDivergence


# %% observing a plan while it runs
@dataclass(kw_only=True)
class TickedObservation(TickingExecutorExtension, ABC):
    """
    Observes the world a plan is performed in once the plan is compiled and before every
    tick, at the second of the run the ticks so far stand for.
    """

    def after_recompile(self, *, executor: StatechartExecutor) -> None:
        """
        Differs from :meth:`~cramph.executor.TickingExecutorExtension.after_recompile`
        in observing on, without starting the run anew.
        """
        return None

    def before_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Observe the world as the ticks so far left it; the first tick finds it as it was
        observed at the start.
        """
        if executor.tick_count > 0:
            self.observe(time=executor.time)

    @abstractmethod
    def observe(self, *, time: float) -> None:
        """
        Observe the world at a second of the run.

        :param time: The second of the run, counted from its start.
        """


@dataclass(kw_only=True)
class RunObservation(TickedObservation):
    """
    Has a monitor observe the world a plan is performed in, starting at rest once the
    plan is compiled.
    """

    monitor: SituationMonitor
    """
    The monitor of the world the plan is performed in.
    """

    def after_compile(self, *, executor: Executor) -> None:
        self.monitor.set_observation_period(
            period=executor.context.require_tick_duration()
        )
        self.monitor.observe_start_at_rest(time=0.0)

    def observe(self, *, time: float) -> None:
        self.monitor.observe(time=time)


@dataclass(kw_only=True)
class TrajectoryRecording(TickedObservation):
    """
    Records where every degree of freedom of the world a plan is performed in is, from
    the moment the plan is compiled on.
    """

    world: World
    """
    The world the plan is performed in.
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
        self.observe(time=0.0)

    def observe(self, *, time: float) -> None:
        self._times.append(time)
        self._positions.append(self.world.state.positions.copy())

    def recorded_trajectory(self) -> Trajectory:
        """
        :return: The trajectory recorded so far.
        """
        return Trajectory(
            times=np.array(self._times),
            degree_of_freedom_names=[
                str(self.world.get_degree_of_freedom_by_id(dof_id).name)
                for dof_id in self.world.state.ids
            ],
            positions=np.array(self._positions),
        )


# %% trying an action
@dataclass(frozen=True, kw_only=True)
class TriedAction:
    """
    How an action went when it was tried.
    """

    run: SimulatedRun
    """
    What was observed, from the start of the action to its last tick.
    """

    evidence: FailureEvidence | None
    """
    What tells why the action failed, read where it stopped; ``None`` when it succeeded.
    """

    trajectory: Trajectory
    """
    Where every degree of freedom of the world was, from the start of the action to its
    last tick.
    """


@dataclass(frozen=True, kw_only=True)
class TriedPlan:
    """
    How a plan went when its actions were tried one after the other, up to the first
    that failed; the actions after it were not tried.
    """

    tried_actions: list[TriedAction]
    """
    How each action tried went, in the order of the plan.
    """

    @property
    def evidence(self) -> FailureEvidence | None:
        """
        What tells why the plan failed, ``None`` when every action succeeded.
        """
        if not self.tried_actions:
            return None
        return self.tried_actions[-1].evidence

    def first_divergence(
        self, *, other: TriedPlan, tolerance: float = 0.0
    ) -> PlanDivergence | None:
        """
        Compares the actions both plans tried, as
        :meth:`~llm_reasoner.neems.trajectories.Trajectory.first_divergence` compares
        their trajectories.

        :param other: Another try of the same plan.
        :param tolerance: How far apart two positions may be and still count as one.
        :return: Where the two tries first parted, ``None`` when they never did.
        """
        for action_index, (tried, other_tried) in enumerate(
            zip(self.tried_actions, other.tried_actions)
        ):
            divergence = tried.trajectory.first_divergence(
                other=other_tried.trajectory, tolerance=tolerance
            )
            if divergence is not None:
                return PlanDivergence(action_index=action_index, divergence=divergence)
        return None


@dataclass(frozen=True, kw_only=True)
class PlanDivergence:
    """
    Where two tries of a plan first parted.
    """

    action_index: int
    """
    The position in the plan of the action they parted in, counted from zero.
    """

    divergence: TrajectoryDivergence
    """
    Where in the action's trajectories they parted.
    """


@dataclass(kw_only=True)
class ActionTrial:
    """
    Tries actions of a robot in a hypothetical world, one after the other, each from
    where the one before left the world and with the servos holding their joints there,
    with the robot keeping clear of its surroundings but the floor it drives on.
    """

    hypothetical: SimulatedWorld
    """
    The world the actions are tried in.
    """

    robot: AbstractRobot
    """
    The robot performing them, of the believed world or of :attr:`hypothetical`.
    """

    watched: WatchedBodies
    """
    What is watched while they are tried, of the believed world or of
    :attr:`hypothetical`.
    """

    settling_time: timedelta = field(default_factory=lambda: timedelta(seconds=1))
    """
    The simulated time the world is left to itself before each action starts, so that it
    starts at rest.
    """

    self_collisions_avoided: bool = False
    """
    Whether the robot also keeps its own bodies clear of each other, and of what it
    holds, while the actions are tried.
    """

    def try_action(self, *, action: Action) -> TriedAction:
        """
        :param action: The action, of the believed world or of :attr:`hypothetical`.
        :return: How the action went in :attr:`hypothetical`.
        """
        world = self.hypothetical.world
        simulation = self.hypothetical.simulation
        robot = world.rebind_world_entities(self.robot)
        self.hypothetical.restart_servo_set_points()
        simulation.step_simulation(self.settling_time)
        monitor = self.watched.create_monitor(world=world)
        recording = TrajectoryRecording(world=world)
        executor = PhysicallySimulatedPlanExecutor(
            context=StatechartContext.with_extensions(
                world=world,
                extensions=[RobotAccess(robot=robot), StatementGrounding()],
            ),
            simulation=simulation,
            collision_avoidance=True,
            extensions=[RunObservation(monitor=monitor), recording],
        )
        statechart = Statechart(context=executor.context)
        statechart.add_node(node=action.rebound_to(world=world))
        executor.compile(statechart=statechart)
        allowed = self.create_allowed_collision_rules()
        world.collision_manager.put_temporary_rules_in_force(allowed)
        failure = executor.attempt().failure
        evidence = (
            None
            if failure is None
            else FailureEvidence.from_failure(failure=failure, robot=robot, world=world)
        )
        world.collision_manager.take_temporary_rules_out_of_force(allowed)
        return TriedAction(
            run=monitor.observed_run(until=executor.time),
            evidence=evidence,
            trajectory=recording.recorded_trajectory(),
        )

    def try_plan(self, *, actions: list[Action]) -> TriedPlan:
        """
        Tries the actions one after the other, stopping at the first that fails.

        :param actions: The actions of the plan, of the believed world or of
            :attr:`hypothetical`.
        :return: How the plan went in :attr:`hypothetical`.
        """
        tried_actions = []
        for action in actions:
            tried = self.try_action(action=action)
            tried_actions.append(tried)
            if tried.evidence is not None:
                break
        return TriedPlan(tried_actions=tried_actions)

    def create_allowed_collision_rules(self) -> list[CollisionRule]:
        """
        :return: What the robot of :attr:`hypothetical` may touch while an action is
            tried: its floors, and the robot's own bodies unless
            :attr:`self_collisions_avoided`.
        """
        world = self.hypothetical.world
        robot = world.rebind_world_entities(self.robot)
        rules: list[CollisionRule] = [
            AllowCollisionBetweenGroups(
                body_group_a=robot.bodies_with_collision,
                body_group_b=[
                    floor.root
                    for floor in world.get_semantic_annotations_by_type(Floor)
                ],
            )
        ]
        if not self.self_collisions_avoided:
            rules.append(AllowSelfCollisions(robot=robot))
        return rules
