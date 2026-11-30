"""
Trying an action of the robot in a hypothetical world: coraplex performs it there in
MuJoCo while the watched bodies are observed, and nothing of it reaches the believed
world.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.executors import PhysicallySimulatedPlanExecutor
from coraplex.plans.failures import PlanFailure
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

from llm_reasoner.inner_world.mirror import HypotheticalWorld
from llm_reasoner.inner_world.monitors import SituationMonitor, WatchedBodies
from llm_reasoner.inner_world.situations import SimulatedRun


# %% observing a plan while it runs
@dataclass(kw_only=True)
class RunObservation(TickingExecutorExtension):
    """
    Has a monitor observe the world a plan is performed in: at rest once the plan is
    compiled, and before every tick, at the second of the run the ticks stand for.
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
            self.monitor.observe(time=executor.time)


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

    failure: PlanFailure | None
    """
    Why the action failed, ``None`` when it succeeded.
    """


@dataclass(kw_only=True)
class ActionTrial:
    """
    Tries actions of a robot in a hypothetical world, one after the other, each from
    where the one before left the world, with the robot keeping clear of its
    surroundings but the floor it drives on.
    """

    hypothetical: HypotheticalWorld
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
        simulation.step_simulation(self.settling_time)
        monitor = self.watched.create_monitor(world=world)
        executor = PhysicallySimulatedPlanExecutor(
            context=StatechartContext.with_extensions(
                world=world,
                extensions=[RobotAccess(robot=robot), StatementGrounding()],
            ),
            simulation=simulation,
            collision_avoidance=True,
            extensions=[RunObservation(monitor=monitor)],
        )
        statechart = Statechart(context=executor.context)
        statechart.add_node(node=action.rebound_to(world=world))
        executor.compile(statechart=statechart)
        allowed = self.create_allowed_collision_rules()
        world.collision_manager.put_temporary_rules_in_force(allowed)
        failure = executor.attempt().failure
        world.collision_manager.take_temporary_rules_out_of_force(allowed)
        return TriedAction(
            run=monitor.observed_run(until=executor.time), failure=failure
        )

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
