"""
Running actions of the robot in a hypothetical world: coraplex performs each there under
physics, and the run says how it went.

Nothing of it reaches the believed world.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.executors import PhysicallySimulatedPlanExecutor, PlanOutcome
from coraplex.robot_plans.actions.base import Action
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from semantic_digital_twin.collision_checking.collision_matrix import CollisionRule
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
    AllowSelfCollisions,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor
from segmind.event_segmentation import Segmind
from typing_extensions import TYPE_CHECKING

from llm_reasoner.inner_world.failure_details import FailureDetail
from llm_reasoner.inner_world.liquid import LiquidFlow
from llm_reasoner.inner_world.physics_readiness import PhysicsReadiness
from llm_reasoner.inner_world.run_observations import (
    DetectedEvent,
    EventRecording,
    LiquidRecording,
    RunObservation,
    TrajectoryRecording,
)
from llm_reasoner.inner_world.trajectories import Trajectory
from llm_reasoner.inner_world.touched_free_objects import TouchedFreeObjects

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

    detected_events: list[DetectedEvent]
    """
    What happened to the objects lying free in the hypothetical world while the action
    ran, in the order it was detected.
    """

    liquid_flow: LiquidFlow | None
    """
    Where the liquid of the hypothetical world was while the action ran; ``None`` if it
    holds none.
    """


# %% running actions
@dataclass(kw_only=True)
class ActionRunner:
    """
    Runs actions of a robot in a hypothetical world, one after the other, each from
    where the one before left the world, the robot keeping clear of its surroundings but
    the floor it drives on and the objects its grippers already touch.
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
        trajectory_recording = TrajectoryRecording(world=world)
        event_recording = EventRecording(
            segmentation=Segmind.create_for_bodies(
                world, PhysicsReadiness(world=world).free_objects()
            )
        )
        liquid = self.hypothetical.liquid
        liquid_recording = None if liquid is None else LiquidRecording(liquid=liquid)
        observations: list[RunObservation] = [trajectory_recording, event_recording]
        if liquid_recording is not None:
            observations.append(liquid_recording)
        executor = PhysicallySimulatedPlanExecutor(
            context=StatechartContext.with_extensions(
                world=world,
                extensions=[RobotAccess(robot=robot), StatementGrounding()],
            ),
            simulation=simulation,
            collision_avoidance=True,
            extensions=list(observations),
        )
        statechart = Statechart(context=executor.context)
        statechart.add_node(node=action_in_the_hypothetical_world)
        executor.compile(statechart=statechart)
        allowed = self._allowed_contacts(robot=robot)
        world.collision_manager.put_temporary_rules_in_force(allowed)
        outcome = executor.attempt()
        for observation in observations:
            observation.observe_end(time=executor.time)
        world.collision_manager.take_temporary_rules_out_of_force(allowed)
        return ActionRun(
            action=action_in_the_hypothetical_world,
            outcome=outcome,
            duration=executor.time,
            trajectory=trajectory_recording.recorded_trajectory(),
            failure_detail=(
                None
                if outcome.failure is None
                else FailureDetail.from_failure(
                    failure=outcome.failure, statechart=statechart
                )
            ),
            detected_events=event_recording.detected_events(),
            liquid_flow=(
                None if liquid_recording is None else liquid_recording.recorded_flow()
            ),
        )

    def _allowed_contacts(self, *, robot: AbstractRobot) -> list[CollisionRule]:
        """
        :param robot: The robot of :attr:`hypothetical`.
        :return: What the robot may touch while an action is run: the floors, the
            objects lying free its grippers touch when it starts, and its own bodies
            unless :attr:`self_collisions_avoided`.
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
        rules.extend(
            TouchedFreeObjects(
                world=self.hypothetical.world, robot=robot
            ).create_allowances()
        )
        if not self.self_collisions_avoided:
            rules.append(AllowSelfCollisions(robot=robot))
        return rules
