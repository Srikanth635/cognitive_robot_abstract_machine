"""
Trying actions of a robot in kinematic simulation on a copy of the believed world, so
that the world itself is left as it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.plans.underspecified import ActionTrial, TrialBuilder
from coraplex.robot_plans.actions.base import Action
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.node import StatechartNode
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world import World


# %% what is tried
@dataclass(kw_only=True)
class ActionsOnACopy(TrialBuilder):
    """
    Actions run one after another in the copy of a world a trial is made in.
    """

    actions: list[Action]
    """
    The actions of the world copied, in the order they run.
    """

    def build_for_trial(self, *, world: World) -> StatechartNode:
        return Sequence(
            nodes=[action.rebound_to(world=world) for action in self.actions]
        )

    def carry_over_conditions(self) -> None:
        return None


# %% the trials
@dataclass(kw_only=True)
class KinematicTrials:
    """
    Tries actions in kinematic simulation, the robot avoiding collisions, on a copy of
    the world that is rolled back after every trial: reach and collisions decide, no
    forces.
    """

    world: World
    """
    The world copied, which no trial changes.
    """

    sampling_seed: int = 0
    """
    The seed anything the tried actions sample is sampled with.
    """

    trial_by_robot: dict[AbstractRobot, ActionTrial] = field(
        default_factory=dict, init=False
    )
    """
    The copy each robot's actions are tried on, taken on the first trial and kept up
    with the world afterwards.
    """

    def succeeds(self, *, robot: AbstractRobot, actions: list[Action]) -> bool:
        """
        :param robot: The robot of the world performing the actions.
        :param actions: Actions of the world, in the order they run.
        :return: Whether the actions run to their end on the copy.
        """
        if robot not in self.trial_by_robot:
            self.trial_by_robot[robot] = ActionTrial(
                executor=KinematicallySimulatedPlanExecutor(
                    context=StatechartContext.with_extensions(
                        world=self.world,
                        extensions=[
                            RobotAccess(robot=robot),
                            StatementGrounding(sampling_seed=self.sampling_seed),
                        ],
                    ),
                    collision_avoidance=True,
                ),
                trial_executor_type=KinematicallySimulatedPlanExecutor,
            )
        return self.trial_by_robot[robot].succeeds(
            rebuild=ActionsOnACopy(actions=actions)
        )
