"""
The plan of driving to a stance and picking something up, run with the reasoner's
orchestrator deciding what is picked up and how.
"""

from __future__ import annotations

from dataclasses import dataclass

from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor, PlanOutcome
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from krrood.entity_query_language.factories import a, variable
from krrood_spatial_math.spatial_types import Pose2D
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable

from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.orchestrator import Orchestrator
from llm_reasoner.resolver.backend import LanguageModelBackend


# %% the plan
@dataclass(kw_only=True)
class PickUpFromStance:
    """
    The robot drives to :attr:`stance` and picks something up, the grasp and the arm
    left open among the grasps :attr:`belief_state` keeps of :attr:`graspable`, or of
    every graspable thing, and every arm of its world, for :attr:`orchestrator` to give.
    """

    belief_state: BeliefState
    """
    The robot's belief over the world the plan changes, whose grasps the pick-up chooses
    among.
    """

    robot: AbstractRobot
    """
    The robot performing the plan.
    """

    orchestrator: Orchestrator
    """
    The agent asked for the grasp and the arm of the pick-up.
    """

    stance: Pose2D
    """
    Where the robot's base drives to before it picks something up.
    """

    graspable: IsGraspable | None = None
    """
    The thing to pick up, or ``None`` to leave open which thing is picked up.
    """

    def run(self) -> PlanOutcome:
        """
        Run the plan in kinematic simulation, the robot avoiding collisions.

        :return: How the plan ended.
        """
        world = self.belief_state.world
        executor = KinematicallySimulatedPlanExecutor(
            context=StatechartContext.with_extensions(
                world=world,
                extensions=[
                    RobotAccess(robot=self.robot),
                    StatementGrounding(
                        query_backend=LanguageModelBackend(
                            orchestrator=self.orchestrator
                        )
                    ),
                ],
            ),
            collision_avoidance=True,
        )
        grasp = variable(
            GraspCandidate,
            domain=[
                referent
                for referent in self.belief_state.referents()
                if isinstance(referent, GraspCandidate)
            ]
            if self.graspable is None
            else self.belief_state.grasps.grasps_of(graspable=self.graspable),
        )
        pick_up = a(PickUpAction)(
            grasp_candidate=grasp,
            arm=variable(Arm, domain=world.get_semantic_annotations_by_type(Arm)),
        )
        if self.graspable is not None:
            pick_up.where(grasp.graspable == self.graspable)
        statechart = Statechart(context=executor.context)
        statechart.add_node(
            node=Sequence(nodes=[NavigateAction(planar_goal_pose=self.stance), pick_up])
        )
        executor.compile(statechart=statechart)
        return executor.attempt()
