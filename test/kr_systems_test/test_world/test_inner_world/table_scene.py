"""
CRAM's own demonstration of the HSR, which takes something from a counter and puts it on
a table, with a glass instead of milk and a vase beside the goal.
"""

from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import coraplex
import mujoco
import numpy as np
import trimesh

sys.path.append(
    str(Path(coraplex.__file__).parents[2] / "demos" / "coraplex_hsr_mujoco_demo")
)

import demo
from coraplex.plans.executors import (
    KinematicallySimulatedPlanExecutor,
    PhysicallySimulatedPlanExecutor,
    PlanExecutor,
)
from cramph.composites import Sequence
from cramph.statechart import Statechart
from kr_systems.world.inner_world import MotionRecorder
from krrood.entity_query_language.factories import a, variable_from
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    DrinkingContainer,
    Vase,
)
from semantic_digital_twin.world import World


def cylinder(*, name: str, radius: float, height: float) -> demo.BodySpecification:
    """
    :return: A round thing that nothing but its weight keeps in place.
    """
    path = f"{tempfile.mkdtemp()}/{name}.stl"
    trimesh.creation.cylinder(radius=radius, height=height, sections=32).export(path)
    return demo.BodySpecification.mesh(
        name=name,
        filename=path,
        connection_specification=demo.Connection6DoFSpecification(),
    )


@dataclass(kw_only=True)
class GlassOnTheTable(demo.MilkTransportDemonstration):
    """
    The demonstration with the glass.
    """

    vase_beside_goal: tuple[float, float] | None = None
    """
    Where the vase stands from the goal, in metres.
    """

    goals_to_the_side: tuple[float, ...] | None = None
    """
    How far beside the usual goal the glass may stand. The robot chooses among several.
    """

    only_pick_up: bool = False
    """
    Whether it stops with the glass in the hand.
    """

    executor_type: type[PlanExecutor] = KinematicallySimulatedPlanExecutor

    recorder: MotionRecorder = field(init=False)
    """
    Watches the run.
    """

    def populate_scene(self, *, world: World) -> None:
        glass = demo.SemanticAnnotationWithRootSpecification(
            name="glass",
            semantic_annotation_type=DrinkingContainer,
            root_specification=cylinder(name="glass", radius=0.035, height=0.12),
        ).spawn(world=world)
        demo.ContactParameters.create_for_grasped_object().apply_to(bodies=[glass.root])
        glass.root.parent_connection.origin = self.pose_on(
            world=world, surface="counter"
        ).to_coordinate_change()
        if self.vase_beside_goal is None:
            return
        vase = demo.SemanticAnnotationWithRootSpecification(
            name="vase",
            semantic_annotation_type=Vase,
            root_specification=cylinder(name="vase", radius=0.035, height=0.25),
        ).spawn(world=world)
        goal = self.pose_on(world=world, surface="table")
        x, y = self.vase_beside_goal
        vase.root.parent_connection.origin = (
            demo.HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=float(goal.x) + x,
                y=float(goal.y) + y,
                z=0.7 + 0.125,
                reference_frame=world.root,
            )
        )

    @staticmethod
    def glass(*, world: World) -> DrinkingContainer:
        """
        :return: The glass.
        """
        return world.get_semantic_annotations_by_type(
            semantic_annotation_type=DrinkingContainer
        )[0]

    def pose_on(self, *, world: World, surface: str) -> demo.Pose3Dimensional:
        """
        :return: Where the glass stands on the counter or on the table.
        """
        return self._milk_pose_on(
            surface=world.get_body_by_name(name=surface), milk=self.glass(world=world)
        )

    def create_executor(self, *, world: World) -> PlanExecutor:
        executor = super().create_executor(world=world)
        robot = world.get_semantic_annotations_by_type(
            semantic_annotation_type=self.used_robot
        )[0]
        self.recorder = MotionRecorder.for_robot(robot=robot)
        executor.extensions.append(self.recorder)
        return executor

    def build_statechart(self, *, context: demo.StatechartContext) -> Statechart:
        world = context.world
        robot = context.require_extension(extension_type=demo.RobotAccess).robot
        [arm], glass = robot.all_arms, self.glass(world=world)
        taking = self._standing_pose_facing(
            milk_pose=self.pose_on(world=world, surface="counter")
        )
        target = self.pose_on(world=world, surface="table")
        steps = [
            demo.MoveTorsoAction(torso_state=demo.TorsoState.HIGH),
            demo.ParkArmsAction(arms=robot.all_arms),
            demo.NavigateAction(planar_goal_pose=taking),
            demo.PickUpAction(
                grasp_candidate=self._grasp_from(standing_pose=taking, milk=glass),
                arm=arm,
            ),
        ]
        if not self.only_pick_up:
            steps += [
                demo.NavigateAction(
                    planar_goal_pose=self._standing_pose_facing(milk_pose=target)
                ),
                self._placing(arm=arm, glass=glass, target=target),
            ]
        statechart = Statechart(context=context)
        statechart.add_node(node=Sequence(nodes=steps))
        return statechart

    def _placing(self, *, arm, glass, target):
        """
        :return: The action that puts the glass down, with the goal left open if there
            are several.
        """
        if self.goals_to_the_side is None:
            return demo.PlaceAction(arm=arm, graspable=glass, goal_pose=target)
        goals = [
            demo.Pose3Dimensional.from_xyz_rpy(
                x=float(target.x),
                y=float(target.y) + side,
                z=float(target.z),
                yaw=np.pi,
                reference_frame=target.reference_frame,
            )
            for side in self.goals_to_the_side
        ]
        return a(demo.PlaceAction)(
            arm=arm, graspable=glass, goal_pose=variable_from(goals)
        )


@dataclass(kw_only=True)
class GlassWithForces(GlassOnTheTable):
    """
    The same, with the whole robot in MuJoCo.
    """

    executor_type: type[PlanExecutor] = PhysicallySimulatedPlanExecutor

    def build_simulation(self, *, world: World) -> MujocoSim:
        simulation = super().build_simulation(world=world)
        prepare(simulation=simulation)
        return simulation


def prepare(*, simulation: MujocoSim, weight: float = 0.45) -> None:
    """
    Gives the glass a usual weight and friction, and the hand a usual strength.
    """
    model, data = simulation.simulator._mj_model, simulation.simulator._mj_data
    glass = model.body("glass").id
    share = weight / model.body_mass[glass]
    model.body_mass[glass] *= share
    model.body_inertia[glass] *= share
    mujoco.mj_setConst(model, data)
    geoms = model.geom_bodyid == glass
    model.geom_priority[geoms], model.geom_friction[geoms, 0] = 2, 0.5
    motor = model.actuator("hand_motor_joint_servo").id
    model.actuator_forcerange[motor] = -3.0, 3.0
