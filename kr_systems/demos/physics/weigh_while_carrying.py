"""
The HSR carries one can of soup from a counter to a table in MuJoCo, and physics learns
what it weighs. The digital twin does not say it, and no language model is asked::

    python weigh_while_carrying.py
"""

from __future__ import annotations

import logging
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import coraplex
import mujoco
import trimesh
from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.actions.base import Action
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from kr_systems.coordinator import Coordinator
from kr_systems.coordinator.cram import (
    OneAction,
    PhysicsGuard,
    PhysicsTopic,
    SettingName,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Milk,
    TomatoSoup,
)
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.contact import ContactParameters

sys.path.insert(
    0, str(Path(coraplex.__file__).parents[2] / "demos" / "coraplex_hsr_mujoco_demo")
)
from demo import MilkTransportDemonstration, SceneBody  # noqa: E402


@dataclass(kw_only=True)
class CarriesCan(MilkTransportDemonstration):
    """
    The demonstration of CRAM with a can of soup, whose press physics works out.
    """

    guard: PhysicsGuard = field(
        default_factory=lambda: PhysicsGuard(switched_on=frozenset({PhysicsTopic.GRIP}))
    )
    """
    The physics system, which learns from the run.
    """

    mass: float = 0.349
    """
    What the can weighs in the simulation, in kilograms, as in the YCB set of objects.

    Nobody tells the robot.
    """

    radius: float = 0.033
    """
    The radius of the can, in metres.
    """

    height: float = 0.10
    """
    The height of the can, in metres.
    """

    grasp_height: float = 0.01
    """
    How far above its middle the can is held, in metres.
    """

    can: TomatoSoup | None = field(default=None, init=False)
    """
    The can, once the scene is there.
    """

    ones: list[OneAction] = field(default_factory=list, init=False)
    """
    Taking the can, and putting it down.
    """

    def is_scene_populated(self, *, world: World) -> bool:
        """
        :return: Whether the can is there.
        """
        return self.can is not None

    def populate_scene(self, *, world: World) -> None:
        """
        Puts the can where the demonstration has its milk, and calls it milk as well, so
        that the plan finds it.
        """
        path = Path(tempfile.mkdtemp()) / "can.stl"
        trimesh.creation.cylinder(
            radius=self.radius, height=self.height, sections=32
        ).export(path)
        self.can = SemanticAnnotationWithRootSpecification(
            name="tomato_soup",
            semantic_annotation_type=TomatoSoup,
            root_specification=BodySpecification.mesh(
                name="tomato_soup",
                filename=str(path),
                connection_specification=Connection6DoFSpecification(),
            ),
        ).spawn(world=world)
        with world.modify_world():
            world.add_semantic_annotation(semantic_annotation=Milk(root=self.can.root, mass_density=None))
        ContactParameters.create_for_grasped_object().apply_to(bodies=[self.can.root])
        self.can.root.parent_connection.origin = self._milk_pose_on(
            surface=world.get_body_by_name(name=SceneBody.COUNTER), milk=self.can
        ).to_coordinate_change()

    def start_simulation(self, *, world: World) -> None:
        """
        Gives the can its weight, which only MuJoCo knows.
        """
        super().start_simulation(world=world)
        model = self.simulation.simulator._mj_model
        body = model.body(self.can.root.name.name).id
        factor = self.mass / model.body_mass[body]
        model.body_mass[body] *= factor
        model.body_inertia[body] *= factor
        # It works in data of its own, since it puts everything back to where it began.
        mujoco.mj_setConst(model, mujoco.MjData(model))

    def create_executor(self, *, world: World) -> object:
        """
        :return: What runs the plan, with both actions decided.
        """
        executor = super().create_executor(world=world)
        robot = executor.context.require_extension(extension_type=RobotAccess).robot
        self.ones = [
            self._decided(action=action, role=role, robot=robot, executor=executor)
            for action, role in (
                (PickUpAction, "grasp_candidate"),
                (PlaceAction, "graspable"),
            )
        ]
        return executor

    def _decided(
        self, *, action: type[Action], role: str, robot: object, executor: object
    ) -> OneAction:
        """
        :return: One action that physics has bounded, and that goes along with the plan.
        """
        one = OneAction(
            coordinator=Coordinator(experts=[], guards=[self.guard]),
            context=executor.context,
            action=action,
            things={role: self.can},
            intention="Bring the can to the table",
            arm=robot.all_arms[0],
        )
        one.step.ground()
        one.step.settle()
        one.join(executor=executor)
        return one

    def say(self, *, when: str) -> None:
        """
        Prints what physics takes the can to weigh, and how hard it would press it.
        """
        mass = self.guard.system.look_up(thing=self.can).mass
        bound = self.guard.bounds(topic=PhysicsTopic.GRIP, step=self.ones[0].step)
        print(f"{when}: {mass}; {[str(each) for each in bound]}")


def main() -> None:
    """
    Runs it once, and says what came out.
    """
    logging.disable(logging.WARNING)
    run = CarriesCan(headless=True)
    world = run.run()
    run.say(when="before learning")
    for one in run.ones:
        ending = one.finish(done=True)
        pressed = one.step.settings.get(SettingName.PRESS)
        print(
            one.step.name,
            ending.ended,
            f"press {None if pressed is None else pressed.number}",
            [f"{each.value:.3f} kg {each.how}" for each in ending.measured],
            [str(each) for each in one.coordinator.lessons],
        )
        run.say(when="after it")
    at = run.can.root.global_transform.to_np()[:3, 3].round(3)
    table = world.get_body_by_name(name=SceneBody.TABLE)
    goal = run._milk_pose_on(surface=table, milk=run.can)
    print(
        "stands at",
        at,
        "wanted",
        [round(float(each), 3) for each in (goal.x, goal.y, goal.z)],
    )


if __name__ == "__main__":
    main()
