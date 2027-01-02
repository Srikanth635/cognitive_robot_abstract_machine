"""
Lets a PR2 set a table for two in the apartment, in CRAM's kinematic simulation::

    python set_table_with_pr2.py breakfast empty results
    python set_table_with_pr2.py breakfast empty results --coordinator memory
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from tempfile import mkdtemp

import anthropic
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from asked_once import AskedOnce
from kr_systems.coordinator import Bound, Coordinator
from kr_systems.coordinator.cram import PhysicsGuard, PhysicsTopic, all_five
from kr_systems import Claude
from krrood.entity_query_language.factories import a
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from kr_systems.language_model_backend import LanguageModelBackend
from kr_systems.knowledge_systems.physics.mujoco import FurnitureThatStaysShut
from kr_systems.knowledge_systems.frames.digital_twin import (
    BreadBasket,
    Frames,
    Glass,
    JamJar,
    Jug,
)
from scipy.spatial import ConvexHull
from semantic_digital_twin.reasoning.world_reasoner import WorldReasoner
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Cup,
    Door,
    Floor,
    Fork,
    Fridge,
    Handle,
    Knife,
    MilkCarton,
    Plate,
    ShelfLayer,
    Spoon,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale
from watching import Handling, Watcher
from kr_systems.world.world_agent import OpeningOf

from kr_systems.planner.execution.advised_carrying import AdvisedCarrier, AdvisedErrand
from kr_systems.planner.execution.backend_carrying import BackendCarrier, DoneErrand
from kr_systems.planner.execution.carrying_out import (
    CoraplexCarrier,
    Report,
    TableSetter,
)
from kr_systems.planner.table_setting.comparison import Comparison
from kr_systems.planner.plans.frame_actions import FrameAction
from kr_systems.planner.table_setting.goals import BreakfastTable, SetTable
from kr_systems.planner.plans.planning import Planner
from kr_systems.planner.table_setting.possible_tables import PossibleTables
from kr_systems.planner.table_setting.settings import SettingsFromFrames
from kr_systems.planner.execution.skills import SkillBook

FRIDGE = """
<robot name="fridge">
  <link name="fridge">
    <collision><origin xyz="-0.28 0 1"/><geometry><box size="0.02 0.6 2"/></geometry></collision>
    <collision><origin xyz="0 0.29 1"/><geometry><box size="0.58 0.02 2"/></geometry></collision>
    <collision><origin xyz="0 -0.29 1"/><geometry><box size="0.58 0.02 2"/></geometry></collision>
    <collision><origin xyz="0 0 1.99"/><geometry><box size="0.58 0.6 0.02"/></geometry></collision>
    <collision><origin xyz="0 0 0.2"/><geometry><box size="0.58 0.6 0.4"/></geometry></collision>
  </link>
  <link name="fridge_shelf">
    <collision><geometry><box size="0.52 0.56 0.02"/></geometry></collision>
  </link>
  <joint name="fridge_shelf_joint" type="fixed">
    <parent link="fridge"/><child link="fridge_shelf"/><origin xyz="0 0 1"/>
  </joint>
  <link name="fridge_door">
    <collision><origin xyz="-0.012 -0.3 0"/><geometry><box size="0.02 0.6 1.3"/></geometry></collision>
  </link>
  <joint name="fridge_door_joint" type="revolute">
    <parent link="fridge"/><child link="fridge_door"/>
    <origin xyz="0.3 -0.3 1.35" rpy="0 0 3.14159"/><axis xyz="0 0 -1"/>
    <limit lower="0" upper="1.5708" effort="100" velocity="1.5708"/>
  </joint>
  <link name="fridge_handle">
    <collision><geometry>
      <mesh filename="package://iai_apartment/meshes/handles/handle_horizontal.obj"/>
    </geometry></collision>
  </link>
  <joint name="fridge_handle_joint" type="fixed">
    <parent link="fridge_door"/><child link="fridge_handle"/>
    <origin xyz="-0.036 -0.45 -0.35" rpy="1.5708 0 0"/>
  </joint>
</robot>
"""
"""
A fridge with the measures of a cabinet of the apartment, and with the same handle.
"""


class Start(StrEnum):
    """
    How the table looks at the beginning.
    """

    EMPTY = "empty"
    HALF_SET = "half_set"
    SWAPPED = "swapped"
    MILK_IN_FRIDGE = "milk_in_fridge"


@dataclass(frozen=True, kw_only=True)
class Vessel:
    """
    The shape of something round that is open at the top, such as a cup or a plate.
    """

    radius: float
    """
    How far its rim is from its middle, in metres.
    """

    height: float
    """
    How high it is, in metres.
    """

    wall: float = 0.004
    """
    How thick it is, in metres.
    """

    def specification(self, *, name: str, folder: Path) -> BodySpecification:
        """
        :param folder: Where its mesh is written to.
        :return: A body of this shape.
        """
        side = trimesh.creation.annulus(
            r_min=self.radius - self.wall,
            r_max=self.radius,
            height=self.height,
            sections=32,
        )
        floor = trimesh.creation.cylinder(
            radius=self.radius - self.wall / 2, height=self.wall, sections=32
        )
        floor.apply_translation([0, 0, (self.wall - self.height) / 2])
        path = folder / f"{name}.stl"
        trimesh.util.concatenate([side, floor]).export(path)
        return BodySpecification.mesh(name=name, filename=str(path))


@dataclass(frozen=True, kw_only=True)
class Bar:
    """
    The shape of a piece of cutlery, simplified to a box.
    """

    length: float
    """
    How long it is, in metres.
    """

    width: float
    """
    How wide it is, in metres.
    """

    height: float = 0.012
    """
    How high it is, in metres.
    """

    def specification(self, *, name: str, folder: Path) -> BodySpecification:
        """
        :param folder: Not needed, since a box has no mesh.
        :return: A body of this shape.
        """
        scale = Scale(x=self.length, y=self.width, z=self.height)
        return BodySpecification.box(name=name, scale=scale)


@dataclass(kw_only=True)
class Kitchen:
    """
    The apartment with a robot, and with simple things of a usual size.
    """

    world: World
    """
    The digital twin.
    """

    mesh_folder: Path = field(default_factory=lambda: Path(mkdtemp()))
    """
    Where the meshes of the things are written to.
    """

    shapes: dict[type[HasRootBody], Vessel | Bar] = field(
        default_factory=lambda: {
            Plate: Vessel(radius=0.11, height=0.02),
            Knife: Bar(length=0.21, width=0.02),
            Spoon: Bar(length=0.18, width=0.034),
            Fork: Bar(length=0.19, width=0.024),
            Cup: Vessel(radius=0.035, height=0.09),
            Glass: Vessel(radius=0.033, height=0.12),
            MilkCarton: Vessel(radius=0.034, height=0.19),
            BreadBasket: Vessel(radius=0.09, height=0.08),
            JamJar: Vessel(radius=0.035, height=0.09),
            Jug: Vessel(radius=0.04, height=0.2),
        }
    )
    """
    What the things look like.
    """

    @property
    def robot(self) -> AbstractRobot:
        """
        The robot that sets the table, whichever it is.
        """
        (robot,) = self.world.get_semantic_annotations_by_type(
            semantic_annotation_type=AbstractRobot
        )
        return robot

    @classmethod
    def create_apartment(
        cls, *, robot_type: type[AbstractRobot] = PR2, floor_height: float = -0.012
    ) -> Kitchen:
        """
        :param floor_height: Where the middle of the floor is, in metres.
        :return: The apartment with a robot between the kitchen island and the table.
        """
        world = WorldSpecification.from_urdf(
            file_path="package://iai_apartment/urdf/apartment.urdf"
        ).create_world()
        RobotSpecification(
            semantic_annotation_type=robot_type,
            localization_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=3.9, y=2.5, yaw=-np.pi / 2
            ),
        ).spawn(world=world)
        with world.modify_world():
            WorldReasoner(world=world).reason()
        kitchen = cls(world=world)
        kitchen.lay_floor(height=floor_height)
        FurnitureThatStaysShut(world=world).keep_shut()
        return kitchen

    def lay_floor(self, *, height: float) -> None:
        """
        Put a floor under everything, since the apartment has none and Coraplex plans
        the ways of the robot on it.

        :param height: Where its middle is, in metres.
        """
        robot = self.robot
        origin = HomogeneousTransformationMatrix3Dimensional(
            reference_frame=self.world.root
        )
        boxes = [
            body.collision.bounding_box_collection_at_origin(
                origin=origin
            ).bounding_box()
            for body in self.world.bodies_with_collision
            if body not in robot.bodies
        ]
        low = np.min([[box.min_x, box.min_y] for box in boxes], axis=0).astype(float)
        high = np.max([[box.max_x, box.max_y] for box in boxes], axis=0).astype(float)
        size, middle = high - low, (high + low) / 2
        floor = SemanticAnnotationWithRootSpecification(
            name="floor",
            semantic_annotation_type=Floor,
            root_specification=BodySpecification.box(
                name="floor", scale=Scale(x=size[0], y=size[1], z=0.02)
            ),
        ).spawn(
            world=self.world,
            parent=self.world.root,
            parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=middle[0], y=middle[1], z=height
            ),
        )
        floor.navigable_space(robot=robot, margin=0.0)

    def add(
        self,
        *,
        name: str,
        annotation_type: type[HasRootBody],
        surface_pose: HomogeneousTransformationMatrix3Dimensional,
    ) -> None:
        """
        :param surface_pose: Where it stands, on the height of the surface.
        """
        shape = self.shapes[annotation_type]
        up = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            z=shape.height / 2 + 0.001
        )
        SemanticAnnotationWithRootSpecification(
            name=name,
            semantic_annotation_type=annotation_type,
            root_specification=shape.specification(name=name, folder=self.mesh_folder),
        ).spawn(
            world=self.world,
            parent=self.world.root,
            parent_T_self=surface_pose @ up,
        )

    def add_fridge(self) -> Fridge:
        """
        Put a fridge at the wall across from the table, since the robot does not get
        from the table to the cabinets behind the island.

        :return: The fridge, which is shut and has a shelf.
        """
        path = self.mesh_folder / "fridge.urdf"
        path.write_text(FRIDGE)
        self.world.merge_world_at_pose(
            other=WorldSpecification.from_urdf(file_path=str(path)).create_world(),
            pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=5.5, y=0.47, yaw=np.pi / 2
            ),
        )
        housing, shelf, door, handle = (
            self.world.get_body_by_name(name=name)
            for name in ("fridge", "fridge_shelf", "fridge_door", "fridge_handle")
        )
        with self.world.modify_world():
            fridge = Fridge(
                root=housing, doors=[Door(root=door, handle=Handle(root=handle))]
            )
            for each in (fridge, ShelfLayer(root=shelf)):
                self.world.add_semantic_annotation_recursively(semantic_annotation=each)
        return fridge

    def add_on_island(self, *, names: dict[str, type[HasRootBody]]) -> None:
        """
        Put things on the kitchen island, in a row with room for a gripper.

        They are near the edge on the side of the table, since the way around the island
        is too narrow for a PR2 with its arms parked.
        """
        for number, (name, kind) in enumerate(names.items()):
            pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=3.05, y=1.5 + 0.2 * number, z=0.9465
            )
            self.add(name=name, annotation_type=kind, surface_pose=pose)


def prepare(*, kitchen: Kitchen, comparison: Comparison, start: Start) -> None:
    """
    Put on the table what is there at the beginning, and the rest on the island.
    """
    on_table = {}
    seat_one = [want for want in comparison.wanted if want.seat == 1]
    if start is Start.HALF_SET:
        second_plate = next(want for want in comparison.wanted if want.seat == 2)
        on_table = {want: want.usual_type for want in [*seat_one, second_plate]}
    if start is Start.SWAPPED:
        on_table = {want: want.usual_type for want in seat_one[:3]}
        first, second = seat_one[1:3]
        on_table[first], on_table[second] = second.usual_type, first.usual_type
    for want, kind in on_table.items():
        kitchen.add(
            name=f"{kind.__name__} {want.seat}",
            annotation_type=kind,
            surface_pose=HomogeneousTransformationMatrix3Dimensional(
                want.spot.root.global_transform.to_np()
            ),
        )
    already = {f"{kind.__name__} {want.seat}" for want, kind in on_table.items()}
    if start is Start.MILK_IN_FRIDGE:
        kitchen.add_fridge()
        milk = f"{MilkCarton.__name__} for all"
        kitchen.add(
            name=milk,
            annotation_type=MilkCarton,
            surface_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=5.5, y=0.57, z=1.01
            ),
        )
        already.add(milk)
    needed = {
        f"{want.usual_type.__name__} {want.seat or 'for all'}": want.usual_type
        for want in comparison.wanted
    }
    kitchen.add_on_island(
        names={name: kind for name, kind in needed.items() if name not in already}
    )


def positions(*, comparison: Comparison) -> dict[str, list[float]]:
    """
    :return: Where everything on the table is, in the world.
    """
    return {
        thing.root.name.name: np.round(
            thing.root.global_transform.to_np()[:3, 3], 3
        ).tolist()
        for thing in comparison.things_on_table()
    }


def elsewhere(
    *, comparison: Comparison, kinds: tuple[type[HasRootBody], ...]
) -> dict[str, dict]:
    """
    :param kinds: The kinds of things that are asked about.
    :return: Where everything of them is that is not on the table, how far it is from what
        carries things there, and how much it leans.
    """
    on_table = {id(each) for each in comparison.things_on_table()}
    detector = comparison.world.collision_manager.collision_detector
    found = {}
    for thing in comparison.graspable_things:
        body = thing.root
        if id(thing) in on_table or not isinstance(thing, kinds):
            continue
        pose = body.global_transform.to_np()
        touch = detector.check_collision_between_bodies(
            body_a=body, body_b=comparison.goal.table.root, distance=0.2
        )
        found[body.name.name] = {
            "position": np.round(pose[:3, 3], 3).tolist(),
            "hangs from": body.parent_kinematic_structure_entity.name.name,
            "leans, degrees": round(float(np.degrees(np.arccos(pose[2, 2]))), 1),
            "from the table, mm": (
                None if touch is None else round(float(touch.distance) * 1000, 1)
            ),
        }
    return found


def draw(*, comparison: Comparison, path: Path) -> None:
    """
    Draw the table from above, with its areas and with what stands there now.
    """
    figure, axes = plt.subplots(figsize=(6, 10))
    for spot in comparison.layout.spots_at_seats.values():
        corners = spot.root.area.combined_mesh.bounding_box.vertices
        outline = outline_from_above(
            points=corners, world_T_points=spot.root.global_transform.to_np()
        )
        axes.fill(*outline.T, facecolor="#dbe8f5", edgecolor="#7a9cc0", zorder=1)
    for thing in comparison.things_on_table():
        outline = outline_from_above(
            points=thing.root.collision.combined_mesh.vertices,
            world_T_points=thing.root.global_transform.to_np(),
        )
        axes.fill(*outline.T, facecolor="#f2b56b", edgecolor="black", zorder=2)
        axes.annotate(thing.root.name.name, outline.mean(axis=0), ha="center", zorder=3)
    table = comparison.goal.table.root
    outline = outline_from_above(
        points=table.collision.combined_mesh.vertices,
        world_T_points=table.global_transform.to_np(),
    )
    axes.fill(*outline.T, facecolor="none", edgecolor="black", linewidth=2)
    axes.set_aspect("equal")
    axes.set_xlabel("x in metres")
    axes.set_ylabel("y in metres")
    axes.set_title(f"{type(comparison.goal).__name__} for {comparison.goal.people}")
    figure.savefig(path, dpi=110, bbox_inches="tight")


def outline_from_above(*, points: np.ndarray, world_T_points: np.ndarray) -> np.ndarray:
    """
    :return: The corners of the outline that points have from above, in the world.
    """
    moved = trimesh.transform_points(points, world_T_points)[:, :2]
    return moved[ConvexHull(moved).vertices]


def describe(*, report: Report, seconds: float) -> dict:
    """
    :return: What happened, for a file.
    """
    return {
        "reached goal": report.reached_goal,
        "seconds": round(seconds),
        "steps": [
            {"step": str(done.step), "succeeded": done.succeeded}
            for done in report.done
        ],
        "still missing": [str(want) for want in report.still_missing],
        "not met": [str(need) for need in report.not_met],
        "missing skills": [str(each) for each in report.missing_skills],
        "doors that were moved": {
            done.step.action.moved_part.root.name.name: round(
                float(OpeningOf(part=done.step.action.moved_part)()), 3
            )
            for done in report.done
            if isinstance(done.step.action, FrameAction)
            and done.step.action.moved_part is not None
        },
    }


def describe_handling(*, handling: Handling) -> dict:
    """
    :return: How a thing was handled, for a file.
    """
    return {
        "thing": handling.name,
        "most tilted, degrees": round(handling.most_tilted, 1),
        "fastest, m/s": round(handling.fastest, 3),
        "set down at, m/s": round(handling.set_down_at, 3),
        "closest, cm": round(100 * handling.closest, 1),
        "closest to": handling.closest_to,
    }


def describe_advice(*, advised: AdvisedErrand) -> dict:
    """
    :return: What the coordinator decided for one errand, for a file.
    """
    return {
        "thing": advised.errand.thing.root.name.name,
        "spot": advised.errand.place_name,
        "succeeded": advised.succeeded,
        "given up": list(advised.given_up),
        "failed because": list(advised.failed_because),
        "undecided": advised.undecided,
        "decided": {
            each.action.__name__: [str(it) for it in each.step.decisions.values()]
            for each in advised.actions
        },
    }


class Physics(StrEnum):
    """
    What the physics system has a say in.
    """

    OFF = "off"
    """
    It is not asked.
    """

    LISTENING = "listening"
    """
    What it works out is written beside each decision, and changes none.
    """

    ON = "on"
    """
    Every decision keeps to what it works out.
    """

    def guards(self, *, memory: Path) -> list[PhysicsGuard]:
        """
        :param memory: Where it keeps what it finds out.
        :return: What the coordinator is given.
        """
        if self is Physics.OFF:
            return []
        switched_on = PhysicsTopic if self is Physics.ON else ()
        return [PhysicsGuard.keeping_in(folder=memory, switched_on=switched_on)]


def describe_bound(*, bound: Bound) -> dict:
    """
    :return: What was worked out for one number or way, for a file.
    """
    return {
        "about": bound.about,
        "words": str(bound),
        "counts": bound.counts,
        "worth measuring": list(bound.worth_measuring),
    }


def advised_carrier(
    *, robot: AbstractRobot, watcher: Watcher, memory: Path, physics: Physics
) -> AdvisedCarrier:
    """
    :param memory: Where the coordinator and the systems keep what they find out.
    :return: A carrier that asks the coordinator first.
    """
    memory.mkdir(parents=True, exist_ok=True)
    client = anthropic.Anthropic(
        api_key=os.environ["CRAM_CLAUDE_API_KEY"],
        base_url="https://api.anthropic.com",
        timeout=90.0,
    )
    experts = all_five(robot._world, "kitchen", keep=memory)
    return AdvisedCarrier(
        robot=robot,
        watchers=[watcher],
        coordinator=Coordinator(
            experts=experts,
            guards=physics.guards(memory=memory),
            memory=memory / "coordinator.json",
        ),
        model=AskedOnce(
            model=Claude(client=client, model="claude-haiku-5-5"),
            folder=Path(os.environ.get("CRAM_ANSWERS", memory / "answers")),
            may_ask="CRAM_ASK_NOTHING_NEW" not in os.environ,
        ),
    )


def backend_carrier(
    *, robot: AbstractRobot, watcher: Watcher, memory: Path, physics: Physics
) -> BackendCarrier:
    """
    :param memory: As in :func:`advised_carrier`.
    :return: A carrier that leaves to the language model backend how a thing is brought.
    """
    advised = advised_carrier(
        robot=robot, watcher=watcher, memory=memory, physics=physics
    )
    backend = LanguageModelBackend(
        robot=robot, coordinator=advised.coordinator, model=advised.model
    )
    return BackendCarrier(robot=robot, watchers=[watcher], backend=backend)


def describe_errand(*, done: DoneErrand) -> dict:
    """
    :return: What became of one errand of the backend, for a file.
    """
    return {
        "thing": done.errand.thing.root.name.name,
        "spot": done.errand.place_name,
        "succeeded": done.succeeded,
        "stops": [f"{each.reason}: {each.because}" for each in done.stops],
        "given up": list(done.given_up),
        "failed because": list(done.failed_because),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meal", help="the word for the meal, such as breakfast")
    parser.add_argument("start", type=Start, choices=list(Start))
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--coordinator", type=Path, help="ask the coordinator, which remembers here"
    )
    parser.add_argument(
        "--backend", type=Path, help="the same with the language model backend"
    )
    parser.add_argument(
        "--physics",
        type=Physics,
        choices=list(Physics),
        default=Physics.ON,
        help="what physics has a say in, if the coordinator or the backend is asked",
    )
    parser.add_argument("--only", help="bring only things of this kind, for a trial")
    parser.add_argument(
        "--skills", type=Path, help="write what works of the links to CRAM in this file"
    )
    arguments = parser.parse_args()
    logging.disable(logging.WARNING)

    kitchen = Kitchen.create_apartment()
    settings = SettingsFromFrames(frames=Frames())
    possible = PossibleTables(
        world=kitchen.world, settings=settings, meals=(arguments.meal,)
    )
    if arguments.meal == "breakfast":
        query = a(BreakfastTable)(people=2, table=...)
    else:
        query = a(SetTable)(people=2, table=...)
    goal = query.from_(domain=possible.goals).first()
    before = Comparison(goal=goal, settings=settings)
    prepare(kitchen=kitchen, comparison=before, start=arguments.start)

    if arguments.only is not None:
        others = [
            each
            for each in kitchen.world.semantic_annotations
            if type(each) in kitchen.shapes and type(each).__name__ != arguments.only
        ]
        with kitchen.world.modify_world():
            for each in others:
                kitchen.world.remove_semantic_annotation(semantic_annotation=each)
    comparison = Comparison(goal=goal, settings=settings)
    planned = [str(step) for step in Planner(comparison=comparison).plan().steps]
    robot = kitchen.robot
    watcher = Watcher(
        robot=robot,
        things=[
            thing
            for thing in comparison.graspable_things
            if type(thing) in kitchen.shapes
        ],
    )
    carrier = CoraplexCarrier(robot=robot, watchers=[watcher])
    if arguments.coordinator is not None:
        carrier = advised_carrier(
            robot=robot,
            watcher=watcher,
            memory=arguments.coordinator,
            physics=arguments.physics,
        )
    if arguments.backend is not None:
        carrier = backend_carrier(
            robot=robot,
            watcher=watcher,
            memory=arguments.backend,
            physics=arguments.physics,
        )
    if arguments.skills is not None:
        carrier.skills = SkillBook(path=arguments.skills)
    started = time.time()
    report = TableSetter(settings=settings, carrier=carrier).reach(goal=goal)
    result = {
        "goal": f"{type(goal).__name__} for {goal.people} on {goal.table.root.name.name}",
        "start": arguments.start.value,
        "plan": planned,
        **describe(report=report, seconds=time.time() - started),
        "why it failed": carrier.failures,
        "positions": positions(comparison=comparison),
        "elsewhere": elsewhere(comparison=comparison, kinds=tuple(kitchen.shapes)),
        "handling": [describe_handling(handling=each) for each in watcher.handled],
    }
    if isinstance(carrier, AdvisedCarrier):
        result["advice"] = [describe_advice(advised=each) for each in carrier.advised]
    if isinstance(carrier, BackendCarrier):
        thoughts = carrier.backend.shared.thoughts
        result["advice"] = [describe_errand(done=each) for each in carrier.errands]
        result["decided"] = [
            {
                each.one.action.__name__: each.one.thing.root.name.name,
                "decisions": [str(it) for it in each.one.step.decisions.values()],
                "worked out": [describe_bound(bound=it) for it in each.one.step.bounds],
                "not worked out": each.one.step.not_worked_out,
                "ended": str(each.one.step.ending),
            }
            for each in thoughts
        ]
    arguments.folder.mkdir(parents=True, exist_ok=True)
    file_name = f"{arguments.meal}_{arguments.start.name.lower()}"
    path = arguments.folder / f"{file_name}.json"
    path.write_text(json.dumps(result, indent=2))
    plans = "\n\n\n".join(str(each) for each in report.plans)
    path.with_name(f"{path.stem}_plans.py").write_text(plans + "\n")
    draw(comparison=comparison, path=path.with_suffix(".png"))
    print(json.dumps(result, indent=2))
    sys.stdout.flush()
    # The simulation leaves threads behind that would keep the process alive.
    os._exit(0)


if __name__ == "__main__":
    main()
