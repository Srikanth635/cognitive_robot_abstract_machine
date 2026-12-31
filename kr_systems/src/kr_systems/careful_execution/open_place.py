"""
Connects the frames to Coraplex: a step of a plan that says what to put down, and leaves the place to the frames.

The frames name the surfaces that are usual, and do not choose between those that are equally so.  That is done in here: of
those the place closest to the gripper comes first.  :mod:`free_places` finds the exact positions on them, and Coraplex tries these in order and
chooses where to stand.  This is the only code that knows both sides.  The frames never import Coraplex.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from itertools import chain, islice

import numpy as np
from coraplex.locations.locations import ReachabilityLocation
from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.actions.composite.carrying import CarryAction
from coraplex.robot_plans.actions.composite.facing import FaceAndLookAtAction
from coraplex.robot_plans.actions.composite.transporting import MoveAndPlaceAction
from coraplex.robot_plans.actions.core.navigation import FaceAtAction, LookAtAction, NavigateAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from cramph.context import StatechartContext
from kr_systems.careful_execution.free_places import FreePlaces, box_of
from krrood.entity_query_language.factories import a, variable, variable_from
from krrood.entity_query_language.predicate import RenderedFields, SymbolicFunction
from krrood.entity_query_language.query.match import Match
from krrood.entity_query_language.verbalization.fragments.base import VerbalizationFragment
from krrood.entity_query_language.verbalization.vocabulary.parts_of_speech import FunctionVerbalizationTemplates
from krrood_spatial_math.spatial_types import Pose3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody, IsGraspable
from semantic_digital_twin.semantic_annotations.part_whole.furniture_parts import HasDoors
from semantic_digital_twin.semantic_annotations.semantic_annotations import Door, ShelfLayer
from semantic_digital_twin.spatial_computations.raytracer import RayTracer

from kr_systems.knowledge_systems.frames.coraplex import Advice, DesignatorAdvisor

ENOUGH_FOR_ALL = 500
"""How many candidates Coraplex may try for this step, so that the less usual places get their turn after the most usual ones."""


@dataclass(kw_only=True, eq=False)
class PlacesFromFrames(Iterable[Pose3Dimensional]):
    """
    The places that the frames suggest for an object, worked out only once the plan gets there, so that they are about
    the world as it is then.
    """

    advisor: DesignatorAdvisor
    context: StatechartContext
    graspable: IsGraspable
    arm: Arm
    places_per_surface: int = 3
    advice: Advice | None = field(default=None, init=False)
    """What the frames said, once they were asked."""
    offered: dict[str, int] = field(default_factory=dict, init=False)
    """How many places were found on each surface that was looked at."""
    skipped: dict[str, str] = field(default_factory=dict, init=False)
    """The surfaces that the frames named and nothing can be put on yet, with the reason."""

    def __iter__(self) -> Iterator[Pose3Dimensional]:
        self.offered.clear()
        self.skipped.clear()
        for surfaces in self._suggested():
            for surface, place in self._closest_first(surfaces):
                name = str(surface.root.name)
                if door := self._shut_door_before(surface, place):
                    self.skipped[name] = f"{door.root.name} has to be opened first"
                elif self.offered.get(name, 0) < self.places_per_surface:
                    self.offered[name] = self.offered.get(name, 0) + 1
                    x, y, z = place
                    yield Pose3Dimensional.from_xyz_rpy(x=x, y=y, z=z, reference_frame=self.context.world.root)
            for name in (str(surface.root.name) for surface in surfaces):
                if name not in self.offered:
                    self.skipped.setdefault(name, "there is no room")

    def door_to_open(self) -> Door | None:
        """
        :return: what is shut in front of the closest place on the surfaces that are most usual, if anything is.  The
            frames only say where the object belongs, and whether it is opened is up to the plan.
        """
        surface, place = next(self._closest_first(next(iter(self._suggested()), ())), (None, None))
        return None if surface is None else self._shut_door_before(surface, place)

    def _closest_first(self, surfaces: tuple[HasRootBody, ...]) -> Iterator[tuple[HasRootBody, np.ndarray]]:
        """The choice between surfaces that are equally usual, which the frames leave to whoever acts."""
        found = [[(surface, place) for place in self._places_on(surface)] for surface in surfaces]
        return iter(sorted(chain(*found), key=lambda spot: float(np.linalg.norm(spot[1] - self._gripper))))

    @property
    def _gripper(self) -> np.ndarray:
        return self.arm.end_effector.tool_frame.global_transform.to_np()[:3, 3]

    def _suggested(self) -> tuple[tuple[HasRootBody, ...], ...]:
        """The most usual surfaces first, with those that are equally usual together."""
        statement = a(PlaceAction)(graspable=self.graspable, arm=self.arm, goal_pose=...)
        (self.advice,) = self.advisor.advise(statement)
        return tuple(map(_without_own_shelves, self.advice.field("goal_pose").by_rank))

    def _places_on(self, surface: HasRootBody) -> Iterator[np.ndarray]:
        world = self.context.world
        robot = self.context.require_extension(extension_type=RobotAccess).robot
        return FreePlaces(world=world).on(
            surface,
            self.graspable,
            near=self._gripper,
            ignored=set(world.get_kinematic_structure_entities_of_branch(root=robot.root)),
            is_inside=bool(self._doors_of(surface)),
        )

    def _doors_of(self, surface: HasRootBody) -> list[Door]:
        """Those of the furniture that it is, or that it is a shelf in."""
        bodies = (surface.root, surface.root.parent_kinematic_structure_entity)
        furniture = self.context.world.get_semantic_annotations_by_type(semantic_annotation_type=HasDoors)
        return [door for whole in furniture if whole.root in bodies for door in whole.doors]

    def _shut_door_before(self, surface: HasRootBody, place: np.ndarray) -> Door | None:
        """The shut door as high as the place is, since furniture can have one above the other."""
        for door in self._doors_of(surface):
            low, high = box_of(door.root)
            if low[2] <= place[2] <= high[2] and not is_open(door):
                return door
        return None


def _without_own_shelves(surfaces: tuple[HasRootBody, ...]) -> tuple[HasRootBody, ...]:
    """Without the shelves of furniture that is in there itself, since the places on them are found with it."""
    whole = {surface.root for surface in surfaces}
    return tuple(
        surface
        for surface in surfaces
        if not (isinstance(surface, ShelfLayer) and surface.root.parent_kinematic_structure_entity in whole)
    )


def is_open(door: Door) -> bool:
    """Whether it is open at least half way."""
    limits = door.movable_joint.dof.limits
    way = np.array([limits.lower.position, limits.upper.position])
    shut, wide_open = way[np.argsort(np.abs(way))]
    return bool((door.movable_joint.position - shut) / (wide_open - shut) >= 0.5)


@dataclass(kw_only=True, eq=False)
class StandingPositions(SymbolicFunction):
    """Where the robot can stand to reach a place that is itself still open."""

    place: Pose3Dimensional
    arm: Arm
    context: StatechartContext
    amount: int = 80
    """How many are tried for one place.  An open door is in the way from most of them."""

    def __call__(self) -> list[Pose2Dimensional]:
        reachable = ReachabilityLocation(target_pose=self.place, arm=self.arm, context=self.context)
        return list(islice(self._on_the_open_side(reachable), self.amount))

    def _on_the_open_side(self, positions: Iterable[Pose2Dimensional]) -> Iterator[Pose2Dimensional]:
        """Leaves out those behind the furniture that the place is in, where there is often even a wall in between."""
        world = self.context.world
        place = world.transform(spatial_object=self.place, target_frame=world.root).to_np()[:3, 3]
        furniture = {whole.root for whole in world.get_semantic_annotations_by_type(semantic_annotation_type=HasDoors)}
        rays, positions = RayTracer(world=world), iter(positions)
        while some := list(islice(positions, self.amount)):
            starts = np.array([[*each.position.to_np()[:2], place[2]] for each in some])
            ends = np.tile(place, (len(some), 1))
            hits = rays.ray_test(origin_points=starts, target_points=ends, multiple_hits=True)
            behind = {
                int(ray)
                for point, ray, body in zip(hits.hit_points, hits.ray_indices, hits.bodies)
                if body in furniture and np.linalg.norm(point - starts[ray]) < np.linalg.norm(place - starts[ray])
            }
            yield from (each for number, each in enumerate(some) if number not in behind)

    @classmethod
    def _verbalization_fragment_(cls, *, fields: RenderedFields) -> VerbalizationFragment:
        return FunctionVerbalizationTemplates.possessive(fields["place"], function_class=cls)


@dataclass(kw_only=True, eq=False)
class PoseAsHeld(SymbolicFunction):
    """
    The object upright at a place, turned so that the gripper that holds it points away from where the robot stands.
    """

    place: Pose3Dimensional
    standing: Pose2Dimensional
    graspable: IsGraspable
    arm: Arm

    def __call__(self) -> list[Pose3Dimensional]:
        world_T_object = self.graspable.root.global_transform.to_np()
        world_T_tool = self.arm.end_effector.tool_frame.global_transform.to_np()
        x, y, z = self.place.to_np()[:3, 3]
        ahead = np.array([x, y]) - self.standing.position.to_np()[:2]
        approach = world_T_object[:3, :3].T @ world_T_tool[:3, 0]
        yaw = np.arctan2(ahead[1], ahead[0]) - np.arctan2(approach[1], approach[0])
        frame = self.place.reference_frame
        return [Pose3Dimensional.from_xyz_rpy(x=x, y=y, z=z, yaw=float(yaw), reference_frame=frame)]

    @classmethod
    def _verbalization_fragment_(cls, *, fields: RenderedFields) -> VerbalizationFragment:
        return FunctionVerbalizationTemplates.possessive(fields["graspable"], fields["place"], function_class=cls)


def place_where_frames_say(places: PlacesFromFrames) -> Match:
    """
    :return: the step that carries the object to one of the places and puts it down there.  The place and where to stand
        are open, and Coraplex takes the first of them that work.
    """
    arm, graspable, context = places.arm, places.graspable, places.context
    place = variable(Pose3Dimensional, domain=places)
    standing = variable_from(StandingPositions(place=place, arm=arm, context=context))
    goal = variable_from(PoseAsHeld(place=place, standing=standing, graspable=graspable, arm=arm))
    return a(MoveAndPlaceAction)(
        carry=a(CarryAction)(navigate=a(NavigateAction)(planar_goal_pose=standing), holding_arms=[arm]),
        face_and_look_at=a(FaceAndLookAtAction)(
            face_at=a(FaceAtAction)(look_target=goal), look_at=a(LookAtAction)(look_target=goal)
        ),
        place=a(PlaceAction)(arm=arm, graspable=graspable, goal_pose=goal),
    ).limit(n=ENOUGH_FOR_ALL)
