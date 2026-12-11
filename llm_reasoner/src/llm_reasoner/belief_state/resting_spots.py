"""
Finding where a thing of the believed world could be put down so that it fills a slot
of an activity: spots on the top of what it is said to rest on.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import trimesh
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Pose
from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.belief_state.believed_home import BelievedHome, SupposedPlace
from llm_reasoner.belief_state.facts import BodyFacts
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.planner.frame_laying import SlotToFill


# %% what is found
class RestingSpotMethod(StrEnum):
    """
    How resting spots are taken, in the words a model is told.
    """

    TRIED_ON_A_GRID_OVER_THE_SUPPORT = (
        "places tried on a grid over the top of what the thing is to rest on, kept "
        "where the whole thing rests on that top clear of what lies there and every "
        "stated condition on where it lies would hold; computed, not tried by the "
        "robot"
    )
    """
    Places on a grid over the support's top at which the thing would lie as stated.
    """


class NoSpotReason(StrEnum):
    """
    Why no spot is found for a thing.
    """

    NO_SUPPORT_STATED = "nothing says what the thing rests on"
    """
    No condition locating the thing names what it rests on, or that is not laid.
    """

    NOWHERE_AS_STATED = "no free place tried on what it rests on lies as stated"
    """
    At no place tried the thing would rest clear of others and lie as stated.
    """


@dataclass(frozen=True, kw_only=True)
class RestingSpot:
    """
    A place a thing could be put down at.
    """

    pose: Pose
    """
    Where the root of the thing would lie, in the frame of the world.
    """

    distance_to_what_locates_it: float
    """
    How far the place is from the things the thing is located by, summed, in metres
    along the ground.
    """


@dataclass(frozen=True, kw_only=True)
class FoundSpots:
    """
    The spots found for a thing, or why there is none.
    """

    spots: list[RestingSpot]
    """
    The spots, the nearest to what the thing is located by first.
    """

    reason_for_none: NoSpotReason | None
    """
    Why no spot was found; ``None`` when one was.
    """


# %% the finder
@dataclass(kw_only=True)
class RestingSpotFinder:
    """
    Finds spots for a thing on the top of what it is said to rest on: places tried on a
    grid, kept where the whole thing rests on the top clear of what rests there already
    and every condition locating it would hold.
    """

    belief_state: BeliefState
    """
    The world as the robot believes it.
    """

    grid_spacing: float = 0.05
    """
    How far apart the places tried lie, in metres.
    """

    spots_offered: int = 5
    """
    How many spots are given at most.
    """

    top_depth: float = 0.005
    """
    How far below the highest point of a support its top still reaches, in metres.
    """

    outline_directions: int = 16
    """
    In how many directions the outline of a thing is taken to check that the whole of
    it rests on the top.
    """

    def spots(self, *, slot: SlotToFill, thing: str) -> FoundSpots:
        """
        :param slot: A slot of an activity as its frame is laid.
        :param thing: The handle of a thing of the believed world.
        :return: Where the thing could be put down so that it fills the slot, turned
            as the place it is seen from faces, the nearest to what it is located by
            first.
        """
        if slot.supporting_thing is None:
            return FoundSpots(spots=[], reason_for_none=NoSpotReason.NO_SUPPORT_STATED)
        body = self._body(thing=thing)
        support = self._body(thing=slot.supporting_thing)
        top = self._shape_in_world(body=support)
        boxes_to_clear = [
            self._shape_in_world(body=resting.root).bounds
            for resting in self.belief_state.relations.things_resting_on(
                support=support
            )
            if resting.root is not body
        ]
        places = [
            world_T_body
            for world_T_body in self._places_on_the_top(
                body=body, top=top, facing=self._facing(slot=slot, body=body)
            )
            if self._is_clear(
                body=body, world_T_body=world_T_body, boxes_to_clear=boxes_to_clear
            )
            and slot.would_be_filled_by(
                thing=thing,
                home=BelievedHome(
                    belief_state=self.belief_state,
                    supposed_place=SupposedPlace(
                        body=body, world_T_body=world_T_body, support=support
                    ),
                ),
            )
        ]
        if not places:
            return FoundSpots(spots=[], reason_for_none=NoSpotReason.NOWHERE_AS_STATED)
        anchors = self._anchors(slot=slot, top=top)
        spots = sorted(
            (
                RestingSpot(
                    pose=world_T_body.pose,
                    distance_to_what_locates_it=float(
                        np.linalg.norm(
                            anchors - world_T_body.to_np()[:2, 3], axis=1
                        ).sum()
                    ),
                )
                for world_T_body in places
            ),
            key=lambda spot: spot.distance_to_what_locates_it,
        )
        return FoundSpots(spots=spots[: self.spots_offered], reason_for_none=None)

    # %% the things asked about
    def _body(self, *, thing: str) -> Body:
        """
        :return: The body of the thing the handle names.
        """
        return BodyFacts.root_entity(
            individual=self.belief_state.handles.individual_of(handle=thing)
        )

    @staticmethod
    def _shape_in_world(
        *, body: Body, world_T_body: HomogeneousTransformationMatrix | None = None
    ) -> trimesh.Trimesh:
        """
        :return: The collision shape of the body in the frame of the world, where it
            is or where it is supposed to lie.
        """
        lying_at = body.global_transform if world_T_body is None else world_T_body
        return body.collision.combined_mesh.copy().apply_transform(lying_at.to_np())

    def _facing(self, *, slot: SlotToFill, body: Body) -> float:
        """
        :return: The way a thing put down for the slot is turned, as a yaw in the
            world: as the first marked place it is located by faces, or as it is
            turned now when it is located by none.
        """
        marked_places = [
            entity
            for entity in (
                BodyFacts.root_entity(
                    individual=self.belief_state.handles.individual_of(handle=name)
                )
                for name in slot.locating_things
            )
            if not isinstance(entity, Body)
        ]
        turned_as = (marked_places[0] if marked_places else body).global_transform
        rotation = turned_as.to_np()
        return float(np.arctan2(rotation[1, 0], rotation[0, 0]))

    def _anchors(self, *, slot: SlotToFill, top: trimesh.Trimesh) -> np.ndarray:
        """
        :return: Where the things the slot's thing is located by are along the ground,
            a row for each; the middle of the top when it is located by none.
        """
        if not slot.locating_things:
            return np.array([top.bounds.mean(axis=0)[:2]])
        return np.array(
            [
                BodyFacts.root_entity(
                    individual=self.belief_state.handles.individual_of(handle=name)
                ).global_transform.to_np()[:2, 3]
                for name in slot.locating_things
            ]
        )

    # %% the places tried
    def _places_on_the_top(
        self, *, body: Body, top: trimesh.Trimesh, facing: float
    ) -> list[HomogeneousTransformationMatrix]:
        """
        :return: Where the body would lie at each place of the grid over the top at
            which the whole of it rests on the top, its lowest point on the top.
        """
        shape = body.collision.combined_mesh
        (low_x, low_y, _), (high_x, high_y, top_height) = top.bounds
        tried = [
            HomogeneousTransformationMatrix.from_xyz_rpy(
                float(x),
                float(y),
                float(top_height - shape.bounds[0][2]),
                yaw=facing,
                reference_frame=self.belief_state.world.root,
            )
            for x in np.arange(low_x, high_x + self.grid_spacing / 2, self.grid_spacing)
            for y in np.arange(low_y, high_y + self.grid_spacing / 2, self.grid_spacing)
        ]
        yaws = np.linspace(0, 2 * np.pi, self.outline_directions, endpoint=False)
        directions = np.column_stack([np.cos(yaws), np.sin(yaws)])
        outline = shape.vertices[(shape.vertices[:, :2] @ directions.T).argmax(axis=0)]
        outlines = np.concatenate(
            [
                (
                    world_T_body.to_np()
                    @ np.column_stack([outline, np.ones(len(outline))]).T
                ).T[:, :3]
                for world_T_body in tried
            ]
        )
        outlines[:, 2] = top_height + self.top_depth
        hits, rays, _ = top.ray.intersects_location(
            ray_origins=outlines,
            ray_directions=np.tile([0.0, 0.0, -1.0], (len(outlines), 1)),
            multiple_hits=False,
        )
        on_the_top = np.zeros(len(outlines), dtype=bool)
        on_the_top[rays] = hits[:, 2] >= top_height - self.top_depth
        return [
            world_T_body
            for world_T_body, rests in zip(
                tried, on_the_top.reshape(len(tried), len(outline)).all(axis=1)
            )
            if rests
        ]

    def _is_clear(
        self,
        *,
        body: Body,
        world_T_body: HomogeneousTransformationMatrix,
        boxes_to_clear: list[np.ndarray],
    ) -> bool:
        """
        :param boxes_to_clear: The lowest and the highest corner of the box around
            each thing already resting where the body would, in the frame of the world.
        :return: Whether the body lying there would stay clear of every box along the
            ground.
        """
        low, high = self._shape_in_world(body=body, world_T_body=world_T_body).bounds
        return all(
            (high[:2] <= other_low[:2]).any() or (low[:2] >= other_high[:2]).any()
            for other_low, other_high in boxes_to_clear
        )
