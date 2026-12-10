"""
What a grasp meets where it takes hold, measured on the collision shapes of the believed
world: the material between the fingers, how square each finger meets it and the room
behind it, and how thick and long the fingertips of a gripper are.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import trimesh
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_part_mixins import HasTwoFingers
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Self


# %% how the measures are taken
class GraspMeasureMethod(StrEnum):
    """
    How the measures of a grasp and of a gripper are taken, in the words a model is
    told.
    """

    ON_THE_COLLISION_SHAPES = (
        "measured along the closing axis through the grasp point on the shapes the "
        "object and its surroundings collide as, the gripper not considered"
    )
    """
    Measured on the collision shapes of the thing and of what stands around it.
    """

    ON_THE_FINGERTIPS = (
        "the opening read from the gripper's description; the thicknesses and the "
        "reach measured on the shapes its fingertips collide as"
    )
    """
    Read from the gripper's description and measured on the shapes of its fingertips.
    """


# %% the two fingers
class FingerSide(StrEnum):
    """
    The two sides of a grasp point its fingers stand on, as a model is told them.
    """

    ALONG_THE_CLOSING_AXIS = "along_the_closing_axis"
    """
    The side the closing axis of the grasp points to.
    """

    AGAINST_THE_CLOSING_AXIS = "against_the_closing_axis"
    """
    The side the closing axis of the grasp points away from.
    """

    @property
    def direction_sign(self) -> float:
        """
        Whether the side lies the way the closing axis points, as its sign.
        """
        return 1.0 if self is FingerSide.ALONG_THE_CLOSING_AXIS else -1.0


# %% the material along a line
@dataclass(eq=False, kw_only=True)
class MaterialStretch:
    """
    A stretch of a line that runs through material, measured along the line from where
    the line starts.
    """

    entry: float
    """
    How far along the line the material is entered, in metres.
    """

    exit: float
    """
    How far along the line the material is left, in metres.
    """

    entry_normal: np.ndarray
    """
    The outward direction of the surface the line enters the material by.
    """

    exit_normal: np.ndarray
    """
    The outward direction of the surface the line leaves the material by.
    """

    @property
    def thickness(self) -> float:
        """
        How far the line runs through the material, in metres.
        """
        return self.exit - self.entry

    def separation(self, *, coordinate: float) -> float:
        """
        :param coordinate: How far along the line a point lies, in metres.
        :return: How far the point lies outside the stretch, zero for a point in it.
        """
        return max(self.entry - coordinate, coordinate - self.exit, 0.0)


@dataclass(eq=False, kw_only=True)
class PinchedMaterial:
    """
    The material of a thing two fingers close on, along the closing axis through the
    grasp point, with the material of the thing next to it on either side.
    """

    closed_on: MaterialStretch
    """
    The material the fingers close on.
    """

    grasp_coordinate: float
    """
    How far along the line of the stretches the grasp point lies, in metres.
    """

    closing_axis: np.ndarray
    """
    The direction the line of the stretches runs in.
    """

    before: MaterialStretch | None
    """
    The material next to :attr:`closed_on` against the closing axis; ``None`` if none
    lies within reach.
    """

    after: MaterialStretch | None
    """
    The material next to :attr:`closed_on` along the closing axis; ``None`` if none lies
    within reach.
    """

    @property
    def thickness(self) -> float:
        """
        How much material lies between the fingers, in metres.
        """
        return self.closed_on.thickness

    def distance_to_surface(self, *, side: FingerSide) -> float:
        """
        :param side: A side of the grasp point.
        :return: How far from the grasp point the surface the finger of that side meets
            lies, in metres; negative if the grasp point lies outside the material on
            that side.
        """
        if side is FingerSide.ALONG_THE_CLOSING_AXIS:
            return self.closed_on.exit - self.grasp_coordinate
        return self.grasp_coordinate - self.closed_on.entry

    def angle_off_square(self, *, side: FingerSide) -> float:
        """
        :param side: A side of the grasp point.
        :return: The angle in radians between the surface the finger of that side meets
            and a finger pad standing square to the closing axis.
        """
        normal = (
            self.closed_on.exit_normal
            if side is FingerSide.ALONG_THE_CLOSING_AXIS
            else self.closed_on.entry_normal
        )
        cosine = float(normal @ (self.closing_axis * side.direction_sign))
        return math.acos(max(-1.0, min(1.0, cosine)))

    def room_behind_surface(self, *, side: FingerSide) -> float | None:
        """
        :param side: A side of the grasp point.
        :return: How far behind the surface the finger of that side meets the next
            material of the thing itself lies, in metres; ``None`` if none lies within
            reach.
        """
        if side is FingerSide.ALONG_THE_CLOSING_AXIS:
            return (
                None if self.after is None else self.after.entry - self.closed_on.exit
            )
        return None if self.before is None else self.closed_on.entry - self.before.exit


@dataclass(kw_only=True)
class CollisionPieces:
    """
    The closed pieces a thing collides as, all in one frame; pieces may overlap.
    """

    pieces: list[trimesh.Trimesh]
    """
    The pieces.
    """

    touching_tolerance: float = 1e-6
    """
    How far apart, in metres, two pieces may stand and still be one stretch of material
    along a line.
    """

    @classmethod
    def from_bodies(cls, *, bodies: list[Body], frame: Body) -> Self:
        """
        :param bodies: The bodies of a thing.
        :param frame: The body whose frame the pieces are expressed in.
        :return: The collision shapes of the bodies as pieces.
        """
        return cls(
            pieces=[
                shape.mesh_in_frame(frame)
                for body in bodies
                for shape in body.collision.shapes
            ]
        )

    def material_stretches(
        self, *, start: np.ndarray, direction: np.ndarray, length: float
    ) -> list[MaterialStretch]:
        """
        :param start: Where the line starts.
        :param direction: The direction the line runs in, of length one.
        :param length: How long the line is, in metres.
        :return: The stretches of the line that run through the pieces, in the order the
            line passes them; pieces that overlap or touch are one stretch.
        """
        ordered = sorted(
            (
                stretch
                for piece in self.pieces
                for stretch in self._stretches_through_piece(
                    piece=piece, start=start, direction=direction, length=length
                )
            ),
            key=lambda stretch: stretch.entry,
        )
        merged: list[MaterialStretch] = []
        for stretch in ordered:
            if not merged or stretch.entry > merged[-1].exit + self.touching_tolerance:
                merged.append(stretch)
                continue
            if stretch.exit > merged[-1].exit:
                merged[-1] = MaterialStretch(
                    entry=merged[-1].entry,
                    exit=stretch.exit,
                    entry_normal=merged[-1].entry_normal,
                    exit_normal=stretch.exit_normal,
                )
        return merged

    def _stretches_through_piece(
        self,
        *,
        piece: trimesh.Trimesh,
        start: np.ndarray,
        direction: np.ndarray,
        length: float,
    ) -> list[MaterialStretch]:
        """
        :param piece: One of :attr:`pieces`.
        :param start: Where the line starts.
        :param direction: The direction the line runs in, of length one.
        :param length: How long the line is, in metres.
        :return: The stretches of the line that run through the piece, each from a
            surface the line enters by to the next one it leaves by.
        """
        # The exact intersector: the accelerated one misses surfaces of thin walls.
        locations, _, faces = trimesh.ray.ray_triangle.RayMeshIntersector(
            piece
        ).intersects_location(
            ray_origins=start[None, :], ray_directions=direction[None, :]
        )
        if len(locations) == 0:
            return []
        crossings: list[tuple[float, np.ndarray]] = []
        for distance, face in sorted(
            zip((locations - start) @ direction, faces),
            key=lambda crossing: crossing[0],
        ):
            if distance > length:
                break
            if crossings and distance - crossings[-1][0] <= self.touching_tolerance:
                continue
            crossings.append((float(distance), piece.face_normals[face]))
        return [
            MaterialStretch(
                entry=entered[0],
                exit=left[0],
                entry_normal=entered[1],
                exit_normal=left[1],
            )
            for entered, left in zip(crossings[::2], crossings[1::2])
        ]

    def pinched_material(
        self, *, grasp_point: np.ndarray, closing_axis: np.ndarray, reach: float
    ) -> PinchedMaterial | None:
        """
        :param grasp_point: Where the fingers of a grasp meet.
        :param closing_axis: The direction the fingers close along, of length one.
        :param reach: How far to either side of the grasp point material is looked for,
            in metres.
        :return: The material the fingers close on: that at the grasp point, or else the
            nearest along the closing axis; ``None`` if none lies within reach.
        """
        stretches = self.material_stretches(
            start=grasp_point - closing_axis * reach,
            direction=closing_axis,
            length=2 * reach,
        )
        if not stretches:
            return None
        index = min(
            range(len(stretches)),
            key=lambda each: stretches[each].separation(coordinate=reach),
        )
        return PinchedMaterial(
            closed_on=stretches[index],
            grasp_coordinate=reach,
            closing_axis=closing_axis,
            before=stretches[index - 1] if index > 0 else None,
            after=stretches[index + 1] if index + 1 < len(stretches) else None,
        )


# %% what a grasp meets
@dataclass(eq=False, kw_only=True)
class RoomEndedByBody:
    """
    The room behind a surface a finger meets, up to a body that ends it.
    """

    distance: float
    """
    How far behind the surface the body begins, in metres.
    """

    body: Body
    """
    The body.
    """


@dataclass(eq=False, kw_only=True)
class FingerSurface:
    """
    The surface of a thing one finger of a grasp meets, and what lies behind it.
    """

    side: FingerSide
    """
    The side of the grasp point the finger stands on.
    """

    elevation: float
    """
    How far the direction from the grasp point to the finger points above the
    horizontal of the world, in radians; negative for a finger below the grasp point.
    """

    distance_from_grasp_point: float
    """
    How far from the grasp point the surface lies, in metres; negative if the grasp
    point lies outside the material on this side.
    """

    angle_off_square: float
    """
    The angle in radians between the surface and a finger pad standing square to the
    closing axis.
    """

    room_behind: float | None
    """
    How far behind the surface the finger has room before something else begins, in
    metres; ``None`` if nothing begins as far as was looked.
    """

    body_behind: Body | None
    """
    The body that ends :attr:`room_behind`; ``None`` if nothing does.
    """


@dataclass(eq=False, kw_only=True)
class GraspMeasures:
    """
    What a grasp meets where it takes hold.
    """

    material_between_fingers: float
    """
    How much material of the thing lies between the fingers along the closing axis, in
    metres; zero if the fingers close on nothing.
    """

    finger_surfaces: list[FingerSurface]
    """
    The surface each finger meets, in the order of :class:`FingerSide`; none if the
    fingers close on nothing.
    """


@dataclass(kw_only=True)
class GraspGeometry:
    """
    Measures what grasps meet on the collision shapes of a world.
    """

    world: World
    """
    The world the things grasped and their surroundings are in.
    """

    material_searched: float = 0.15
    """
    How far to either side of a grasp point material of the thing is looked for along
    the closing axis, in metres.
    """

    room_searched: float = 0.1
    """
    How far behind a surface a finger meets something else is looked for, in metres.
    """

    def measure_grasp(self, *, grasp: GraspCandidate) -> GraspMeasures:
        """
        :param grasp: A grasp of a thing of :attr:`world`.
        :return: What the grasp meets where it takes hold.
        """
        graspable = grasp.graspable
        root_T_grasp = grasp.grasp_pose.to_np()
        pinched = CollisionPieces.from_bodies(
            bodies=self._bodies_colliding(graspable=graspable), frame=graspable.root
        ).pinched_material(
            grasp_point=root_T_grasp[:3, 3],
            closing_axis=root_T_grasp[:3, 1],
            reach=self.material_searched,
        )
        if pinched is None:
            return GraspMeasures(material_between_fingers=0.0, finger_surfaces=[])
        return GraspMeasures(
            material_between_fingers=pinched.thickness,
            finger_surfaces=[
                self._finger_surface(
                    graspable=graspable,
                    root_P_grasp=root_T_grasp[:3, 3],
                    pinched=pinched,
                    side=side,
                )
                for side in FingerSide
            ],
        )

    @staticmethod
    def _bodies_colliding(*, graspable: IsGraspable) -> list[Body]:
        """
        :param graspable: A graspable thing.
        :return: The bodies of the thing that have a collision shape, each once.
        """
        return [
            body
            for body in {body.id: body for body in graspable.bodies}.values()
            if body.has_collision()
        ]

    def _finger_surface(
        self,
        *,
        graspable: IsGraspable,
        root_P_grasp: np.ndarray,
        pinched: PinchedMaterial,
        side: FingerSide,
    ) -> FingerSurface:
        """
        :param graspable: The thing grasped.
        :param root_P_grasp: The grasp point, in the frame of the thing's root body.
        :param pinched: The material of the thing the fingers close on.
        :param side: A side of the grasp point.
        :return: The surface the finger of that side meets, with the room behind it up
            to the nearer of the thing's own next material and another body.
        """
        world_T_root = graspable.root.global_pose.to_np()
        root_V_finger = pinched.closing_axis * side.direction_sign
        world_V_finger = world_T_root[:3, :3] @ root_V_finger
        distance = pinched.distance_to_surface(side=side)
        world_P_surface = (
            world_T_root[:3, :3] @ (root_P_grasp + root_V_finger * distance)
            + world_T_root[:3, 3]
        )
        room = self._room_up_to_another_body(
            own_bodies=self._bodies_colliding(graspable=graspable),
            world_P_surface=world_P_surface,
            world_V_finger=world_V_finger,
        )
        own_room = pinched.room_behind_surface(side=side)
        if own_room is not None and (room is None or own_room < room.distance):
            room = RoomEndedByBody(distance=own_room, body=graspable.root)
        return FingerSurface(
            side=side,
            elevation=math.asin(max(-1.0, min(1.0, float(world_V_finger[2])))),
            distance_from_grasp_point=distance,
            angle_off_square=pinched.angle_off_square(side=side),
            room_behind=None if room is None else room.distance,
            body_behind=None if room is None else room.body,
        )

    def _room_up_to_another_body(
        self,
        *,
        own_bodies: list[Body],
        world_P_surface: np.ndarray,
        world_V_finger: np.ndarray,
    ) -> RoomEndedByBody | None:
        """
        :param own_bodies: The bodies of the thing grasped.
        :param world_P_surface: The point of the surface a finger meets, in the world.
        :param world_V_finger: The direction from the surface towards the finger.
        :return: The room behind the surface up to the nearest other body of
            :attr:`world`; ``None`` if none begins within :attr:`room_searched`.
        """
        hits = self.world.ray_tracer.ray_test(
            origin_points=world_P_surface[None, :],
            target_points=(world_P_surface + world_V_finger)[None, :],
            multiple_hits=True,
            max_distance=self.room_searched,
        )
        of_others = [
            RoomEndedByBody(
                distance=float(np.linalg.norm(point - world_P_surface)), body=body
            )
            for point, body in zip(hits.hit_points, hits.bodies)
            if body not in own_bodies
        ]
        if not of_others:
            return None
        return min(of_others, key=lambda room: room.distance)


# %% the tips of a gripper's fingers
@dataclass(eq=False, kw_only=True)
class FingertipShape:
    """
    The tips of the fingers of a gripper as the shapes they collide as, in the gripper's
    tool frame.
    """

    tips: list[trimesh.Trimesh]
    """
    The shape of each fingertip.
    """

    approach_axis: np.ndarray
    """
    The direction the gripper travels towards what it grasps.
    """

    closing_axis: np.ndarray
    """
    The direction the fingers close along.
    """

    meeting_point: np.ndarray
    """
    Where the fingers meet, which a grasp point is aimed at.
    """

    end_depth: float = 0.005
    """
    How far behind the foremost point of a fingertip its end reaches, in metres.
    """

    @classmethod
    def from_gripper(cls, *, gripper: HasTwoFingers) -> Self:
        """
        :param gripper: A gripper with two fingers, as it stands.
        :return: The shape of its fingertips.
        """
        fingertips = gripper.fingertips
        return cls(
            tips=[
                trimesh.util.concatenate(
                    [
                        shape.mesh_in_frame(gripper.tool_frame)
                        for shape in tip.collision.shapes
                    ]
                )
                for tip in fingertips.both
            ],
            approach_axis=gripper.approach_axis.to_np()[:3],
            closing_axis=fingertips.closing_axis.to_np()[:3],
            meeting_point=fingertips.tool_P_grasp.to_np()[:3],
        )

    @property
    def reach_beyond_meeting_point(self) -> float:
        """
        How far the fingertips stand beyond :attr:`meeting_point` along
        :attr:`approach_axis`, in metres.
        """
        return max(self._tip_reach(tip=tip) for tip in self.tips)

    @property
    def thickness_beyond_meeting_point(self) -> float:
        """
        How thick the thickest fingertip is along :attr:`closing_axis` over its part
        beyond :attr:`meeting_point`, in metres: the room a finger needs behind a
        surface it meets, at the grasp point.
        """
        return max(
            self._thickness_of_tip_part(tip=tip, behind_end=self._tip_reach(tip=tip))
            for tip in self.tips
        )

    @property
    def thickness_near_end(self) -> float:
        """
        How thick the thickest fingertip is along :attr:`closing_axis` over the
        foremost :attr:`end_depth` of it, in metres: the room its end needs to slide
        behind an edge.
        """
        return max(
            self._thickness_of_tip_part(tip=tip, behind_end=self.end_depth)
            for tip in self.tips
        )

    def _tip_reach(self, *, tip: trimesh.Trimesh) -> float:
        """
        :param tip: One of :attr:`tips`.
        :return: How far the tip stands beyond :attr:`meeting_point` along
            :attr:`approach_axis`, in metres.
        """
        return float(((tip.vertices - self.meeting_point) @ self.approach_axis).max())

    def _thickness_of_tip_part(
        self, *, tip: trimesh.Trimesh, behind_end: float
    ) -> float:
        """
        :param tip: One of :attr:`tips`.
        :param behind_end: How far behind the foremost point of the tip its part
            reaches, in metres.
        :return: The extent along :attr:`closing_axis` of that foremost part of the
            tip: of its corners there and of where its edges cross the plane it ends
            at.
        """
        along_approach = tip.vertices @ self.approach_axis
        in_part = along_approach - (along_approach.max() - behind_end)
        starts, ends = tip.edges_unique[:, 0], tip.edges_unique[:, 1]
        crossing = in_part[starts] * in_part[ends] < 0.0
        fraction = in_part[starts][crossing] / (
            in_part[starts][crossing] - in_part[ends][crossing]
        )
        crossings = tip.vertices[starts][crossing] + fraction[:, None] * (
            tip.vertices[ends][crossing] - tip.vertices[starts][crossing]
        )
        across = np.concatenate([tip.vertices[in_part > 0.0], crossings]) @ (
            self.closing_axis
        )
        if across.size == 0:
            return 0.0
        return float(np.ptp(across))
