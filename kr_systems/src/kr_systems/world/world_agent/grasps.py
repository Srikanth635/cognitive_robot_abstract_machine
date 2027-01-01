"""
What can be asked about a grasp before the robot takes it, such as whether the open hand
has room there. It goes into one query with the arms of the robot::

    on_mug = GraspsOn(thing=mug, part=GraspedPart.BODY)()
    grasp = variable(GraspCandidate, domain=on_mug)
    arm = variable(Arm, domain=robot.all_arms)
    hand = arm.end_effector
    set_of(arm, grasp).where(
        ApproachOf(grasp=grasp) == Approach.FROM_THE_SIDE,
        FitsBetweenFingers(grasp=grasp, end_effector=hand),
        HasRoomForHand(grasp=grasp, end_effector=hand),
    )
"""

from __future__ import annotations

import functools
from abc import ABC
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

import numpy as np
import trimesh
from kr_systems import DOES_NOT_APPLY, NOT_KNOWN, NotKnown, ValueOf, YesOrNo
from krrood.bounds import Bounds
from krrood.patterns.classproperty import classproperty
from krrood_spatial_math.spatial_types import Pose3Dimensional
from scipy.spatial.transform import Rotation
from kr_systems.cram_interface.grasps import (
    AxialGrasp,
    GraspCandidate,
    PinchTheTopOfAWall,
)
from kr_systems.cram_interface.robots import EndEffector, GripperState, HasTwoFingers
from kr_systems.cram_interface.things import Handle, HasParts, IsGraspable
from kr_systems.cram_interface.world import Body
from trimesh.collision import CollisionManager
from trimesh.ray.ray_triangle import RayMeshIntersector

from kr_systems.world.world_agent.things import FillLevelOf, PartsOf


class GraspedPart(StrEnum):
    """
    The part of a thing that a hand closes on.
    """

    HANDLE = "handle"
    RIM = "rim"
    BODY = "body"


class Approach(StrEnum):
    """
    The direction from which a hand comes.
    """

    FROM_ABOVE = "from above"
    SLANTED = "at a slant"
    FROM_THE_SIDE = "from the side"
    FROM_BELOW = "from below"

    @property
    def steepness(self) -> float:
        """
        How steeply a hand that comes like this points down, in degrees, in the middle
        of what counts as that.
        """
        return {
            Approach.FROM_ABOVE: 90.0,
            Approach.SLANTED: 45.0,
            Approach.FROM_THE_SIDE: 0.0,
            Approach.FROM_BELOW: -90.0,
        }[self]


ROOM_UNDER_THE_HAND = 0.07
"""
How far a hand that holds something from the side stays above what the thing stands on,
in metres, if the thing is high enough for that.

The forearm behind a level hand is low over the table as well, and Giskard keeps it 5 cm
away from the table and from what stands there. With less room under the hand, it stops
before the thing stands.
"""

LEVEL_BELOW_THE_TOP = 0.02
"""
How far below the top of a thing a level hand holds it at least, in metres, so that the
ends of the fingers are still at the thing.
"""

ABOVE_THE_BOTTOM = 0.005
"""
How far the ends of the fingers stay above the bottom of a thing that is held from
above, in metres.

A plate has a floor that a finger would be in otherwise.
"""


# %% the shapes that a question goes by


@dataclass(frozen=True, eq=False, kw_only=True)
class OpenHand:
    """
    The shape of an open hand, seen from the grasp that it takes.

    The first axis is the approach, the second one goes from finger to finger, and the
    origin is where the fingers meet, as in the frame of a grasp in CRAM.
    """

    parts: tuple[trimesh.Trimesh, ...]
    """
    The palm and each part of the fingers.
    """

    opening: float
    """
    How far the fingers are apart, in metres.
    """

    while_closing: np.ndarray
    """
    The corners of everything that the hand sweeps over while it closes, one in each
    row.
    """

    when_closed: np.ndarray
    """
    Its corners once it is closed.
    """

    @classmethod
    def from_end_effector(
        cls, *, end_effector: HasTwoFingers, moments_while_closing: int = 9
    ) -> OpenHand:
        """
        The hand is not moved for it, since the world is only looked at.

        :param moments_while_closing: At how many moments its shape is looked at while
            it closes.
        :return: The shape that a hand has once it is open, and until it is closed.
        """
        opened, closed = (
            cls._positions_in(end_effector=end_effector, state=state)
            for state in (GripperState.OPEN, GripperState.CLOSE)
        )
        shapes = [
            cls._parts_at(
                end_effector=end_effector,
                positions={
                    each: (1 - share) * opened[each] + share * closed[each]
                    for each in opened
                },
            )
            for share in np.linspace(0.0, 1.0, moments_while_closing)
        ]
        corners = [
            np.vstack([each.convex_hull.vertices for each in parts]) for parts in shapes
        ]
        return cls(
            parts=tuple(shapes[0]),
            opening=end_effector.separation_when_open,
            while_closing=np.vstack(corners),
            when_closed=corners[-1],
        )

    @staticmethod
    def _positions_in(
        *, end_effector: HasTwoFingers, state: GripperState
    ) -> dict[UUID, float]:
        """
        :return: Where everything that moves the fingers is in a state of the hand.
        """
        joints = end_effector.get_joint_state_by_type(state_type=state)
        return {
            connection.raw_dof.id: (value - connection.offset) / connection.multiplier
            for connection, value in joints.items()
        }

    @staticmethod
    def _parts_at(
        *, end_effector: HasTwoFingers, positions: dict[UUID, float]
    ) -> list[trimesh.Trimesh]:
        """
        :param positions: Where everything is that moves the fingers.
        :return: The parts of the hand then, seen from its grasp.
        """
        world, tool_frame = end_effector._world, end_effector.tool_frame
        tool_T_grasp = np.eye(4)
        tool_T_grasp[:3, :3] = end_effector.tool_R_grasp.to_np()[:3, :3]
        tool_T_grasp[:3, 3] = end_effector.tool_P_grasp_when_closed.to_np()[:3]
        held = {*end_effector.held_bodies}
        parts = []
        for body in end_effector.bodies_with_collision:
            if body in held:
                continue
            tool_T_body = world.compose_forward_kinematics_expression(
                root=tool_frame, tip=body
            )
            joints = tool_T_body.free_variables()
            if joints:
                tool_T_body = tool_T_body.substitute(
                    old_variables=joints,
                    new_variables=[
                        positions.get(each.dof.id, world.state[each.dof.id].position)
                        for each in joints
                    ],
                )
            mesh = body.collision.combined_mesh.copy()
            mesh.apply_transform(np.linalg.inv(tool_T_grasp) @ tool_T_body.to_np())
            parts.append(mesh)
        return parts

    @property
    def reach_beyond_grasp(self) -> float:
        """
        How far the ends of the open fingers are beyond where they will meet, in metres.

        Zero if they only get there while they close.
        """
        return max(0.0, float(max(each.bounds[1][0] for each in self.parts)))

    @property
    def reach_below_grasp(self) -> float:
        """
        How far the hand reaches below where the fingers meet if it is held level, in
        metres.
        """
        return float(max(-each.bounds[0][2] for each in self.parts))

    def placed(
        self, *, frame_T_grasp: np.ndarray, pulled_back: float = 0.0
    ) -> list[trimesh.Trimesh]:
        """
        :param frame_T_grasp: Where the grasp is.
        :param pulled_back: How far the hand stays behind it, in metres.
        :return: The parts of the hand in the frame of the grasp's pose.
        """
        frame_T_hand = frame_T_grasp @ trimesh.transformations.translation_matrix(
            [-pulled_back, 0.0, 0.0]
        )
        moved = [each.copy() for each in self.parts]
        for each in moved:
            each.apply_transform(frame_T_hand)
        return moved


@functools.lru_cache(maxsize=4)
def open_hand_of(end_effector: HasTwoFingers) -> OpenHand:
    """
    :return: The shape of a hand, which is worked out once, since it never changes.
    """
    return OpenHand.from_end_effector(end_effector=end_effector)


def handles_of(*, thing: IsGraspable) -> list[Handle]:
    """
    :return: The handles of a thing, also one that is only mounted on it.
    """
    return [each for each in PartsOf(whole=thing)() if isinstance(each, Handle)]


@dataclass(frozen=True, eq=False, kw_only=True)
class Shape:
    """
    The surface of a thing with all its parts, in the frame of its body.
    """

    surface: trimesh.Trimesh
    """
    What it looks like, or else what it collides as, as CRAM places grasps on it.
    """

    @classmethod
    def from_thing(cls, *, thing: IsGraspable, with_parts: bool = True) -> Shape:
        """
        CRAM's ``grasp_surface`` moves the mesh of a part itself, so the part is
        somewhere else each time it is called. In here, copies are moved.

        :param with_parts: Whether its handles and other parts belong to it.
        :return: The shape of a thing, empty if it has none.
        """
        surfaces = []
        bodies = cls._bodies_of(thing=thing) if with_parts else [thing.root]
        for body in bodies:
            shapes = body.visual or body.collision
            if not shapes:
                continue
            thing_T_body = body._world.compute_forward_kinematics_np(
                root=thing.root, tip=body
            )
            surfaces.append(shapes.combined_mesh.copy().apply_transform(thing_T_body))
        return cls(surface=trimesh.util.concatenate(surfaces))

    @staticmethod
    def _bodies_of(*, thing: IsGraspable) -> list[Body]:
        """
        :return: The body of a thing, those of the parts that it names, and those of
            its handles, each once.
        """
        named = thing.parts if isinstance(thing, HasParts) else []
        parts = [thing, *named, *handles_of(thing=thing)]
        return [*{each.root.id: each.root for each in parts}.values()]

    @property
    def low(self) -> np.ndarray:
        """
        The lowest corner of the box around it.
        """
        return self.surface.bounds[0]

    @property
    def high(self) -> np.ndarray:
        """
        The highest corner of the box around it.
        """
        return self.surface.bounds[1]

    @property
    def height(self) -> float:
        """
        How high it is, in metres.
        """
        return float(self.high[2] - self.low[2])

    @functools.cached_property
    def rays(self) -> RayMeshIntersector:
        """
        What follows a ray through it.

        Embree misses one side of a thin wall, so it is the exact one, as in CRAM.
        """
        return RayMeshIntersector(self.surface)

    @property
    def _beside_edges(self) -> np.ndarray:
        """
        A hundredth of a millimetre to the side.

        A ray right through the edge between two triangles can miss both, and through
        the middle of a box it often is.
        """
        return np.array([0.7e-5, 1.1e-5, 1.3e-5])

    def crossings(self, *, point: np.ndarray, direction: np.ndarray) -> np.ndarray:
        """
        :return: Where a line crosses the surface, as distances from a point on it, in
            order.
        """
        length = float(np.linalg.norm(self.high - self.low)) + float(
            np.linalg.norm(point - (self.high + self.low) / 2)
        )
        found, _, _ = self.rays.intersects_location(
            ray_origins=[point - length * direction + self._beside_edges],
            ray_directions=[direction],
        )
        distances = np.sort((np.asarray(found).reshape(-1, 3) - point) @ direction)
        return distances

    def is_inside(self, *, points: np.ndarray) -> np.ndarray:
        """
        A point is inside a vessel if there is something under it and nothing over it.

        :param points: One in each row.
        :return: For each point, whether it is where the contents go.
        """
        lowest, highest = self.low - 1e-6, self.high + 1e-6
        inside = np.all((points > lowest) & (points < highest), axis=1)
        for direction, is_hit in (([0, 0, -1], True), ([0, 0, 1], False)):
            chosen = np.flatnonzero(inside)
            if not len(chosen):
                break
            hits = self.rays.intersects_any(
                ray_origins=points[chosen] + self._beside_edges,
                ray_directions=np.tile(np.array(direction, float), (len(chosen), 1)),
            )
            inside[chosen] = hits == is_hit
        return inside

    def points_in_opening(self, *, along_each_side: int = 15) -> np.ndarray:
        """
        :param along_each_side: How many points are looked at along each side.
        :return: Points spread evenly over the opening at the top. None if it is closed.
        """
        edge = (self.high - self.low) / (2 * along_each_side)
        x, y = (
            np.linspace(
                self.low[axis] + edge[axis],
                self.high[axis] - edge[axis],
                along_each_side,
            )
            for axis in (0, 1)
        )
        grid = np.array(np.meshgrid(x, y)).reshape(2, -1).T
        # just below the top, where a rim still is around it
        top = np.full((len(grid), 1), self.high[2] - 0.02 * self.height)
        points = np.hstack([grid, top])
        return points[self.is_inside(points=points)]


# %% where the grasps are


@dataclass(eq=False, kw_only=True)
class GraspsOn(ValueOf):
    """
    The grasps on one part of a thing, evenly spread around it.

    The poses are those of CRAM's own kinds of grasps. All of them are in the frame of
    the thing, also those on its handle: whatever CRAM is given as the graspable is what
    it lifts, and that would be the handle alone.
    """

    thing: IsGraspable
    """
    The thing.
    """

    part: GraspedPart
    """
    Where on it.
    """

    directions: int = 12
    """
    From how many directions around it.
    """

    below_the_top: float = 0.03
    """
    How far below the top the fingers meet if they come from above, in metres.
    """

    level_below_the_top: float = LEVEL_BELOW_THE_TOP
    """
    How far below the top the fingers meet at least if they come from the side, in
    metres.
    """

    above_the_bottom: float = 0.0
    """
    How far above the bottom the fingers meet at least if they come from the side, in
    metres.

    A hand that is thicker than that is in the way of what the thing is put down on.
    """

    hands: tuple[OpenHand, ...] = ()
    """
    The hands that could take it.

    From above, each stays so high that nothing of it gets into what the thing stands on
    while it closes. Something flat is held with the ends of the fingers then.
    """

    lean: float = 0.0
    """
    How far the hand leans off straight down if it comes from above, in radians.

    An arm that does not get its hand over something high up may still reach it so.
    """

    def __call__(self) -> list[GraspCandidate]:
        match self.part:
            case GraspedPart.HANDLE:
                return self._on_handles()
            case GraspedPart.RIM:
                return self._on_rim()
            case _ if self.lean:
                return self._down_on_the_middle()
            case _:
                return [*self._around_the_middle(), *self._down_on_the_middle()]

    @functools.cached_property
    def _shape_alone(self) -> Shape:
        """
        The shape of the thing without a handle, so that its middle is not beside it.
        """
        return Shape.from_thing(thing=self.thing, with_parts=False)

    @property
    def _angles(self) -> list[float]:
        """
        The directions around the thing, in radians.
        """
        step = 2 * np.pi / self.directions
        return [step * each for each in range(self.directions)]

    def _on_handles(self) -> list[GraspCandidate]:
        """
        :return: The grasps across the bar of each handle.
        """
        return [
            self._on_whole(candidate=grasp.grasp_candidate(graspable=handle))
            for handle in handles_of(thing=self.thing)
            for angle in self._angles
            for grasp in [AxialGrasp(position=0.5, angle=angle)]
        ]

    def _on_rim(self) -> list[GraspCandidate]:
        """
        CRAM's ``SurfaceGrasp`` has the same poses, but reads them from a shape whose
        parts it moves each time, see :meth:`Shape.from_thing`.

        :return: The grasps that pinch the wall at the top of an open vessel, as deep as
            CRAM's strategy for it says.
        """
        shape, strategy = self._shape_alone, PinchTheTopOfAWall()
        if not len(shape.points_in_opening()):
            return []
        below = strategy.rim_depth * self._middle_of(bounds=strategy.rim_fraction)
        middle = (shape.low + shape.high) / 2
        middle[2] = shape.high[2] - min(below, shape.height / 2)
        found = []
        for outwards in self._directions_around:
            crossings = shape.crossings(point=middle, direction=outwards)
            # as in CRAM, the first two surfaces from the middle are the wall
            wall = crossings[crossings > 0][:2]
            if len(wall) < 2:
                continue
            point = middle + wall.mean() * outwards
            found += [
                self._from_above(point=point, rotation=rotation)
                for rotation in self._pinching(outwards=outwards)
            ]
        return [each for each in found if each is not None]

    @property
    def _directions_around(self) -> list[np.ndarray]:
        """
        The directions around the thing, each as a vector.
        """
        return [np.array([np.cos(angle), np.sin(angle), 0.0]) for angle in self._angles]

    def _from_above(
        self, *, point: np.ndarray, rotation: Rotation
    ) -> GraspCandidate | None:
        """
        :param point: Where the fingers would meet if there was room for that.
        :param rotation: How the hand is turned.
        :return: The grasp there, with the hand drawn back until every part of it stays
            above the bottom of the thing. None if the closed fingers do not get to the
            thing any more then.
        """
        if not self.hands:
            return self._at(point=point, rotation=rotation)
        shape, approach = self._shape_alone, rotation.apply([1.0, 0.0, 0.0])
        downwards = rotation.inv().apply([0.0, 0.0, -1.0])
        lowest = point[2] - max(
            float((each.while_closing @ downwards).max()) for each in self.hands
        )
        allowed = shape.low[2] + min(ABOVE_THE_BOTTOM, shape.height / 2)
        higher = max(0.0, allowed - lowest)
        reaches_down = min(
            float((each.when_closed @ downwards).max()) for each in self.hands
        )
        if higher > reaches_down + 1e-6:
            return None
        drawn_back = point + approach * higher / approach[2]
        return self._at(point=drawn_back, rotation=rotation)

    @staticmethod
    def _middle_of(*, bounds: Bounds[float]) -> float:
        """
        :return: What is halfway between two bounds.
        """
        return (bounds.lower + bounds.upper) / 2

    def _pinching(self, *, outwards: np.ndarray) -> list[Rotation]:
        """
        A hand that leans outwards has its outer finger low, and one that leans along
        the wall has both at the same height, so a hand that has to lean is offered as
        both.

        :param outwards: The direction from the middle of the vessel to its wall.
        :return: How the hand can be turned to close across the wall.
        """
        upright = Rotation.from_matrix(
            np.column_stack(
                [[0.0, 0.0, -1.0], outwards, np.cross([0.0, 0.0, -1.0], outwards)]
            )
        )
        if self.lean:
            outer = upright * Rotation.from_euler("z", -self.lean)
            return [outer, *self._leaning(upright=upright)]
        usual = self._middle_of(bounds=PinchTheTopOfAWall().pitch)
        return [upright, upright * Rotation.from_euler("z", -usual)]

    def _leaning(self, *, upright: Rotation) -> list[Rotation]:
        """
        :param upright: How a hand is turned that comes straight down.
        :return: How it is turned if it leans to either side, with both fingers at the
            same height.
        """
        if not self.lean:
            return [upright]
        return [
            upright * Rotation.from_euler("y", lean) for lean in (self.lean, -self.lean)
        ]

    def _on_whole(self, *, candidate: GraspCandidate) -> GraspCandidate:
        """
        :return: A grasp on a part as one on the thing.
        """
        if candidate.graspable is self.thing:
            return candidate
        body = self.thing.root
        pose = body._world.transform(
            spatial_object=candidate.grasp_pose, target_frame=body
        )
        return GraspCandidate(graspable=self.thing, grasp_pose=pose)

    def _around_the_middle(self) -> list[GraspCandidate]:
        """
        CRAM takes them at the origin of the body, which for many meshes is where the
        thing stands on the table.

        :return: The grasps from the side, with the fingers level: at half the height,
            or higher if the hand needs the room below.
        """
        shape = self._shape_alone
        middle = (shape.low + shape.high) / 2
        highest = shape.high[2] - min(self.level_below_the_top, shape.height / 2)
        lowest = min(shape.low[2] + self.above_the_bottom, highest)
        middle[2] = max(middle[2], lowest)
        return [
            self._at(point=middle, rotation=Rotation.from_euler("z", angle))
            for angle in self._angles
        ]

    def _down_on_the_middle(self) -> list[GraspCandidate]:
        """
        :return: The grasps from above, near the top.
        """
        shape = self._shape_alone
        point = (shape.low + shape.high) / 2
        point[2] = shape.high[2] - min(self.below_the_top, shape.height / 2)
        found = [
            self._from_above(point=point, rotation=rotation)
            for angle in self._angles
            for rotation in self._leaning(
                upright=Rotation.from_euler("ZY", [angle, np.pi / 2])
            )
        ]
        return [each for each in found if each is not None]

    def _at(self, *, point: np.ndarray, rotation: Rotation) -> GraspCandidate:
        """
        :return: The grasp at a point in the frame of the thing.
        """
        x, y, z = map(float, point)
        quat_x, quat_y, quat_z, quat_w = map(float, rotation.as_quat())
        pose = Pose3Dimensional.from_xyz_quaternion(
            pos_x=x,
            pos_y=y,
            pos_z=z,
            quat_x=quat_x,
            quat_y=quat_y,
            quat_z=quat_z,
            quat_w=quat_w,
            reference_frame=self.thing.root,
        )
        return GraspCandidate(graspable=self.thing, grasp_pose=pose)


# %% what a grasp is like


@dataclass(eq=False, kw_only=True)
class ApproachOf(ValueOf):
    """
    From where the hand comes for a grasp, as the thing stands now.
    """

    grasp: GraspCandidate
    """
    The grasp.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "grasp"

    def __call__(self) -> Approach:
        downwards = -float(self.grasp.world_T_grasp.to_np()[2, 0])
        steepness = np.degrees(np.arcsin(np.clip(downwards, -1.0, 1.0)))
        if steepness >= 60:
            return Approach.FROM_ABOVE
        if steepness > 30:
            return Approach.SLANTED
        return Approach.FROM_THE_SIDE if steepness >= -30 else Approach.FROM_BELOW


@dataclass(eq=False, kw_only=True)
class WidthBetweenFingers(ValueOf):
    """
    How wide it is what the fingers close on, in metres.

    That is the wall alone if the grasp is at the rim of a mug, and the whole mug if the
    grasp is around it.
    """

    grasp: GraspCandidate
    """
    The grasp.
    """

    inside: float = 0.002
    """
    How far inside of the thing it is looked if the fingers meet above it and only their
    ends are at it, in metres.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "grasp"

    def __call__(self) -> float:
        root_T_grasp = self.grasp.grasp_pose.to_np()
        shape = Shape.from_thing(thing=self.grasp.graspable)
        approach, closing = root_T_grasp[:3, 0], root_T_grasp[:3, 1]
        point = root_T_grasp[:3, 3]
        crossings = shape.crossings(point=point, direction=closing)
        ahead = shape.crossings(point=point, direction=approach)
        ahead = ahead[ahead > 0]
        if not len(crossings) and len(ahead):
            # the fingers meet before the thing, and only their ends are at it
            point = point + (ahead[0] + self.inside) * approach
            crossings = shape.crossings(point=point, direction=closing)
        if len(crossings) < 2:
            return NOT_KNOWN
        is_a_solid = len(crossings) % 2 == 0
        for near, far in zip(crossings[::2], crossings[1::2], strict=False):
            if is_a_solid and near <= 0 <= far:
                return float(far - near)
        return float(crossings[-1] - crossings[0])


# %% whether a hand fits there


@dataclass(eq=False, kw_only=True)
class AboutAHand(ABC):
    """
    A question about a grasp and the hand that is to take it.
    """

    grasp: GraspCandidate
    """
    The grasp.
    """

    end_effector: EndEffector
    """
    The hand.

    What is asked of one without two fingers is not known, since CRAM does not tell
    where it holds something.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "grasp"

    @property
    def hand(self) -> OpenHand | NotKnown:
        """
        The shape of the hand once it is open, as far as it is known.
        """
        if not isinstance(self.end_effector, HasTwoFingers):
            return NOT_KNOWN
        return open_hand_of(self.end_effector)

    @functools.cached_property
    def shape(self) -> Shape:
        """
        The shape of the thing.
        """
        return Shape.from_thing(thing=self.grasp.graspable)

    @property
    def hand_at_thing(self) -> list[trimesh.Trimesh]:
        """
        The parts of the hand in the frame of the thing.
        """
        return self.hand.placed(frame_T_grasp=self.grasp.grasp_pose.to_np())


@dataclass(eq=False, kw_only=True)
class FitsBetweenFingers(AboutAHand, YesOrNo):
    """
    Whether a hand opens wide enough for a grasp.
    """

    room_to_spare: float = 0.005
    """
    How much wider the hand has to open, in metres.
    """

    @property
    def said(self) -> bool | NotKnown:
        """
        Yes or no, or that nobody knows how wide it is there or how far the hand opens.
        """
        width = WidthBetweenFingers(grasp=self.grasp)()
        if width is NOT_KNOWN or self.hand is NOT_KNOWN:
            return NOT_KNOWN
        return bool(width + self.room_to_spare <= self.hand.opening)


@dataclass(eq=False, kw_only=True)
class InTheWayOfHand(AboutAHand, ValueOf):
    """
    The bodies that the open hand would run into at a grasp, the thing itself included.

    For everything but the thing, the hand is taken to stay so far back that only the
    ends of the fingers hold it. Otherwise nothing flat could be taken from a table.
    """

    def __call__(self) -> list[Body]:
        if self.hand is NOT_KNOWN:
            return NOT_KNOWN
        world_T_grasp, hand = self.grasp.world_T_grasp.to_np(), self.hand
        others, own = self._others_and_own()
        there = hand.placed(frame_T_grasp=world_T_grasp)
        behind = hand.placed(
            frame_T_grasp=world_T_grasp, pulled_back=hand.reach_beyond_grasp
        )
        return [
            *self._met(parts=there, among=own),
            *self._met(parts=behind, among=others),
        ]

    def _others_and_own(self) -> tuple[list[Body], list[Body]]:
        """
        :return: Every other body that does not move along with the robot, and those of
            the thing.
        """
        world, thing = self.grasp.graspable.root._world, self.grasp.graspable.root
        own = {*world.get_kinematic_structure_entities_of_branch(root=thing)}
        robot = self.end_effector._robot.root
        moving = {*world.get_kinematic_structure_entities_of_branch(root=robot)}
        others = [
            each for each in world.bodies_with_collision if each not in moving | own
        ]
        return others, [each for each in world.bodies_with_collision if each in own]

    def _met(self, *, parts: list[trimesh.Trimesh], among: list[Body]) -> list[Body]:
        """
        :param parts: The parts of the hand in the world.
        :return: The bodies that they would run into.
        """
        low = np.min([each.bounds[0] for each in parts], axis=0)
        high = np.max([each.bounds[1] for each in parts], axis=0)
        near = [each for each in among if self._is_near(body=each, low=low, high=high)]
        if not near:
            return []
        manager = CollisionManager()
        for number, each in enumerate(parts):
            manager.add_object(str(number), each)
        return [
            each
            for each in near
            if manager.in_collision_single(
                each.collision.combined_mesh, each.global_transform.to_np()
            )
        ]

    @staticmethod
    def _is_near(*, body: Body, low: np.ndarray, high: np.ndarray) -> bool:
        """
        :param low: The lowest corner of the box around the hand.
        :param high: Its highest corner.
        :return: Whether the box around a body meets the one around the hand.
        """
        world_T_body = body.global_transform.to_np()
        corners = trimesh.bounds.corners(body.collision.combined_mesh.bounds)
        there = trimesh.transform_points(corners, world_T_body)
        return bool(
            np.all(there.min(axis=0) <= high) and np.all(there.max(axis=0) >= low)
        )


@dataclass(eq=False, kw_only=True)
class HasRoomForHand(AboutAHand, YesOrNo):
    """
    Whether the open hand would run into nothing at a grasp, see
    :class:`InTheWayOfHand`.
    """

    @property
    def said(self) -> bool | NotKnown:
        """
        Yes, no or not known.
        """
        met = InTheWayOfHand(grasp=self.grasp, end_effector=self.end_effector)()
        return NOT_KNOWN if met is NOT_KNOWN else not met


# %% what becomes of the contents


@dataclass(eq=False, kw_only=True)
class ReachesIntoContents(AboutAHand, YesOrNo):
    """
    Whether a finger would be in what is in a vessel.
    """

    @property
    def said(self) -> bool | NotKnown:
        """
        Yes or no, or that nobody has measured how full it is, if that matters, or where
        the fingers are.
        """
        if self.hand is NOT_KNOWN:
            return NOT_KNOWN
        points = np.vstack([each.vertices for each in self.hand_at_thing])
        inside = points[self.shape.is_inside(points=points)]
        if not len(inside):
            return False
        level = FillLevelOf(thing=self.grasp.graspable)()
        if level is NOT_KNOWN:
            return NOT_KNOWN
        surface = self.shape.low[2] + level * self.shape.height
        return bool(level > 0 and inside[:, 2].min() < surface)


@dataclass(eq=False, kw_only=True)
class ShareOfOpeningCovered(AboutAHand, ValueOf):
    """
    How much of the opening of a vessel is under the hand, from 0 to 1.

    It does not apply to what has no opening.
    """

    def __call__(self) -> float:
        points = self.shape.points_in_opening()
        if not len(points):
            return DOES_NOT_APPLY
        if self.hand is NOT_KNOWN:
            return NOT_KNOWN
        upwards = np.tile([0.0, 0.0, 1.0], (len(points), 1))
        covered = np.zeros(len(points), dtype=bool)
        for each in self.hand_at_thing:
            covered |= RayMeshIntersector(each).intersects_any(
                ray_origins=points, ray_directions=upwards
            )
        return float(covered.mean())
