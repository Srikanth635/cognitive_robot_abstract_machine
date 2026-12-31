"""
The small part of the world that a trial copies, complete enough to repeat the trial
without the digital twin.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import IntFlag, StrEnum

import mujoco
import numpy as np
import trimesh
from semantic_digital_twin.physics.equations.projectile_motion import ProjectileMotion
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Self

from kr_systems.world.inner_world.facts import Facts, LikelyValue


class Role(StrEnum):
    """
    What a body does in a trial.
    """

    PLACED = "placed"
    """
    The thing in the hand.
    """

    LOOSE = "loose"
    """
    Can be pushed over.
    """

    FIXED = "fixed"
    """
    Furniture and walls.
    """

    ROBOT = "robot"
    """
    Moves as it was recorded, whatever is in its way.
    """


class ContactBit(IntFlag):
    """
    The groups that decide in MuJoCo who can touch whom.
    """

    ROBOT = 1
    LOOSE = 2
    FIXED = 4
    PLACED = 8


@dataclass(frozen=True, kw_only=True)
class BodyInScene:
    """
    One body in the small copy.
    """

    name: str
    """
    Its name in the digital twin.
    """

    role: Role
    """
    What it does in the trial.
    """

    parts: tuple[np.ndarray, ...]
    """
    The corners of its convex pieces in its own frame, in metres.
    """

    pose: np.ndarray
    """
    Where it is at the start, as a 4x4 matrix in the frame of the world.
    """

    weight: LikelyValue | None = None
    """
    What it weighs, in kilograms, if it can move.
    """

    friction_on_surface: LikelyValue | None = None
    """
    Its friction with what it stands on, if it can move.
    """

    friction_in_hand: LikelyValue | None = None
    """
    Its friction with a finger, if it can move.
    """

    is_filled: bool = False
    """
    Whether it is hollow in the digital twin but solid in the trial, since MuJoCo cannot
    do otherwise.
    """

    @classmethod
    def from_body(cls, *, body: Body, role: Role, facts: Facts) -> Self:
        """
        :param body: A body of the digital twin.
        :param role: What it does in the trial.
        :param facts: Knows how heavy it is and how much friction it has.
        """
        parts, is_filled = parts_of(body=body)
        known = {}
        if role in (Role.PLACED, Role.LOOSE):
            known = {
                "weight": facts.weight_of(body=body),
                "friction_on_surface": facts.friction_on_surface(body=body),
                "friction_in_hand": facts.friction_in_hand(body=body),
            }
        return cls(
            name=str(body.name.name),
            role=role,
            parts=parts,
            pose=body.global_transform.to_np().copy(),
            is_filled=is_filled,
            **known,
        )

    @property
    def can_move(self) -> bool:
        """
        Whether it moves by itself.
        """
        return self.role in (Role.PLACED, Role.LOOSE)

    @property
    def size(self) -> np.ndarray:
        """
        How large it is along its own axes, in metres.
        """
        corners = np.concatenate(self.parts)
        return corners.max(axis=0) - corners.min(axis=0)


def parts_of(*, body: Body) -> tuple[tuple[np.ndarray, ...], bool]:
    """
    :return: The corners of the convex pieces of a body, each of its shapes for itself,
        and whether something hollow had to be filled.
    """
    parts, filled = [], False
    for shape in body.collision:
        mesh = shape.mesh.copy()
        mesh.apply_transform(shape.origin.to_np())
        found, is_filled = convex_parts(mesh=mesh)
        parts += found
        filled |= is_filled
    return tuple(parts), filled


def convex_parts(
    *, mesh: trimesh.Trimesh, filled_from: float = 0.9
) -> tuple[tuple[np.ndarray, ...], bool]:
    """
    MuJoCo fills whatever is hollow. A cupboard made of boards is therefore taken apart
    into its boards.

    :param mesh: The shape.
    :param filled_from: Which share of its hull a shape has to fill to count as convex.
    :return: The corners of its convex pieces, and whether something hollow had to be
        filled after all.
    """

    def is_convex(piece: trimesh.Trimesh) -> bool:
        hull = piece.convex_hull.volume
        return hull < 1e-9 or abs(piece.volume) >= filled_from * hull

    if is_convex(mesh):
        return (np.asarray(mesh.convex_hull.vertices),), False
    merged = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=True)
    merged.merge_vertices(merge_norm=True, merge_tex=True)
    pieces = [
        each for each in merged.split(only_watertight=False) if len(each.vertices) > 3
    ]
    if len(pieces) > 1 and all(map(is_convex, pieces)):
        return tuple(np.asarray(each.convex_hull.vertices) for each in pieces), False
    return (np.asarray(mesh.convex_hull.vertices),), True


@dataclass(frozen=True, kw_only=True)
class Setting:
    """
    What can be changed between two trials of the same scene.
    """

    friction_share: float | None = None
    """
    Which end of its range the friction of every thing has: 0 for the low, 1 for the high
    end, and none for the likely value.
    """

    pace: float = 1.0
    """
    How many times as fast as it was recorded the robot moves.
    """

    without: tuple[str, ...] = ()
    """
    The things that are left out.
    """

    weights: dict[str, float] = field(default_factory=dict)
    """
    Other weights than the likely ones, in kilograms, by the name of the thing.
    """

    frictions: dict[str, float] = field(default_factory=dict)
    """
    Other frictions on the surface than the likely ones, by the name of the thing.
    """

    def friction_of(self, *, body: BodyInScene) -> float:
        """
        :return: The friction of a thing with what it stands on.
        """
        if body.name in self.frictions:
            return self.frictions[body.name]
        return self._at_share(known=body.friction_on_surface)

    def weight_of(self, *, body: BodyInScene) -> float:
        """
        :return: What a thing weighs, in kilograms.
        """
        return self.weights.get(body.name, body.weight.value)

    def _at_share(self, *, known: LikelyValue) -> float:
        """
        :return: The likely value, or the end of the range that is wanted.
        """
        if self.friction_share is None:
            return known.value
        return known.low + self.friction_share * (known.high - known.low)

    def changes_from(self, *, other: Setting) -> dict[str, tuple]:
        """
        :return: What is different, with the value there and here, by its name.
        """
        return {
            name: (getattr(other, name), here)
            for name, here in vars(self).items()
            if getattr(other, name) != here
        }


@dataclass(frozen=True, kw_only=True)
class Scene:
    """
    Everything that a trial needs, without the movement.
    """

    bodies: tuple[BodyInScene, ...]
    """
    The bodies.
    """

    timestep: float = 0.002
    """
    How far MuJoCo goes in one step, in seconds.
    """

    def named(self, *, name: str) -> BodyInScene:
        """
        :return: The body with a name.
        """
        return next(each for each in self.bodies if each.name == name)

    def with_role(self, *roles: Role) -> list[BodyInScene]:
        """
        :return: The bodies that do one of these things.
        """
        return [each for each in self.bodies if each.role in roles]

    def without(self, *, names: tuple[str, ...]) -> Self:
        """
        :return: The same scene with some things left out.
        """
        return replace(
            self, bodies=tuple(each for each in self.bodies if each.name not in names)
        )

    def build(self, *, setting: Setting) -> mujoco.MjModel:
        """
        The friction of a pair is that of the loose thing in it, or that of the hand if
        a finger touches it. MuJoCo would take the larger of both otherwise.

        :return: The scene in MuJoCo.
        """
        spec = mujoco.MjSpec()
        spec.option.timestep = self.timestep
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10
        spec.option.gravity = [0, 0, -ProjectileMotion.standard_gravity]
        for body in self.bodies:
            if body.name not in setting.without:
                self._add(spec=spec, body=body, setting=setting)
        return spec.compile()

    def _add(self, *, spec: mujoco.MjSpec, body: BodyInScene, setting: Setting) -> None:
        """
        Adds one body to the scene in MuJoCo.
        """
        contacts = {
            Role.ROBOT: (ContactBit.ROBOT, ContactBit.LOOSE | ContactBit.PLACED),
            Role.FIXED: (ContactBit.FIXED, ContactBit.LOOSE | ContactBit.PLACED),
            Role.LOOSE: (
                ContactBit.LOOSE,
                ContactBit.LOOSE
                | ContactBit.PLACED
                | ContactBit.FIXED
                | ContactBit.ROBOT,
            ),
            # The hand holds it, so at first it does not push against the hand.
            Role.PLACED: (ContactBit.PLACED, ContactBit.LOOSE | ContactBit.FIXED),
        }[body.role]
        in_hand = [
            each.friction_in_hand.value
            for each in self.with_role(Role.PLACED, Role.LOOSE)
        ]
        friction, priority = {
            Role.ROBOT: (float(np.mean(in_hand)), 2),
            Role.FIXED: (1.0, 0),
        }.get(body.role, (None, 1))
        if friction is None:
            friction = setting.friction_of(body=body)
        made = spec.worldbody.add_body(name=body.name)
        made.pos = body.pose[:3, 3]
        made.quat = quaternion_of(rotation=body.pose[:3, :3])
        if body.role is not Role.FIXED:
            made.add_freejoint(name=body.name)
        volumes = [
            max(trimesh.convex.convex_hull(part).volume, 1e-9) for part in body.parts
        ]
        # Nothing that it runs into can stop the robot.
        weight = 1000.0 if body.role is Role.ROBOT else None
        if body.can_move:
            weight = setting.weight_of(body=body)
        for number, (part, volume) in enumerate(zip(body.parts, volumes)):
            mesh = f"{body.name} {number}"
            spec.add_mesh(
                name=mesh,
                uservert=np.asarray(part, dtype=float).ravel(),
                maxhullvert=64,
                inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX,
            )
            geom = made.add_geom(
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh,
                friction=[friction, 0.005, 0.0001],
                priority=priority,
                contype=int(contacts[0]),
                conaffinity=int(contacts[1]),
            )
            if weight is not None:
                geom.mass = weight * volume / sum(volumes)


def quaternion_of(*, rotation: np.ndarray) -> np.ndarray:
    """
    :return: A rotation matrix as MuJoCo's quaternion.
    """
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, np.ascontiguousarray(rotation, dtype=float).ravel())
    return quaternion
