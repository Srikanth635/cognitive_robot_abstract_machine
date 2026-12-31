"""
Lets the end of an action happen in MuJoCo and says what became of each thing.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import StrEnum

import mujoco
import numpy as np
from kr_systems.knowledge_core import Statement

from kr_systems.inner_world.motion import RecordedMotion
from kr_systems.inner_world.scene import (
    BodyInScene,
    ContactBit,
    Role,
    Scene,
    Setting,
    quaternion_of,
)


class Purpose(StrEnum):
    """
    Why a trial was made.
    """

    PLANNED_ACTION = "planned action"
    """
    The robot is about to do this.
    """

    CAREFUL_CHECK = "careful check"
    """
    The same with the friction at the end of its range where things tip most easily.
    """

    COMPARISON = "comparison"
    """
    Somebody wants to know what one change makes of it.
    """


@dataclass(frozen=True, kw_only=True)
class ThingInTrial:
    """
    What became of one loose thing.
    """

    name: str
    """
    Its name in the digital twin.
    """

    touched_by: tuple[str, ...]
    """
    What touched it that did not carry it at the start.
    """

    moved: float
    """
    How far it is from where it was, along the ground, in metres.
    """

    largest_tilt: float
    """
    How far it leaned at most, in radians.
    """

    final_tilt: float
    """
    How far it leans in the end, in radians.
    """

    dropped: float
    """
    How much lower it is in the end, in metres.
    """

    final_pose: tuple[tuple[float, ...], ...]
    """
    Where it is in the end, as a 4x4 matrix in the frame of the world.
    """

    is_in_the_way: bool = False
    """
    Whether the robot or the thing in its hand is already where it stands when the trial
    begins. Then nobody can say what becomes of it, only that there is no room.
    """

    tipped_from: float = 0.45
    """
    From which tilt on it counts as tipped over, in radians.
    """

    fallen_from: float = 0.03
    """
    From which drop on it counts as fallen down, in metres.
    """

    @property
    def was_touched(self) -> bool:
        """
        Whether anything ran into it.
        """
        return bool(self.touched_by)

    @property
    def tipped_over(self) -> bool:
        """
        Whether it lies in the end.
        """
        return self.final_tilt > self.tipped_from

    @property
    def fell_down(self) -> bool:
        """
        Whether it is no longer on what carried it.
        """
        return self.dropped > self.fallen_from

    @property
    def is_harmed(self) -> bool:
        """
        Whether it lies, fell down, or was in the way from the start.
        """
        return self.is_in_the_way or self.tipped_over or self.fell_down


@dataclass(eq=False, kw_only=True)
class PutDownTrial(Statement):
    """
    One trial of putting something down, with all that is needed to repeat it.

    Its result is only as certain as the values that it used, so it stays a hypothesis.
    """

    scene: Scene
    """
    What was copied.
    """

    motion: RecordedMotion
    """
    How the robot moved.
    """

    setting: Setting = field(default_factory=Setting)
    """
    What was different from the likely values.
    """

    purpose: Purpose = Purpose.PLANNED_ACTION
    """
    Why it was made.
    """

    robot: str = ""
    """
    Which robot it was.
    """

    compared_with: str | None = None
    """
    The name of the trial that it differs from in its setting only.
    """

    trial_name: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    """
    What it is called.
    """

    things: list[ThingInTrial] = field(default_factory=list)
    """
    What became of the thing that was put down and of its neighbours.
    """

    is_finished: bool = False
    """
    Whether it ran to its end. Nothing follows from one that did not.
    """

    seconds: float = 0.0
    """
    How long the computer took.
    """

    settling_time: float = 0.8
    """
    For how long things may come to rest after the movement, in seconds.
    """

    @property
    def is_hypothesis(self) -> bool:
        return True

    @property
    def placed(self) -> str:
        """
        The name of the thing that is put down.
        """
        return self.motion.placed_name

    @property
    def harmed(self) -> list[ThingInTrial]:
        """
        Everything that lies or fell down in the end.
        """
        return [each for each in self.things if each.is_harmed]

    @property
    def touched(self) -> list[ThingInTrial]:
        """
        The neighbours that something ran into.
        """
        return [
            each
            for each in self.things
            if each.was_touched and each.name != self.placed
        ]

    @property
    def goes_well(self) -> bool:
        """
        Whether it ran to its end and everything stands.
        """
        return self.is_finished and not self.harmed

    def thing(self, *, name: str) -> ThingInTrial:
        """
        :return: What became of the thing with a name.
        """
        return next(each for each in self.things if each.name == name)

    def run(self) -> None:
        """
        Lets it happen.
        """
        self.things = TrialRun(trial=self).run()
        self.is_finished = True

    @property
    def usual_values(self) -> dict[str, dict[str, object]]:
        """
        The weight and the frictions that it used, with where they are from.
        """
        return {
            each.name: {
                "weight": each.weight,
                "friction_on_surface": each.friction_on_surface,
                "friction_in_hand": each.friction_in_hand,
            }
            for each in self.scene.bodies
            if each.can_move
        }


@dataclass(eq=False, kw_only=True)
class TrialRun:
    """
    The simulation of one trial.
    """

    trial: PutDownTrial
    """
    What is tried.
    """

    model: mujoco.MjModel = field(init=False)
    data: mujoco.MjData = field(init=False)
    """
    The scene in MuJoCo.
    """

    watched: list[BodyInScene] = field(init=False)
    """
    The things that can move by themselves.
    """

    states: list[tuple[float, np.ndarray]] = field(default_factory=list)
    """
    All positions, about 50 times a second, to look at afterwards.
    """

    def __post_init__(self) -> None:
        trial = self.trial
        scene, motion = trial.scene, trial.motion
        self.watched = [
            each
            for each in scene.with_role(Role.PLACED, Role.LOOSE)
            if each.name not in trial.setting.without
        ]
        self.model = scene.build(setting=trial.setting)
        self.data = mujoco.MjData(self.model)
        self._ids = {
            self.model.body(number).name: number for number in range(self.model.nbody)
        }
        present = [
            (number, name)
            for number, name in enumerate(motion.part_names)
            if name in self._ids
        ]
        self._parts = [number for number, _ in present]
        self._qpos = np.array(
            [self.model.joint(name).qposadr[0] for _, name in present], dtype=int
        )
        self._qvel = np.array(
            [self.model.joint(name).dofadr[0] for _, name in present], dtype=int
        )
        self._quaternions = np.array(
            [
                [quaternion_of(rotation=pose[:3, :3]) for pose in moment]
                for moment in motion.part_poses[:, self._parts]
            ]
        )
        # The same turn has two quaternions. Neighbours in time get the closer ones.
        for before, now in zip(self._quaternions, self._quaternions[1:]):
            now[(before * now).sum(axis=1) < 0] *= -1

    def run(self) -> list[ThingInTrial]:
        """
        :return: What became of each thing.
        """
        model, data, motion = self.model, self.data, self.trial.motion
        pace = self.trial.setting.pace
        release = motion.release
        self._move_robot(moment=0.0, pace=pace)
        mujoco.mj_forward(model, data)
        start = {
            each.name: (
                data.xpos[self._ids[each.name]].copy(),
                data.xmat[self._ids[each.name]].reshape(3, 3).copy(),
            )
            for each in self.watched
        }
        tilts = dict.fromkeys(start, 0.0)
        touched: dict[str, set[str]] = {name: set() for name in start}
        in_the_way = self._in_the_way()
        hold = self._hold(start=start)
        carriers = self._carriers()
        end = motion.times[-1] / pace + self.trial.settling_time
        let_go = np.inf if release is None else motion.times[release] / pace
        clears = False
        steps = int(np.ceil(end / model.opt.timestep))
        often = max(1, int(0.02 / model.opt.timestep))
        for step in range(steps):
            moment = min(data.time * pace, motion.times[-1])
            self._move_robot(moment=moment, pace=pace)
            if data.time < let_go:
                hold(moment)
            elif not clears and step % 5 == 0:
                clears = self._hand_is_clear()
            mujoco.mj_step(model, data)
            self._note_contacts(touched=touched, carriers=carriers)
            for name, (_, turned) in start.items():
                tilts[name] = max(tilts[name], self._tilt(name=name, turned=turned))
            if step % often == 0:
                self.states.append((data.time, data.qpos.copy()))
        return [
            self._outcome(
                name=name,
                start=start[name],
                tilt=tilts[name],
                touched_by=touched[name],
                is_in_the_way=name in in_the_way,
            )
            for name in start
        ]

    def _move_robot(self, *, moment: float, pace: float) -> None:
        """
        Puts the robot where it was at a moment, with the speed that it had.
        """
        times, poses = self.trial.motion.times, self.trial.motion.part_poses
        after = int(
            np.clip(np.searchsorted(times, moment, side="right"), 1, len(times) - 1)
        )
        before = after - 1
        span = times[after] - times[before]
        share = np.clip((moment - times[before]) / span, 0.0, 1.0)
        first, second = poses[before, self._parts], poses[after, self._parts]
        turned = (1 - share) * self._quaternions[before] + share * self._quaternions[
            after
        ]
        turned /= np.linalg.norm(turned, axis=1, keepdims=True)
        is_moving = moment < times[-1]
        for number, (qpos, qvel) in enumerate(zip(self._qpos, self._qvel)):
            here, there = first[number, :3, 3], second[number, :3, 3]
            self.data.qpos[qpos : qpos + 3] = (1 - share) * here + share * there
            self.data.qpos[qpos + 3 : qpos + 7] = turned[number]
            self.data.qvel[qvel : qvel + 6] = 0
            if is_moving:
                self.data.qvel[qvel : qvel + 3] = (there - here) / span * pace
                turn = np.zeros(3)
                mujoco.mju_subQuat(
                    turn,
                    self._quaternions[after][number],
                    self._quaternions[before][number],
                )
                self.data.qvel[qvel + 3 : qvel + 6] = turn / span * pace

    def _hold(self, *, start: dict) -> object:
        """
        :return: What keeps the thing in the hand at each moment. The hand is taken to
            hold it firmly, since the grip is worked out elsewhere, but a surface can
            stop it.
        """
        motion = self.trial.motion
        name = motion.placed_name
        if name not in start:
            return lambda moment: None
        joint = self.model.joint(name)
        qpos, qvel = joint.qposadr[0], joint.dofadr[0]
        turned = np.array(
            [quaternion_of(rotation=pose[:3, :3]) for pose in motion.placed_poses]
        )
        stiffness = 0.2 / self.model.opt.timestep

        def hold(moment: float) -> None:
            data = self.data
            wanted = np.array(
                [
                    np.interp(moment, motion.times, motion.placed_poses[:, axis, 3])
                    for axis in range(3)
                ]
            )
            nearest = int(np.argmin(np.abs(motion.times - moment)))
            ahead = np.array(
                [
                    np.interp(
                        moment + 0.02, motion.times, motion.placed_poses[:, axis, 3]
                    )
                    for axis in range(3)
                ]
            )
            data.qvel[qvel : qvel + 3] = (ahead - wanted) / 0.02 + stiffness * (
                wanted - data.qpos[qpos : qpos + 3]
            )
            turn = np.zeros(3)
            mujoco.mju_subQuat(turn, turned[nearest], data.qpos[qpos + 3 : qpos + 7])
            data.qvel[qvel + 3 : qvel + 6] = stiffness * turn

        return hold

    def _in_the_way(self, *, tolerance: float = 0.003) -> set[str]:
        """
        :param tolerance: How deep two shapes may overlap and count as only touching.
        :return: The things that something moving overlaps with at the start.
        """
        loose = {each.name for each in self.trial.scene.with_role(Role.LOOSE)}
        moving = {
            each.name for each in self.trial.scene.with_role(Role.ROBOT, Role.PLACED)
        }
        found = set()
        for contact in self.data.contact:
            names = {
                self.model.body(self.model.geom_bodyid[geom]).name
                for geom in contact.geom
            }
            if contact.dist < -tolerance and names & moving:
                found |= names & loose
        return found

    def _carriers(self) -> dict[str, set[str]]:
        """
        :return: What each thing stands on at the start, which does not count as running
            into it. What is in the hand may touch whatever is fixed.
        """
        fixed = {each.name for each in self.trial.scene.with_role(Role.FIXED)}
        return {
            each.name: fixed
            | {
                other.name
                for other in self.watched
                if other is not each and self._stand_on_each_other(each, other)
            }
            for each in self.watched
        }

    @staticmethod
    def _stand_on_each_other(one: BodyInScene, other: BodyInScene) -> bool:
        """
        :return: Whether one is on top of the other at the start.
        """
        if Role.PLACED in (one.role, other.role):
            return False
        ranges = []
        for each in (one, other):
            corners = (
                np.concatenate(each.parts) @ each.pose[:3, :3].T + each.pose[:3, 3]
            )
            ranges.append((corners.min(axis=0), corners.max(axis=0)))
        (low, high), (other_low, other_high) = ranges
        overlaps = (low[:2] < other_high[:2]).all() and (high[:2] > other_low[:2]).all()
        meets = min(abs(low[2] - other_high[2]), abs(high[2] - other_low[2])) < 0.005
        return bool(overlaps and meets)

    def _hand_is_clear(self) -> bool:
        """
        From the moment on at which the open fingers no longer touch the thing, they can
        run into it like into anything else.

        :return: Whether that is so now.
        """
        placed = self._ids.get(self.trial.placed)
        if placed is None:
            return True
        own = np.flatnonzero(self.model.geom_bodyid == placed)
        others = np.flatnonzero(self.model.geom_contype == ContactBit.ROBOT)
        for one in own:
            for other in others:
                if (
                    mujoco.mj_geomDistance(
                        self.model, self.data, one, other, 0.01, None
                    )
                    <= 0
                ):
                    return False
        self.model.geom_conaffinity[own] |= int(ContactBit.ROBOT)
        return True

    def _note_contacts(
        self, *, touched: dict[str, set[str]], carriers: dict[str, set[str]]
    ) -> None:
        """
        Writes down what touches what now.
        """
        for contact in self.data.contact:
            if contact.dist > 0:
                continue
            names = [
                self.model.body(self.model.geom_bodyid[geom]).name
                for geom in contact.geom
            ]
            for name, other in (names, names[::-1]):
                if name in touched and other not in carriers[name]:
                    touched[name].add(other)

    def _tilt(self, *, name: str, turned: np.ndarray) -> float:
        """
        :return: How far a thing leans away from how it stood, in radians.
        """
        now = self.data.xmat[self._ids[name]].reshape(3, 3)
        upwards = now @ turned.T @ np.array([0.0, 0.0, 1.0])
        return float(np.arccos(np.clip(upwards[2], -1.0, 1.0)))

    def _outcome(
        self,
        *,
        name: str,
        start: tuple[np.ndarray, np.ndarray],
        tilt: float,
        touched_by: set[str],
        is_in_the_way: bool,
    ) -> ThingInTrial:
        """
        :return: What became of a thing. For the one from the hand, the goal counts as
            its start.
        """
        position, turned = start
        if name == self.trial.placed and self.trial.motion.release is not None:
            position = self.trial.motion.placed_poses[-1, :3, 3]
        number = self._ids[name]
        now, pose = self.data.xpos[number], np.eye(4)
        pose[:3, :3], pose[:3, 3] = self.data.xmat[number].reshape(3, 3), now
        return ThingInTrial(
            name=name,
            touched_by=tuple(sorted(touched_by)),
            moved=float(np.linalg.norm(now[:2] - position[:2])),
            largest_tilt=tilt,
            final_tilt=self._tilt(name=name, turned=turned),
            dropped=float(position[2] - now[2]),
            final_pose=tuple(map(tuple, pose.tolist())),
            is_in_the_way=is_in_the_way,
        )
