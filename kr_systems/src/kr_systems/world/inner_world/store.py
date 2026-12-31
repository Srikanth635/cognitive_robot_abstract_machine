"""
Keeps trials, and finds one again that answers a new question.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from kr_systems import write_json
from kr_systems.knowledge_systems.physics import Origin

from kr_systems.world.inner_world.facts import LikelyValue
from kr_systems.world.inner_world.motion import RecordedMotion
from kr_systems.world.inner_world.scene import BodyInScene, Role, Scene, Setting
from kr_systems.world.inner_world.trial import PutDownTrial, Purpose, ThingInTrial

# %% whether two trials are the same


@dataclass(frozen=True, kw_only=True)
class Tolerance:
    """
    How much two trials may differ and still count as the same.
    """

    length: float = 0.003
    """
    In metres, for sizes, places and the way of the hand.
    """

    angle: float = 0.05
    """
    In radians.
    """

    pace: float = 0.05
    """
    As a share of the time that the movement takes.
    """

    share: float = 0.02
    """
    As a share, for weight and friction.
    """

    def same_pose(self, *, one: np.ndarray, other: np.ndarray) -> bool:
        """
        :return: Whether two poses are the same.
        """
        if np.linalg.norm(one[:3, 3] - other[:3, 3]) > self.length:
            return False
        turned = (np.trace(one[:3, :3].T @ other[:3, :3]) - 1) / 2
        return bool(np.arccos(np.clip(turned, -1.0, 1.0)) <= self.angle)

    def same_number(self, *, one: float, other: float) -> bool:
        """
        :return: Whether two weights or frictions are the same.
        """
        return abs(one - other) <= self.share * max(abs(one), abs(other))


@dataclass(kw_only=True)
class TrialStore:
    """
    The trials so far, in memory and in a folder with two files for each.
    """

    folder: Path | None = None
    """
    Where they are kept.
    """

    tolerance: Tolerance = field(default_factory=Tolerance)
    """
    When two of them are the same.
    """

    trials: list[PutDownTrial] = field(default_factory=list, init=False)
    """
    All of them, the oldest first.
    """

    def __post_init__(self) -> None:
        if self.folder is None:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        files = sorted(
            self.folder.glob("*.json"), key=lambda each: each.stat().st_mtime
        )
        self.trials = [read_trial(file=each) for each in files]

    def keep(self, *, trial: PutDownTrial) -> None:
        """
        Keeps a trial, whether it was finished or not.
        """
        self.trials.append(trial)
        if self.folder is not None:
            write_trial(trial=trial, folder=self.folder)

    def careful_check_of(self, *, trial: PutDownTrial) -> PutDownTrial | None:
        """
        :return: The careful check that was made after a trial, if there was one.
        """
        checks = (
            each
            for each in reversed(self.trials)
            if each.is_finished
            and each.purpose is Purpose.CAREFUL_CHECK
            and each.compared_with == trial.trial_name
        )
        return next(checks, None)

    def same_or_safer(self, *, trial: PutDownTrial) -> PutDownTrial | None:
        """
        Slower and less friction on the surface never made something fall that stood
        before. A larger distance did, so it does not count as safer.

        :param trial: A trial that has not been run.
        :return: A finished one of the same scene with the same values; or one in which
            nothing was harmed although the robot was faster or the friction higher.
        """
        for each in reversed(self.trials):
            is_answer = each.is_finished and each.purpose is Purpose.PLANNED_ACTION
            if is_answer and self._answers(known=each, asked=trial):
                return each
        return None

    def _answers(self, *, known: PutDownTrial, asked: PutDownTrial) -> bool:
        """
        :return: Whether the outcome of one tells that of the other.
        """
        if known.setting.without != asked.setting.without:
            return False
        if known.robot != asked.robot or not self._same_scene(known=known, asked=asked):
            return False
        frictions = [
            (
                known.setting.friction_of(body=there),
                asked.setting.friction_of(body=here),
            )
            for there, here in self._pairs(known=known, asked=asked)
            if here.can_move
        ]
        same_friction = all(
            self.tolerance.same_number(one=one, other=other) for one, other in frictions
        )
        known_time, asked_time = map(self._duration, (known, asked))
        same_pace = abs(asked_time - known_time) <= self.tolerance.pace * known_time
        if same_friction and same_pace:
            return True
        is_safer = (same_pace or asked_time > known_time) and all(
            other <= one * (1 + self.tolerance.share) for one, other in frictions
        )
        # The careful check that belongs to it covered the old range, not the new one.
        return is_safer and known.goes_well and not known.touched

    @staticmethod
    def _duration(trial: PutDownTrial) -> float:
        """
        :return: How long the movement takes, in seconds.
        """
        return float(trial.motion.times[-1]) / trial.setting.pace

    @staticmethod
    def _pairs(
        *, known: PutDownTrial, asked: PutDownTrial
    ) -> list[tuple[BodyInScene, BodyInScene]]:
        """
        :return: The bodies of both that have the same name.
        """
        there = {each.name: each for each in known.scene.bodies}
        return [
            (there[each.name], each)
            for each in asked.scene.bodies
            if each.name in there
        ]

    def _same_scene(self, *, known: PutDownTrial, asked: PutDownTrial) -> bool:
        """
        :return: Whether the same things stand at the same places, and the hand goes the
            same way.
        """
        names = [
            {each.name for each in trial.scene.bodies if each.role is not Role.ROBOT}
            for trial in (known, asked)
        ]
        if names[0] != names[1] or known.placed != asked.placed:
            return False
        for there, here in self._pairs(known=known, asked=asked):
            if here.role is Role.ROBOT:
                continue
            same = (
                there.role is here.role
                and np.abs(there.size - here.size).max() <= self.tolerance.length
                and (
                    here.role is Role.PLACED
                    or self.tolerance.same_pose(one=there.pose, other=here.pose)
                )
                and (
                    not here.can_move
                    or self.tolerance.same_number(
                        one=known.setting.weight_of(body=there),
                        other=asked.setting.weight_of(body=here),
                    )
                )
            )
            if not same:
                return False
        return self._same_way(known=known.motion, asked=asked.motion)

    def _same_way(
        self, *, known: RecordedMotion, asked: RecordedMotion, looks: int = 20
    ) -> bool:
        """
        :param looks: At how many moments they are compared, spread over each movement.
        :return: Whether all parts take the same way, however long that takes.
        """
        if known.part_names != asked.part_names:
            return False
        rows = [
            np.linspace(0, len(each.times) - 1, looks).round().astype(int)
            for each in (known, asked)
        ]
        ways = [
            np.concatenate(
                [
                    each.part_poses[row, :, :3, 3],
                    each.placed_poses[row, None, :3, 3],
                ],
                axis=1,
            )
            for each, row in zip((known, asked), rows)
        ]
        return bool(
            np.linalg.norm(ways[0] - ways[1], axis=2).max() <= self.tolerance.length
        )


# %% the files


def write_trial(*, trial: PutDownTrial, folder: Path) -> None:
    """
    Writes all numbers that somebody may want to read into a JSON file, and the shapes
    and the movement beside it.
    """
    arrays = {
        "times": trial.motion.times,
        "part_poses": trial.motion.part_poses,
        "placed_poses": trial.motion.placed_poses,
        "holders": trial.motion.holders,
    }
    bodies = []
    for number, body in enumerate(trial.scene.bodies):
        for part, corners in enumerate(body.parts):
            arrays[f"body {number} part {part}"] = corners
        bodies.append(
            {
                "name": body.name,
                "role": body.role,
                "parts": len(body.parts),
                "pose": body.pose.tolist(),
                "is_filled": body.is_filled,
                **{
                    name: None if known is None else asdict(known)
                    for name in ("weight", "friction_on_surface", "friction_in_hand")
                    for known in (getattr(body, name),)
                },
            }
        )
    np.savez_compressed(folder / f"{trial.trial_name}.npz", **arrays)
    write_json(
        folder / f"{trial.trial_name}.json",
        {
            "trial_name": trial.trial_name,
            "units": "SI",
            "robot": trial.robot,
            "placed": trial.placed,
            "purpose": trial.purpose,
            "compared_with": trial.compared_with,
            "is_finished": trial.is_finished,
            "seconds": trial.seconds,
            "settling_time": trial.settling_time,
            "timestep": trial.scene.timestep,
            "setting": asdict(trial.setting),
            "part_names": trial.motion.part_names,
            "bodies": bodies,
            "things": [asdict(each) for each in trial.things],
        },
    )


def read_trial(*, file: Path) -> PutDownTrial:
    """
    :param file: The JSON file of a trial.
    :return: The trial, which can be repeated without the digital twin.
    """
    kept = json.loads(file.read_text(encoding="utf-8"))
    arrays = np.load(file.with_suffix(".npz"))

    def value(said: dict | None) -> LikelyValue | None:
        if said is None:
            return None
        return LikelyValue(**{**said, "origin": Origin(said["origin"])})

    bodies = tuple(
        BodyInScene(
            name=body["name"],
            role=Role(body["role"]),
            parts=tuple(
                arrays[f"body {number} part {part}"] for part in range(body["parts"])
            ),
            pose=np.array(body["pose"]),
            is_filled=body["is_filled"],
            weight=value(body["weight"]),
            friction_on_surface=value(body["friction_on_surface"]),
            friction_in_hand=value(body["friction_in_hand"]),
        )
        for number, body in enumerate(kept["bodies"])
    )
    motion = RecordedMotion(
        part_names=tuple(kept["part_names"]),
        placed_name=kept["placed"],
        **{
            name: arrays[name]
            for name in ("times", "part_poses", "placed_poses", "holders")
        },
    )
    setting = kept["setting"]
    things = [
        ThingInTrial(
            **{
                **each,
                "touched_by": tuple(each["touched_by"]),
                "final_pose": tuple(map(tuple, each["final_pose"])),
            }
        )
        for each in kept["things"]
    ]
    return PutDownTrial(
        scene=Scene(bodies=bodies, timestep=kept["timestep"]),
        motion=motion,
        setting=Setting(**{**setting, "without": tuple(setting["without"])}),
        purpose=Purpose(kept["purpose"]),
        robot=kept["robot"],
        compared_with=kept["compared_with"],
        trial_name=kept["trial_name"],
        things=things,
        is_finished=kept["is_finished"],
        seconds=kept["seconds"],
        settling_time=kept["settling_time"],
    )
