"""
Where an action is tried before the robot does it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

import numpy as np
import trimesh
from kr_systems import InUse, KnowledgeSystem
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Any

from kr_systems.world.inner_world.facts import Facts
from kr_systems.world.inner_world.motion import RecordedMotion
from kr_systems.world.inner_world.scene import BodyInScene, Role, Scene, Setting
from kr_systems.world.inner_world.selecting import Selection, Way, is_loose, mesh_in_world
from kr_systems.world.inner_world.store import TrialStore
from kr_systems.world.inner_world.trial import PutDownTrial, Purpose, ThingInTrial


@dataclass(frozen=True, kw_only=True)
class Verdict:
    """
    What the trials of one planned action say.
    """

    trials: tuple[PutDownTrial, ...]
    """
    The trials, the one with the likely values first.
    """

    was_known: bool = False
    """
    Whether it was found among earlier trials and nothing had to be run.
    """

    @property
    def goes_well(self) -> bool:
        """
        Whether everything stands in each of them.
        """
        return all(each.goes_well for each in self.trials)

    @property
    def goes_well_as_likely(self) -> bool:
        """
        The same with the likely values alone.
        """
        return self.trials[0].goes_well

    @property
    def harmed(self) -> list[ThingInTrial]:
        """
        Everything that lies or fell down in one of them.
        """
        return [thing for each in self.trials for thing in each.harmed]

    @property
    def worth_measuring(self) -> list[str]:
        """
        The things whose friction decides whether it goes well.
        """
        if self.goes_well or not self.goes_well_as_likely:
            return []
        return sorted({each.name for each in self.harmed})


@dataclass(eq=False, kw_only=True)
class InnerWorld(KnowledgeSystem):
    """
    Copies the few things that an action needs into MuJoCo, and lets its end happen
    there::

        inner_world = InnerWorld(folder=Path("trials"))
        verdict = inner_world.try_put_down(world=world, robot=robot, motion=motion)
        verdict.goes_well

    One trial with the likely weight and friction is enough if nothing is touched.
    Otherwise a second one takes the friction at which things tip most easily.
    """

    folder: Path | None = None
    """
    Where trials are kept. Without one, they are forgotten with this object.
    """

    facts: Facts = field(default_factory=Facts)
    """
    Knows weights and frictions.
    """

    spare_room: float = 0.03
    """
    How far beside the movement things are still copied, in metres.
    """

    most_enlargements: int = 2
    """
    How often a trial is repeated with more things, because something was pushed towards
    what had been left out.
    """

    store: TrialStore = field(init=False)
    """
    The trials so far.
    """

    in_use = InUse(lambda: InnerWorld())

    def __post_init__(self) -> None:
        self.store = TrialStore(folder=self.folder)

    @property
    def trials(self) -> list[PutDownTrial]:
        """
        Every trial so far, also from earlier runs, as the domain of a variable.
        """
        return self.store.trials

    @property
    def stored(self) -> list[Any]:
        """
        The trials and what became of each thing in them.
        """
        return [*self.trials, *(thing for each in self.trials for thing in each.things)]

    # %% a planned action

    def try_put_down(
        self,
        *,
        world: World,
        robot: AbstractRobot,
        motion: RecordedMotion,
        setting: Setting | None = None,
    ) -> Verdict:
        """
        :param world: The digital twin as it is before the action. It is only read.
        :param robot: The robot in it.
        :param motion: How the robot moved when the action was tried without forces.
        :param setting: What is known to be different from the likely values.
        :return: What becomes of the things around.
        """
        setting = setting or Setting()
        scene, near = self.copy(world=world, robot=robot, motion=motion)
        first = PutDownTrial(
            scene=scene, motion=near, setting=setting, robot=type(robot).__name__
        )
        known = self.store.same_or_safer(trial=first)
        if known is not None:
            careful = self.store.careful_check_of(trial=known)
            trials = (known,) if careful is None else (known, careful)
            return Verdict(trials=trials, was_known=True)
        first = self._run_with_room(
            world=world, robot=robot, motion=motion, trial=first
        )
        if not self._needs_careful_check(trial=first):
            return Verdict(trials=(first,))
        careful = self.repeat(
            trial=first,
            setting=replace(setting, friction_share=1.0),
            purpose=Purpose.CAREFUL_CHECK,
        )
        return Verdict(trials=(first, careful))

    def repeat(
        self,
        *,
        trial: PutDownTrial,
        setting: Setting,
        purpose: Purpose = Purpose.COMPARISON,
    ) -> PutDownTrial:
        """
        :param trial: A trial, which may be from an earlier run.
        :param setting: What is different now.
        :return: The same trial with that change, already run.
        """
        again = PutDownTrial(
            scene=trial.scene,
            motion=trial.motion,
            setting=setting,
            robot=trial.robot,
            purpose=purpose,
            compared_with=trial.trial_name,
        )
        return self._run(trial=again)

    @staticmethod
    def _needs_careful_check(*, trial: PutDownTrial) -> bool:
        """
        :return: Whether something was touched and stayed upright, although its friction
            is only an estimate.
        """
        if not trial.goes_well or trial.setting.friction_share is not None:
            return False
        return any(
            trial.scene.named(name=each.name).friction_on_surface.is_hypothesis
            and each.name not in trial.setting.frictions
            for each in trial.touched
        )

    # %% the copy

    def copy(
        self,
        *,
        world: World,
        robot: AbstractRobot,
        motion: RecordedMotion,
        also: tuple[str, ...] = (),
    ) -> tuple[Scene, RecordedMotion]:
        """
        :param also: The names of further bodies that are needed.
        :return: The things that the end of the action needs, and that end.
        """
        bodies = {
            str(each.name.name): each
            for each in robot.bodies
            if str(each.name.name) in motion.part_names
        }
        placed = world.get_body_by_name(name=motion.placed_name)
        bodies[motion.placed_name] = placed
        shapes = {name: each.combined_mesh for name, each in bodies.items()}
        selection = Selection(world=world, moving_names=frozenset(shapes))
        loose = trimesh.collision.CollisionManager()
        for each in selection.candidates:
            if is_loose(body=each):
                loose.add_object(str(each.name.name), mesh_in_world(body=each))
        near = motion.from_last_approach(
            is_clear=partial(_is_clear, motion=motion, shapes=shapes, loose=loose)
        )
        way = Way(motion=near, shapes=shapes, spare_room=self.spare_room)
        needed = selection.needed(way=way)
        further = [each for each in selection.candidates if str(each.name.name) in also]
        needed = selection.with_what_belongs(bodies=[*needed, *further])
        copied = [
            BodyInScene.from_body(
                body=each,
                role=Role.LOOSE if is_loose(body=each) else Role.FIXED,
                facts=self.facts,
            )
            for each in needed
        ]
        copied.append(
            replace(
                BodyInScene.from_body(body=placed, role=Role.PLACED, facts=self.facts),
                pose=near.placed_poses[0],
            )
        )
        copied += self._parts_of_robot(bodies=bodies, near=near, needed=needed)
        return Scene(bodies=tuple(copied)), near

    def _parts_of_robot(
        self, *, bodies: dict[str, Body], near: RecordedMotion, needed: list[Body]
    ) -> list[BodyInScene]:
        """
        :return: The parts of the robot that come near something loose, and the one that
            holds the thing.
        """
        loose = [mesh_in_world(body=each) for each in needed if is_loose(body=each)]
        holders = {near.part_names[each] for each in near.holders if each >= 0}
        chosen = []
        for number, name in enumerate(near.part_names):
            alone = replace(
                near,
                part_names=(name,),
                part_poses=near.part_poses[:, [number]],
            )
            way = Way(
                motion=alone,
                shapes={name: bodies[name].combined_mesh},
                spare_room=2 * self.spare_room,
            )
            if name in holders or any(way.reaches(mesh=each) for each in loose):
                made = BodyInScene.from_body(
                    body=bodies[name], role=Role.ROBOT, facts=self.facts
                )
                chosen.append(replace(made, pose=near.part_poses[0, number]))
        return chosen

    # %% running

    def _run(self, *, trial: PutDownTrial) -> PutDownTrial:
        """
        :return: The trial, run and kept. One that breaks off is kept as unfinished.
        """
        begin = time.perf_counter()
        try:
            trial.run()
        finally:
            trial.seconds = time.perf_counter() - begin
            self.store.keep(trial=trial)
        return trial

    def _run_with_room(
        self,
        *,
        world: World,
        robot: AbstractRobot,
        motion: RecordedMotion,
        trial: PutDownTrial,
    ) -> PutDownTrial:
        """
        :return: The trial, repeated with more things for as long as something is pushed
            against what had been left out.
        """
        for _ in range(self.most_enlargements):
            trial = self._run(trial=trial)
            missing = self._left_out(world=world, robot=robot, trial=trial)
            if not missing:
                return trial
            present = tuple(each.name for each in trial.scene.bodies)
            scene, near = self.copy(
                world=world, robot=robot, motion=motion, also=(*present, *missing)
            )
            trial = replace_scene(trial=trial, scene=scene, motion=near)
        return self._run(trial=trial)

    def _left_out(
        self, *, world: World, robot: AbstractRobot, trial: PutDownTrial
    ) -> tuple[str, ...]:
        """
        :return: The names of what stands where a thing ended up, and was not copied.
        """
        present = {each.name for each in trial.scene.bodies}
        own = {str(each.name.name) for each in robot.bodies}
        rest = Selection(world=world, moving_names=frozenset(present | own))
        found = []
        for thing in trial.things:
            if thing.moved < self.spare_room and not thing.is_harmed:
                continue
            body = trial.scene.named(name=thing.name)
            poses = np.array([body.pose, np.array(thing.final_pose)])
            shape = trimesh.convex.convex_hull(np.concatenate(body.parts))
            passed = Way(
                motion=RecordedMotion(
                    part_names=(),
                    placed_name=thing.name,
                    times=np.array([0.0, 1.0]),
                    part_poses=np.zeros((2, 0, 4, 4)),
                    placed_poses=poses,
                    holders=np.array([-1, -1]),
                ),
                shapes={thing.name: shape},
                spare_room=self.spare_room,
            )
            found += [str(each.name.name) for each in rest.needed(way=passed)]
        return tuple(dict.fromkeys(found))


def replace_scene(
    *, trial: PutDownTrial, scene: Scene, motion: RecordedMotion
) -> PutDownTrial:
    """
    :return: A new trial that differs only in what was copied.
    """
    return PutDownTrial(
        scene=scene,
        motion=motion,
        setting=trial.setting,
        robot=trial.robot,
        purpose=trial.purpose,
    )


def _is_clear(
    moment: int,
    *,
    motion: RecordedMotion,
    shapes: dict[str, trimesh.Trimesh],
    loose: trimesh.collision.CollisionManager,
) -> bool:
    """
    :return: Whether neither the robot nor what it holds overlaps with something loose.
    """
    poses = dict(zip(motion.part_names, motion.part_poses[moment]))
    poses[motion.placed_name] = motion.placed_poses[moment]
    return not any(
        loose.in_collision_single(shape, transform=poses[name])
        for name, shape in shapes.items()
    )
