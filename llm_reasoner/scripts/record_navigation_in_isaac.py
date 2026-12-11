"""
Like :mod:`navigate_to_a_thing`, but runs each kinematic candidate inside this
process's Isaac Sim, filmed from above, until a drive works. Run under
Isaac Sim's interpreter with the directory the videos and pictures go to.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np
from physics_simulators.isaac_application import IsaacApplication

IsaacApplication(headless=True).start()

import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, UsdGeom, UsdLux  # noqa: E402
from semantic_digital_twin.adapters.isaac.video_recording import (  # noqa: E402
    IsaacVideoRecorder,
)
from semantic_digital_twin.adapters.isaac.simulation import IsaacSim  # noqa: E402
from semantic_digital_twin.adapters.mujoco_video_recording import (  # noqa: E402
    VideoResolution,
)

from llm_reasoner.inner_world.action_runs import ActionRunner  # noqa: E402
from llm_reasoner.inner_world.isaac_hypothetical_world import (  # noqa: E402
    IsaacHypotheticalWorld,
)
from llm_reasoner.inner_world.isaac_mirror import IsaacMirror  # noqa: E402
from llm_reasoner.inner_world.physics_readiness import PhysicsReadiness  # noqa: E402

specification = importlib.util.spec_from_file_location(
    "navigate_to_a_thing", Path(__file__).with_name("navigate_to_a_thing.py")
)
navigate_to_a_thing = importlib.util.module_from_spec(specification)
sys.modules["navigate_to_a_thing"] = navigate_to_a_thing
specification.loader.exec_module(navigate_to_a_thing)


# %% the cameras
@dataclass(frozen=True, kw_only=True)
class FilmingCamera:
    """
    A camera added to the stage of a hypothetical world to film it.
    """

    label: str
    """
    The camera's name on the stage and in the files it fills.
    """

    eye: tuple[float, float, float]
    """
    Where the camera stands, in metres in the frame of the world.
    """

    target: tuple[float, float, float]
    """
    The point it looks at.
    """

    @property
    def path(self) -> str:
        """
        The camera's path on the stage.
        """
        return f"/filming/{self.label}"

    def add_to_stage(self) -> None:
        """
        Put the camera on the live stage.
        """
        camera = UsdGeom.Camera.Define(omni.usd.get_context().get_stage(), self.path)
        camera.CreateFocalLengthAttr(15)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100))
        UsdGeom.Xformable(camera.GetPrim()).AddTransformOp().Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*self.eye), Gf.Vec3d(*self.target), Gf.Vec3d(0, 0, 1))
            .GetInverse()
        )


def light_the_stage() -> None:
    """
    Light the live stage, which the world brings no lights to.
    """
    stage = omni.usd.get_context().get_stage()
    UsdLux.DomeLight.Define(stage, "/filming/dome").CreateIntensityAttr(1000)
    UsdLux.DistantLight.Define(stage, "/filming/sun").CreateIntensityAttr(2500)


# %% one filmed drive
def filmed_drive(
    *,
    navigation: navigate_to_a_thing.NavigationToAThing,
    mirror: IsaacMirror,
    candidate: navigate_to_a_thing.KinematicCandidate,
    cameras: list[FilmingCamera],
    recordings: Path,
    stage: str,
    lift_needed: float = 0.03,
    place_tolerance: float = 0.03,
    tilt_allowed: float = 10.0,
) -> bool:
    """
    Run the candidate's actions in a new hypothetical world, filmed by the cameras.

    :param stage: What the candidate's files are named after, before its number.
    :param lift_needed: How far, in metres, the thing has to have risen when the
        candidate picks it up.
    :param place_tolerance: How far, in metres, the thing may end from the goal when
        the candidate puts it down.
    :param tilt_allowed: How far, in degrees, the thing may lean when put down.
    :return: Whether every action ran through, nothing else lying free moved further
        than the navigation's limit, a pick-up raised the thing enough and a place
        left it upright at its goal.
    """
    label = f"{stage}_{candidate.sample_number}"
    hypothetical = IsaacHypotheticalWorld.from_mirror(
        mirror=mirror, scene_directory=Path(tempfile.mkdtemp(prefix="filmed_"))
    )
    light_the_stage()
    for camera in cameras:
        camera.add_to_stage()
    simulation = hypothetical.simulation
    simulation.step_simulation(timedelta(seconds=0.5))
    simulation.simulator.frames_to_draw_a_picture = 20
    free_bodies = PhysicsReadiness(world=hypothetical.world).free_objects()
    at_start = {
        body: body.global_pose.position.to_np()[:3].copy() for body in free_bodies
    }
    for camera in cameras:
        picture(
            simulation=simulation,
            camera=camera,
            file=recordings / f"{label}_start_{camera.label}.png",
        )
    simulation.simulator.frames_to_draw_a_picture = 3
    recorder = IsaacVideoRecorder(
        simulation=simulation,
        cameras=[camera.path for camera in cameras],
        frames_per_second=10,
        resolution=VideoResolution(width=800, height=600),
    )
    recorder.start()
    runner = ActionRunner(hypothetical=hypothetical, robot=navigation.robot)
    ran_through = True
    started = time.time()
    upright_at_start = navigation.thing.root.global_pose.to_np()[:3, 2].copy()
    for action in navigation.actions(stance=candidate.stance):
        run = runner.run_action(action=action)
        failure = run.failure_detail
        grasp = run.grasp_outcome
        print(
            f"  {type(action).__name__}: succeeded={run.outcome.succeeded} "
            f"simulated {run.duration:.1f} s"
            + (
                ""
                if grasp is None
                else f" | raised {grasp.raised_by * 100:.1f} cm, "
                f"tilted {np.degrees(grasp.tilted_by):.1f} deg"
            )
            + (
                ""
                if failure is None
                else f" | {failure.failure_type.__name__}: {failure.failure_message[:200]}"
            ),
            flush=True,
        )
        if not run.outcome.succeeded:
            ran_through = False
            break
    for camera_path, video in recorder.stop().items():
        video.write(recordings / f"{label}_{camera_path.rsplit('/', 1)[-1]}.mp4")
    simulation.simulator.frames_to_draw_a_picture = 20
    for camera in cameras:
        picture(
            simulation=simulation,
            camera=camera,
            file=recordings / f"{label}_end_{camera.label}.png",
        )
    thing_name = navigation.thing.root.name.name
    moved = {
        body.name.name: round(
            float(np.linalg.norm(body.global_pose.position.to_np()[:3] - position)), 3
        )
        for body, position in at_start.items()
    }
    pushed = {
        name: distance
        for name, distance in moved.items()
        if distance > navigation.moved_limit and name != thing_name
    }
    risen = {
        body.name.name: float(body.global_pose.position.to_np()[2] - position[2])
        for body, position in at_start.items()
    }.get(thing_name, 0.0)
    base = hypothetical.world.rebind_world_entities(navigation.robot).root.global_pose
    thing_pose = hypothetical.world.rebind_world_entities(
        navigation.thing
    ).root.global_pose.to_np()
    tilt = float(
        np.degrees(np.arccos(np.clip(thing_pose[:3, 2] @ upright_at_start, -1.0, 1.0)))
    )
    picks_up = any(
        isinstance(action, navigate_to_a_thing.MoveAndPickUpAction)
        for action in candidate.stance.then
    )
    goals = [
        action.place.goal_pose.to_np()[:3, 3]
        for action in candidate.stance.then
        if isinstance(action, navigate_to_a_thing.MoveAndPlaceAction)
    ]
    off_goal = [float(np.linalg.norm(thing_pose[:3, 3] - goal)) for goal in goals]
    print(
        f"  base ended at x={float(base.x):.2f} y={float(base.y):.2f}, "
        f"{thing_name} rose {risen * 100:.1f} cm, ended "
        + "".join(f"{distance * 100:.1f} cm from its goal, " for distance in off_goal)
        + f"leaning {tilt:.1f} deg, pushed {pushed}, {time.time() - started:.0f} s",
        flush=True,
    )
    hypothetical.stop()
    return (
        ran_through
        and not pushed
        and (not picks_up or risen >= lift_needed)
        and all(distance <= place_tolerance for distance in off_goal)
        and (not goals or tilt <= tilt_allowed)
    )


def picture(*, simulation: IsaacSim, camera: FilmingCamera, file: Path) -> None:
    """
    Save what the camera sees now.
    """
    Image.fromarray(
        np.asarray(
            simulation.simulator.capture_rgb(
                camera_path=camera.path, height=600, width=800
            )
        )[:, :, :3]
    ).save(file)


# %% running it
def record(
    *,
    thing_handle: str,
    arm_handle: str,
    candidates_wanted: int,
    picks_up: bool,
    surface_handle: str | None,
    recordings: Path,
) -> None:
    """
    Find the kinematic candidates and film each in turn until one works; with a
    surface, then do the same for putting the thing down there after that pick-up.
    """
    recordings.mkdir(parents=True, exist_ok=True)
    navigation = navigate_to_a_thing.navigation_in_the_apartment(
        thing_handle=thing_handle,
        arm_handle=arm_handle,
        candidates_wanted=candidates_wanted,
        picks_up=picks_up,
        surface_handle=surface_handle,
    )
    candidates = navigation.find_kinematic_candidates(stances=navigation.stances())
    target = navigation.thing.root.global_pose.position.to_np()[:3]
    if navigation.surface is not None:
        target = navigation.surface.root.global_pose.position.to_np()[:3]
    start = navigation.robot.root.global_pose.position.to_np()[:3]
    middle = (start + target) / 2
    span = max(float(np.linalg.norm(target[:2] - start[:2])), 2.0)
    cameras = [
        FilmingCamera(
            label="above",
            eye=(
                float(middle[0]) - 0.2 * span,
                float(middle[1]) - 0.6 * span,
                1.2 + 1.1 * span,
            ),
            target=(float(middle[0]), float(middle[1]), 0.3),
        ),
    ]
    close_ups = [navigation.thing.root.global_pose.position.to_np()[:3]]
    if navigation.surface is not None:
        close_ups.append(target + np.array([0.0, 0.0, 0.75]))
    if navigation.picks_up:
        cameras.extend(
            FilmingCamera(
                label=f"close_{number}",
                eye=(float(at[0]) - 0.6, float(at[1]) - 0.9, float(at[2]) + 1.0),
                target=(float(at[0]), float(at[1]), float(at[2])),
            )
            for number, at in enumerate(close_ups, start=1)
        )
    mirror = IsaacMirror(
        believed_world=navigation.belief_state.world,
        scene_directory=Path(tempfile.mkdtemp(prefix="filmed_mirror_")),
    )
    chosen = first_working(
        navigation=navigation,
        mirror=mirror,
        candidates=candidates,
        cameras=cameras,
        recordings=recordings,
        stage="reach",
    )
    if navigation.surface is not None and chosen is not None:
        started = time.time()
        places = navigation.find_kinematic_candidates(
            stances=navigation.placing_stances(pick_up=chosen.stance)
        )
        print(
            f"kinematic places: {len(places)} passed in {time.time() - started:.0f} s",
            flush=True,
        )
        first_working(
            navigation=navigation,
            mirror=mirror,
            candidates=places,
            cameras=cameras,
            recordings=recordings,
            stage="place",
        )
    mirror.stop()


def first_working(
    *,
    navigation: navigate_to_a_thing.NavigationToAThing,
    mirror: IsaacMirror,
    candidates: list[navigate_to_a_thing.KinematicCandidate],
    cameras: list[FilmingCamera],
    recordings: Path,
    stage: str,
) -> navigate_to_a_thing.KinematicCandidate | None:
    """
    :return: The first of the candidates whose filmed run worked, if any did.
    """
    for candidate in candidates:
        print(f"isaac {stage} {navigation.line(candidate=candidate)}", flush=True)
        if filmed_drive(
            navigation=navigation,
            mirror=mirror,
            candidate=candidate,
            cameras=cameras,
            recordings=recordings,
            stage=stage,
        ):
            print(f"chosen {stage}: {navigation.line(candidate=candidate)}", flush=True)
            return candidate
    print(f"chosen {stage}: none", flush=True)
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("--thing", default="Plate#1")
    parser.add_argument("--arm", default="PR2LeftArm#1")
    parser.add_argument("--candidates", type=int, default=5)
    parser.add_argument("--pick-up", action="store_true")
    parser.add_argument("--place-on", default=None)
    arguments = parser.parse_args()
    record(
        thing_handle=arguments.thing,
        arm_handle=arguments.arm,
        candidates_wanted=arguments.candidates,
        picks_up=arguments.pick_up,
        surface_handle=arguments.place_on,
        recordings=arguments.recordings,
    )
