"""
Tests for stepping a USD stage under Isaac Sim's PhysX through
:class:`physics_simulators.isaac_simulator.IsaacSimulator`.

They need Isaac Sim, which starts once, headless, before its modules can be imported,
and are skipped where it is not installed.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("isaacsim")

from physics_simulators.isaac_application import IsaacApplication

IsaacApplication(headless=True).start()

import omni.usd
from physics_simulators.base_simulator import SimulatorRenderer, SimulatorState
from physics_simulators.exceptions import (
    ActuatorWithoutJointError,
    BodyNotTrackedError,
    JointNotOnStageError,
    SteppedOnAnotherThreadError,
)
from physics_simulators.isaac_simulator import (
    BodyPose,
    IsaacRenderer,
    IsaacSimulator,
    PhysicsDevice,
    WrittenToStage,
)
from pxr import Sdf, Usd, UsdGeom, UsdPhysics
from typing_extensions import Any, Callable, Iterator

# %% the stage


class StagePrim(StrEnum):
    """
    The prims of the stage the tests step, by what they are.
    """

    FILE = str(Path(__file__).parent / "resources" / "hinge_and_free_box.usda")
    """
    The stage's file.
    """

    PHYSICS_SCENE = "/World/physicsScene"
    """
    The physics scene, which states gravity.
    """

    HINGE = "/World/joints/hinge"
    """
    A hinge of a fixed-base articulation, about the vertical, driven towards a target.
    """

    BOX = "/World/box"
    """
    A box free to fall.
    """

    CAMERA = "/World/camera"
    """
    A camera looking at the box from a metre away.
    """


@pytest.fixture
def step_size() -> float:
    """
    :return: The simulated time, in seconds, each step of the tests' simulators advances.
    """
    return 1.0 / 200.0


def simulator_of(step_size: float, headless: bool = True) -> IsaacSimulator:
    """
    :return: A simulator of the stage, not started.
    """
    return IsaacSimulator(
        file_path=StagePrim.FILE, _headless=headless, _step_size=step_size
    )


@pytest.fixture
def gravity() -> float:
    """
    :return: The acceleration, in metres per square second, the stage's physics scene
        pulls bodies down with, read before a simulator has the stage open.
    """
    stage = Usd.Stage.Open(StagePrim.FILE.value)
    scene = UsdPhysics.Scene(stage.GetPrimAtPath(StagePrim.PHYSICS_SCENE.value))
    return scene.GetGravityMagnitudeAttr().Get()


@pytest.fixture
def simulator(step_size):
    """
    :return: A headless simulator of the stage, started stepped, stopped afterwards.
    """
    simulator = simulator_of(step_size)
    simulator.start(simulate_in_thread=False, render_in_thread=False)
    yield simulator
    simulator.stop()


def step_for(simulator: IsaacSimulator, seconds: float) -> None:
    """
    Step the simulator through the simulated time.
    """
    for _ in range(round(seconds / simulator.step_size)):
        simulator.step()


# %% starting


def test_a_start_that_would_step_on_another_thread_is_refused(step_size):
    with pytest.raises(SteppedOnAnotherThreadError):
        simulator_of(step_size).start()


def test_a_headless_simulator_draws_nothing(simulator):
    assert type(simulator.renderer) is SimulatorRenderer


def test_a_simulator_with_a_window_draws_it_through_isaac_sim(step_size):
    simulator = simulator_of(step_size, headless=False)
    simulator.start(simulate_in_thread=False, render_in_thread=False)
    try:
        renderer = simulator.renderer
        simulator.render()
    finally:
        simulator.stop()
    assert isinstance(renderer, IsaacRenderer)


# %% stepping


def test_each_step_advances_the_simulated_time_by_the_step_size(simulator):
    for _ in range(10):
        simulator.step()
    assert simulator.current_simulation_time == pytest.approx(10 * simulator.step_size)


def test_a_joint_driven_towards_a_target_gets_there(simulator):
    target = 0.5
    simulator.set_joint_position_targets(targets={StagePrim.HINGE: target})
    step_for(simulator, 2.0)
    position = simulator.joint_positions(paths=[StagePrim.HINGE])[StagePrim.HINGE]
    assert position == pytest.approx(target, abs=0.01)


def test_a_joint_put_somewhere_is_there_at_once(simulator):
    simulator.set_joint_positions(positions={StagePrim.HINGE: 0.3})
    position = simulator.joint_positions(paths=[StagePrim.HINGE])[StagePrim.HINGE]
    assert position == pytest.approx(0.3, abs=1e-4)


def test_a_free_body_falls_as_gravity_pulls_it(gravity, simulator):
    simulator.track_bodies(paths=[StagePrim.BOX])
    height = simulator.body_poses()[StagePrim.BOX].position[2]
    seconds = 0.5
    step_for(simulator, seconds)
    fallen = height - simulator.body_poses()[StagePrim.BOX].position[2]
    assert fallen == pytest.approx(gravity * seconds**2 / 2, abs=0.02)


# %% what the simulator refuses


def test_putting_a_joint_the_stage_does_not_have_is_refused(
    simulator: IsaacSimulator,
) -> None:
    with pytest.raises(JointNotOnStageError):
        simulator.set_joint_positions(positions={"/World/joints/no_such_joint": 0.3})


def test_putting_a_body_that_is_not_tracked_is_refused(
    simulator: IsaacSimulator,
) -> None:
    pose = BodyPose(
        position=np.array([2.0, 0.0, 1.5]), orientation=np.array([1.0, 0.0, 0.0, 0.0])
    )
    with pytest.raises(BodyNotTrackedError):
        simulator.set_body_poses(poses={StagePrim.BOX: pose})


def test_the_length_of_an_actuator_whose_joint_was_not_named_is_refused(
    simulator: IsaacSimulator,
) -> None:
    with pytest.raises(ActuatorWithoutJointError):
        simulator.get_actuators_lengths(["no_such_actuator"])


# %% what the stage shows


class ParticleStagePrim(StrEnum):
    """
    The prims of the stage whose particles the tests step, by what they are.
    """

    FILE = str(Path(__file__).parent / "resources" / "falling_particles_and_box.usda")
    """
    The stage's file.
    """

    BOX = "/World/box"
    """
    A box free to fall.
    """

    PARTICLES = "/World/particles"
    """
    Fluid particles free to fall, beside the box.
    """


@pytest.fixture
def start_simulator(step_size: float) -> Iterator[Callable[..., IsaacSimulator]]:
    """
    :return: Starts a headless simulator of a stage stepped, with the settings given;
        every simulator still running is stopped afterwards.
    """
    started: list[IsaacSimulator] = []

    def start(file_path: str = StagePrim.FILE, **settings: Any) -> IsaacSimulator:
        simulator = IsaacSimulator(
            file_path=file_path, _headless=True, _step_size=step_size, **settings
        )
        started.append(simulator)
        simulator.start(simulate_in_thread=False, render_in_thread=False)
        return simulator

    yield start
    for simulator in started:
        if simulator.state == SimulatorState.RUNNING:
            simulator.stop()


def stage_as_its_file_has_it(file_path: str) -> Usd.Stage:
    """
    :return: A stage of its own read from the file, which shows nothing a simulator
        wrote to the stage it has open of the same file.
    """
    return Usd.Stage.Open(Sdf.Layer.OpenAsAnonymous(file_path))


def height_on(stage: Usd.Stage, prim_path: str) -> float:
    """
    :return: How high a stage has a prim.
    """
    return float(
        UsdGeom.Xformable(stage.GetPrimAtPath(prim_path))
        .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        .ExtractTranslation()[2]
    )


def shown_height_of(prim_path: str) -> float:
    """
    :return: How high the stage Isaac Sim has open has a prim.
    """
    return height_on(omni.usd.get_context().get_stage(), prim_path)


def particle_heights_on(stage: Usd.Stage) -> np.ndarray:
    """
    :return: How high a stage has each of its particles.
    """
    particles = UsdGeom.Points(stage.GetPrimAtPath(ParticleStagePrim.PARTICLES.value))
    return np.array(particles.GetPointsAttr().Get())[:, 2]


def test_the_stage_shows_the_bodies_where_every_step_leaves_them(
    start_simulator: Callable[..., IsaacSimulator],
) -> None:
    simulator = start_simulator()
    simulator.track_bodies(paths=[StagePrim.BOX])
    step_for(simulator, 0.5)
    assert shown_height_of(StagePrim.BOX) == pytest.approx(
        simulator.body_poses()[StagePrim.BOX].position[2], abs=1e-4
    )


def test_a_stage_nothing_is_written_to_keeps_its_bodies_where_it_was_loaded(
    start_simulator: Callable[..., IsaacSimulator],
) -> None:
    loaded_height = height_on(stage_as_its_file_has_it(StagePrim.FILE), StagePrim.BOX)
    simulator = start_simulator(written_to_stage=WrittenToStage.NOTHING)
    step_for(simulator, 0.5)
    assert shown_height_of(StagePrim.BOX) == loaded_height


def test_bodies_are_written_to_the_stage_when_asked_for(
    start_simulator: Callable[..., IsaacSimulator],
) -> None:
    simulator = start_simulator(written_to_stage=WrittenToStage.NOTHING)
    simulator.track_bodies(paths=[StagePrim.BOX])
    step_for(simulator, 0.5)
    simulator.write_bodies_to_stage()
    assert shown_height_of(StagePrim.BOX) == pytest.approx(
        simulator.body_poses()[StagePrim.BOX].position[2], abs=1e-4
    )


def test_a_simulator_writes_to_its_stage_as_it_is_set_whatever_ran_before(
    start_simulator: Callable[..., IsaacSimulator],
) -> None:
    start_simulator(written_to_stage=WrittenToStage.NOTHING).stop()
    simulator = start_simulator()
    simulator.track_bodies(paths=[StagePrim.BOX])
    step_for(simulator, 0.5)
    assert shown_height_of(StagePrim.BOX) == pytest.approx(
        simulator.body_poses()[StagePrim.BOX].position[2], abs=1e-4
    )


def test_particles_written_to_the_stage_fall_beside_a_falling_body(
    start_simulator: Callable[..., IsaacSimulator],
) -> None:
    simulator = start_simulator(
        file_path=ParticleStagePrim.FILE,
        device=PhysicsDevice.CUDA,
        written_to_stage=WrittenToStage.PARTICLES,
    )
    simulator.track_bodies(paths=[ParticleStagePrim.BOX])
    stage = omni.usd.get_context().get_stage()
    particle_height = particle_heights_on(stage).mean()
    box_height = simulator.body_poses()[ParticleStagePrim.BOX].position[2]
    step_for(simulator, 0.2)
    particles_fell = particle_height - particle_heights_on(stage).mean()
    box_fell = box_height - simulator.body_poses()[ParticleStagePrim.BOX].position[2]
    assert particles_fell == pytest.approx(box_fell, rel=0.15)


def test_a_stage_only_particles_are_written_to_keeps_its_bodies_where_it_was_loaded(
    start_simulator: Callable[..., IsaacSimulator],
) -> None:
    loaded_height = height_on(
        stage_as_its_file_has_it(ParticleStagePrim.FILE), ParticleStagePrim.BOX
    )
    simulator = start_simulator(
        file_path=ParticleStagePrim.FILE,
        device=PhysicsDevice.CUDA,
        written_to_stage=WrittenToStage.PARTICLES,
    )
    step_for(simulator, 0.2)
    assert shown_height_of(ParticleStagePrim.BOX) == loaded_height


def test_a_stage_nothing_is_written_to_keeps_its_particles_where_it_was_loaded(
    start_simulator: Callable[..., IsaacSimulator],
) -> None:
    loaded_heights = particle_heights_on(
        stage_as_its_file_has_it(ParticleStagePrim.FILE)
    )
    simulator = start_simulator(
        file_path=ParticleStagePrim.FILE,
        device=PhysicsDevice.CUDA,
        written_to_stage=WrittenToStage.NOTHING,
    )
    step_for(simulator, 0.2)
    shown_heights = particle_heights_on(omni.usd.get_context().get_stage())
    assert shown_heights == pytest.approx(loaded_heights)


# %% cameras


def test_a_camera_shows_the_stage_at_the_size_asked_for(simulator):
    picture = simulator.capture_rgb(camera_path=StagePrim.CAMERA, height=120, width=160)
    assert picture.shape == (120, 160, 3)
    assert picture.std() > 0


def test_a_cameras_picture_follows_the_physics(simulator):
    before = simulator.capture_rgb(camera_path=StagePrim.CAMERA, height=120, width=160)
    step_for(simulator, 0.5)
    after = simulator.capture_rgb(camera_path=StagePrim.CAMERA, height=120, width=160)
    assert np.abs(after.astype(int) - before.astype(int)).mean() > 1.0


def test_a_picture_of_a_stage_nothing_is_written_to_is_the_one_of_a_stage_written_to(
    start_simulator: Callable[..., IsaacSimulator],
) -> None:
    pictures = []
    for written_to_stage in (WrittenToStage.EVERYTHING, WrittenToStage.NOTHING):
        simulator = start_simulator(written_to_stage=written_to_stage)
        step_for(simulator, 0.5)
        pictures.append(
            simulator.capture_rgb(
                camera_path=StagePrim.CAMERA, height=120, width=160
            ).astype(int)
        )
        simulator.stop()
    written_to, not_written_to = pictures
    assert np.abs(not_written_to - written_to).mean() == pytest.approx(0.0, abs=0.2)
