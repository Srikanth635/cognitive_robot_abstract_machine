"""
A world simulated under Isaac Sim's PhysX, stepped in lockstep with the controller that
drives it.
"""

from __future__ import annotations

import math
import tempfile
from datetime import timedelta
from enum import StrEnum
from pathlib import Path

import numpy as np
import omni.physx
from physics_simulators.base_simulator import BaseSimulator, SimulatorState
from physics_simulators.isaac_simulator import (
    IsaacSimulator,
    PhysicsDevice,
    WrittenToStage,
)
from krrood.patterns.called_positionally import called_positionally
from typing_extensions import Any, ClassVar

from semantic_digital_twin.adapters.isaac.exceptions import DurationNotWholeStepsError
from semantic_digital_twin.adapters.isaac.synchronizer import IsaacSynchronizer
from semantic_digital_twin.adapters.multi_sim import (
    MultiSim,
    MultiSimBuilder,
    MultiSimSynchronizer,
    SimulatorModelNames,
    SteppedSimulation,
)
from semantic_digital_twin.adapters.usd.builder import UsdBuilder
from semantic_digital_twin.exceptions import (
    SimulationAlreadyRunningError,
    SimulationNotStartedError,
)
from semantic_digital_twin.world import World

# %% where the stage is written


class TemporaryStage(StrEnum):
    """
    Where a world's stage is written when no file is given for it.
    """

    DIRECTORY_PREFIX = "isaacsim_"
    """
    The start of the name of the temporary directory the stage is written into.
    """

    FILE_NAME = "scene.usdc"
    """
    The name of the stage's file, in USD's binary format.
    """


# %% the simulation


class IsaacSim(MultiSim, SteppedSimulation):
    """
    A world written as a USD stage and simulated under Isaac Sim's PhysX.
    """

    simulator_class: ClassVar[type[BaseSimulator]] = IsaacSimulator
    """
    The simulator that steps the stage.
    """

    synchronizer_class: ClassVar[type[MultiSimSynchronizer]] = IsaacSynchronizer
    """
    What keeps the world and the stage in step.
    """

    builder_class: ClassVar[type[MultiSimBuilder]] = UsdBuilder
    """
    What writes the world as the stage.
    """

    simulator: IsaacSimulator
    """
    The simulator stepping this world's stage.
    """

    synchronizer: IsaacSynchronizer
    """
    What keeps this world and its stage in step.
    """

    def __init__(
        self,
        world: World,
        headless: bool = True,
        step_size: float = 1.0 / 200.0,
        file_path: Path | None = None,
        written_stage: Path | None = None,
        device: PhysicsDevice = PhysicsDevice.CPU,
        written_to_stage: WrittenToStage = WrittenToStage.EVERYTHING,
        **kwargs: Any,
    ) -> None:
        """
        :param world: The world to simulate.
        :param headless: Whether the simulation runs without a window.
        :param step_size: How much simulated time, in seconds, one physics step advances;
            it divides every duration the simulation is stepped by.
        :param file_path: The file the stage is written to; if not given, a temporary
            one, removed with the simulation.
        :param written_stage: The file of a stage :class:`UsdBuilder` already wrote
            from this world or from one with the same entities; it is loaded as it is,
            and no stage is written.
        :param device: The device PhysX simulates on; particles need
            :attr:`PhysicsDevice.CUDA`.
        :param written_to_stage: What PhysX writes to the stage after every step.
        :param kwargs: Further settings of :class:`IsaacSimulator`.
        """
        self._stage_directory = None
        if written_stage is None:
            self._simulate_stage_written_now(
                world=world,
                file_path=file_path,
                headless=headless,
                step_size=step_size,
                simulator_settings=kwargs,
            )
        else:
            self._simulate_written_stage(
                world=world,
                written_stage=written_stage,
                headless=headless,
                step_size=step_size,
                simulator_settings=kwargs,
            )
        self.simulator.device = device
        self.simulator.written_to_stage = written_to_stage

    def _simulate_stage_written_now(
        self,
        *,
        world: World,
        file_path: Path | None,
        headless: bool,
        step_size: float,
        simulator_settings: dict[str, Any],
    ) -> None:
        """
        Write the world as a stage and set the simulation up on it.

        :param world: The world to simulate.
        :param file_path: The file the stage is written to; if not given, a temporary
            one, removed with the simulation.
        :param headless: Whether the simulation runs without a window.
        :param step_size: How much simulated time, in seconds, one physics step
            advances.
        :param simulator_settings: Settings of :class:`IsaacSimulator`.
        """
        if file_path is None:
            self._stage_directory = tempfile.TemporaryDirectory(
                prefix=TemporaryStage.DIRECTORY_PREFIX
            )
            file_path = Path(self._stage_directory.name) / TemporaryStage.FILE_NAME
        super().__init__(
            world=world,
            headless=headless,
            step_size=step_size,
            file_path=file_path,
            **simulator_settings,
        )

    def _simulate_written_stage(
        self,
        *,
        world: World,
        written_stage: Path,
        headless: bool,
        step_size: float,
        simulator_settings: dict[str, Any],
    ) -> None:
        """
        Set the simulation up on a stage already written, as :class:`MultiSim` sets one
        up on the stage it writes.

        :param world: The world to simulate.
        :param written_stage: The file of the stage written for it.
        :param headless: Whether the simulation runs without a window.
        :param step_size: How much simulated time, in seconds, one physics step
            advances.
        :param simulator_settings: Settings of :class:`IsaacSimulator`.
        """
        self.world = world
        self._scene_directory = None
        self.file_path = Path(written_stage)
        self.simulator = self.simulator_class(
            file_path=str(self.file_path),
            _headless=headless,
            _step_size=step_size,
            config=simulator_settings,
        )
        self.synchronizer = self.synchronizer_class(
            _world=world,
            simulator=self.simulator,
            element_names=SimulatorModelNames(),
        )

    def start_stepped_simulation(self) -> None:
        if self.simulator.state == SimulatorState.RUNNING:
            raise SimulationAlreadyRunningError(self.world.root.name.name)
        self._start_from_world()

    def rewind_to_world(self) -> None:
        """
        Start the running simulation anew from its stage, where the world has
        everything now, as :meth:`start_stepped_simulation` starts it.

        :raises SimulationNotStartedError: If the simulation is not running.
        """
        if self.simulator.state != SimulatorState.RUNNING:
            raise SimulationNotStartedError(self.world.root.name.name)
        self.simulator.stop()
        self._start_from_world()

    def _start_from_world(self) -> None:
        """
        Start the simulator on the stage, put everything where the world has it, and
        command every servo with the set point the world gives it.
        """
        self.simulator.start(simulate_in_thread=False, render_in_thread=False)
        self.synchronizer.connect()
        self.synchronizer.command_actuators_from_world_state()

    @called_positionally
    def step_simulation(self, duration: timedelta) -> None:
        """
        :meth:`SteppedSimulation.step_simulation`, advancing only by whole physics
        steps; the world reads the simulation back once they are done.

        :raises DurationNotWholeStepsError: If the duration is not a whole number of
            physics steps.
        """
        if self.simulator.state != SimulatorState.RUNNING:
            raise SimulationNotStartedError(self.world.root.name.name)
        steps = duration.total_seconds() / self.simulator.step_size
        if not math.isclose(steps, round(steps)):
            raise DurationNotWholeStepsError(
                duration=duration.total_seconds(), step_size=self.simulator.step_size
            )
        for _ in range(round(steps)):
            self.simulator.step()
        self.simulator.render()
        self.synchronizer.read_back()

    def servo_positions(self, *, servo_names: list[str]) -> dict[str, float]:
        return self.synchronizer.servo_positions(servo_names=servo_names)

    def capture_rgb(self, *, camera_path: str, height: int, width: int) -> np.ndarray:
        """
        :param camera_path: The path of a camera's prim on the stage.
        :param height: The picture's height, in pixels.
        :param width: The picture's width, in pixels.
        :return: What the camera sees of the world as the physics has it now, in red,
            green and blue, one byte each.
        """
        omni.physx.get_physx_interface().update_transformations(
            updateToFastCache=False, updateToUsd=True
        )
        return self.simulator.capture_rgb(camera_path, height, width)
