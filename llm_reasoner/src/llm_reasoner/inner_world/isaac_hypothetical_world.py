"""
A hypothetical world under Isaac Sim's PhysX: a copy of a mirror's world and scene, in
which time passes.

It can be imported only once Isaac Sim runs, which
:meth:`physics_simulators.isaac_application.IsaacApplication.start` sees to.
"""

from __future__ import annotations

import shutil
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import carb
from omni.physx.bindings._physx import (
    SETTING_UPDATE_TO_USD,
    SETTING_UPDATE_VELOCITIES_TO_USD,
)
from physics_simulators.isaac_simulator import PhysicsDevice
from semantic_digital_twin.adapters.isaac.simulation import IsaacSim
from semantic_digital_twin.world import World
from typing_extensions import Self

from llm_reasoner.inner_world.isaac_liquid import IsaacLiquid
from llm_reasoner.inner_world.isaac_mirror import IsaacMirror
from llm_reasoner.inner_world.liquid import LiquidFilling


# %% names
class HypotheticalSceneFile(StrEnum):
    """
    How the file of a hypothetical world's scene is named.
    """

    NAME = "hypothetical_world.usdc"
    """
    The name of the file, a USD scene in its binary form.
    """


# %% the hypothetical world
@dataclass(kw_only=True)
class IsaacHypotheticalWorld:
    """
    A world that starts as a mirror has the believed world and in which time passes
    under Isaac Sim's PhysX. What happens in it reaches neither the mirror nor the
    believed world, and what changes there later does not reach it.
    """

    world: World
    """
    The world simulated: a copy of the mirror's, which Isaac Sim's physics is read back
    into after each step. Each entity has the id of the one it was copied from.
    """

    simulation: IsaacSim
    """
    What steps the world forward, already started and at rest.
    """

    scene_file: Path
    """
    The file of the scene Isaac Sim loaded, a copy of the mirror's.
    """

    liquid: IsaacLiquid | None = None
    """
    The liquid the world was spawned with; ``None`` if it holds none.
    """

    @classmethod
    def from_mirror(
        cls,
        *,
        mirror: IsaacMirror,
        scene_directory: Path,
        step_size: float = 1 / 200,
        filling: LiquidFilling | None = None,
    ) -> Self:
        """
        :param mirror: The mirror of the believed world.
        :param scene_directory: The directory the hypothetical world keeps its copy of
            the mirror's scene in.
        :param step_size: How many seconds one physics step simulates.
        :param filling: A container of the mirror's world to fill with a liquid first.
        :return: A hypothetical world as the mirror is now, loaded in Isaac Sim with
            every joint and object where the mirror has it, headless.
        """
        return cls.from_scene(
            scene_file=mirror.scene_file,
            world=deepcopy(mirror.world),
            scene_directory=scene_directory,
            step_size=step_size,
            filling=filling,
        )

    @classmethod
    def from_scene(
        cls,
        *,
        scene_file: Path,
        world: World,
        scene_directory: Path,
        step_size: float = 1 / 200,
        filling: LiquidFilling | None = None,
    ) -> Self:
        """
        :param scene_file: The file of a scene written from a world.
        :param world: That world or one with the same entities, which the hypothetical
            world takes as its own.
        :param scene_directory: The directory the hypothetical world keeps its copy of
            the scene in.
        :param step_size: How many seconds one physics step simulates without a
            liquid; with one, the liquid's :attr:`~llm_reasoner.inner_world.liquid.Liquid.step_size`.
        :param filling: A container of the world to fill with a liquid first.
        :return: A hypothetical world of the scene, loaded in Isaac Sim with every
            joint and object where the world has it, headless. Without a liquid,
            PhysX writes none of its results back to the stage, which stays as it
            was loaded.
        """
        own_scene_file = scene_directory / HypotheticalSceneFile.NAME
        shutil.copyfile(scene_file, own_scene_file)
        liquid = None if filling is None else IsaacLiquid(world=world, filling=filling)
        if liquid is None:
            settings = carb.settings.get_settings()
            settings.set(SETTING_UPDATE_TO_USD, False)
            settings.set(SETTING_UPDATE_VELOCITIES_TO_USD, False)
        else:
            liquid.write_to_scene(scene_file=own_scene_file)
        simulation = IsaacSim(
            world=world,
            headless=True,
            step_size=step_size if filling is None else filling.liquid.step_size,
            written_stage=own_scene_file,
            device=PhysicsDevice.CPU if liquid is None else PhysicsDevice.CUDA,
        )
        simulation.start_stepped_simulation()
        if liquid is not None:
            liquid.start_reading_particles_back()
        return cls(
            world=world, simulation=simulation, scene_file=own_scene_file, liquid=liquid
        )

    def stop(self) -> None:
        """
        Simulate the world no longer, and remove its scene.
        """
        self.simulation.stop_simulation()
        self.scene_file.unlink()
