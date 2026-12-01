"""
The mirror of the believed world for Isaac Sim: a copy of the world made ready for
physics and the USD scene written from it, both kept as the believed world is. No time
passes in it.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from semantic_digital_twin.adapters.usd.builder import UsdBuilder
from semantic_digital_twin.callbacks.callback import (
    ModelChangeCallback,
    StateChangeCallback,
)
from semantic_digital_twin.world import World
from typing_extensions import Any

from llm_reasoner.inner_world.physics_readiness import PhysicsReadiness
from llm_reasoner.inner_world.world_correspondence import WorldCorrespondence


# %% names
class MirrorSceneFile(StrEnum):
    """
    How the file of a mirror's scene is named.
    """

    NAME = "believed_world.usdc"
    """
    The name of the file, a USD scene in its binary form.
    """


# %% following the believed world
@dataclass(eq=False, kw_only=True)
class BelievedWorldFollower(ModelChangeCallback, StateChangeCallback):
    """
    Tells a mirror of every change of the believed world.
    """

    mirror: IsaacMirror
    """
    The mirror told.
    """

    def on_model_change(self, **kwargs: Any) -> None:
        self.mirror.follow_model_change()

    def on_state_change(self, **kwargs: Any) -> None:
        self.mirror.follow_state_change()


# %% the copy
@dataclass(kw_only=True)
class MirroredCopy:
    """
    A copy of the believed world, ready for physics and written as a scene, valid as
    long as the structure of the believed world stays as it was when the copy was made.
    """

    correspondence: WorldCorrespondence
    """
    The copy and what of it stands for what of the believed world.
    """

    scene_writer: UsdBuilder
    """
    What wrote the copy as the scene, and puts the scene in the copy's state.
    """

    scene_shows_the_state: bool = True
    """
    Whether the scene is in the state the copy is in now.
    """

    @property
    def world(self) -> World:
        """
        The copy itself.
        """
        return self.correspondence.copied_world

    def follow_believed_state(self) -> bool:
        """
        Put the copy into the state the believed world is in, if it can be.

        :return: Whether it could: ``False`` when something the copy holds in place has
            moved in the believed world, which only a copy made anew follows.
        """
        if not self.correspondence.copy_can_follow_state():
            return False
        self.correspondence.put_copy_in_believed_state()
        self.scene_shows_the_state = False
        return True

    def bring_scene_up_to_date(self) -> None:
        """
        Put the scene in the state the copy is in, unless it is.
        """
        if self.scene_shows_the_state:
            return
        self.scene_writer.put_stage_in_world_state()
        self.scene_shows_the_state = True


# %% the mirror
@dataclass(kw_only=True)
class IsaacMirror:
    """
    The believed world as Isaac Sim needs it: a copy made ready for physics and the USD
    scene written from it, both kept as the believed world is.

    Nothing is simulated in the mirror, and nothing done to it changes the believed
    world.
    """

    believed_world: World
    """
    The world mirrored, which is left as it is.
    """

    scene_directory: Path
    """
    The directory the scene is written into, with the images its meshes are painted
    with beside it.
    """

    _copy: MirroredCopy | None = field(init=False, default=None, repr=False)
    """
    The copy of the believed world; ``None`` when it has to be made when the mirror is
    next looked at.
    """

    _follower: BelievedWorldFollower = field(init=False, repr=False)
    """
    Tells the mirror what changes in the believed world.
    """

    def __post_init__(self) -> None:
        """
        Start following the believed world.
        """
        self._follower = BelievedWorldFollower(_world=self.believed_world, mirror=self)

    @property
    def world(self) -> World:
        """
        The copy of the believed world, ready for physics and as the believed world is
        now, below the root body a scene needs. Each entity of the believed world has
        one of the same id in it.
        """
        return self._current_copy().world

    @property
    def scene_file(self) -> Path:
        """
        The file of the scene Isaac Sim loads, showing the believed world as it is now.
        """
        self._current_copy().bring_scene_up_to_date()
        return self.scene_directory / MirrorSceneFile.NAME

    def follow_model_change(self) -> None:
        """
        Have the copy made anew when the mirror is next looked at.
        """
        self._copy = None

    def follow_state_change(self) -> None:
        """
        Put the copy into the state the believed world is in; where the copy holds in
        place what moved there, have it made anew instead.
        """
        if self._copy is not None and not self._copy.follow_believed_state():
            self.follow_model_change()

    def stop(self) -> None:
        """
        Leave the mirror as the believed world is now, whatever changes there from now
        on.
        """
        self._current_copy()
        self._follower.stop()

    def _current_copy(self) -> MirroredCopy:
        """
        :return: The copy of the believed world, made, readied and written as the scene
            when there is none; the scene's writer puts the root body a scene needs on
            top of it.
        """
        if self._copy is None:
            copied_world = deepcopy(self.believed_world)
            PhysicsReadiness(world=copied_world).make_ready()
            scene_writer = UsdBuilder()
            scene_writer.build_world(
                world=copied_world,
                file_path=str(self.scene_directory / MirrorSceneFile.NAME),
            )
            self._copy = MirroredCopy(
                correspondence=WorldCorrespondence(
                    believed_world=self.believed_world, copied_world=copied_world
                ),
                scene_writer=scene_writer,
            )
        return self._copy
