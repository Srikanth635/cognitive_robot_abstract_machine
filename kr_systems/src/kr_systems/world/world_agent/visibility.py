"""
What the cameras of a robot have in view now, as CRAM draws it from the digital twin.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

from krrood.patterns.classproperty import classproperty

from kr_systems import NOT_KNOWN, Moment, NotKnown, ValueOf, YesOrNo
from kr_systems.cram_interface.robots import (
    AbstractRobot,
    Camera,
    get_visible_bodies,
    occluding_bodies,
)
from kr_systems.cram_interface.things import HasRootBody
from kr_systems.cram_interface.world import Body, KinematicStructureEntity
from kr_systems.world.world_agent.things import body_of


@dataclass(frozen=True, kw_only=True)
class Shot:
    """
    One look of a camera, which stays the same until the world changes.
    """

    camera: Camera
    """
    The camera.
    """

    world_number: int
    """
    Which world it is in, as a copy of it has equal cameras.
    """

    moment: Moment
    """
    When it looks.
    """

    @classmethod
    def from_camera(cls, *, camera: Camera) -> Shot:
        """
        :return: What a camera would see now.
        """
        world = camera._world
        moment = Moment(
            model_version=world.get_world_model_manager().version,
            state_version=world.state.version,
        )
        return cls(camera=camera, world_number=id(world), moment=moment)


@functools.lru_cache(maxsize=16)
def bodies_in(shot: Shot) -> tuple[KinematicStructureEntity, ...]:
    """
    :return: Everything that a camera has in view. Drawing it takes long, so it is kept,
        whoever asks for it and for whichever thing.
    """
    return tuple(get_visible_bodies(shot.camera))


@dataclass(eq=False, kw_only=True)
class BodiesInViewOf(ValueOf):
    """
    Everything that a camera has in view now.

    It is the same as what CRAM's ``VisibleTo`` tells for one body after the other.
    """

    camera: Camera
    """
    The camera.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "camera"

    def __call__(self) -> list[KinematicStructureEntity]:
        return [*bodies_in(Shot.from_camera(camera=self.camera))]


@dataclass(eq=False, kw_only=True)
class IsVisible(YesOrNo):
    """
    Whether any camera of a robot has something in view now, or a part of it.
    """

    thing: HasRootBody | KinematicStructureEntity
    """
    The thing, or its body.
    """

    robot: AbstractRobot
    """
    The robot.
    """

    @property
    def said(self) -> bool | NotKnown:
        """
        Yes or no, or not known for a robot without a camera.
        """
        cameras = [each for each in self.robot.all_sensors if isinstance(each, Camera)]
        if not cameras:
            return NOT_KNOWN
        bodies = (
            {self.thing}
            if isinstance(self.thing, KinematicStructureEntity)
            else {*self.thing.kinematic_structure_entities}
        )
        return any(
            not bodies.isdisjoint(BodiesInViewOf(camera=each)()) for each in cameras
        )


@dataclass(eq=False, kw_only=True)
class HiddenBy(ValueOf):
    """
    What is between a camera and something, so that the camera does not see all of it.
    """

    thing: HasRootBody | KinematicStructureEntity
    """
    The thing, or its body.
    """

    camera: Camera
    """
    The camera.
    """

    def __call__(self) -> list[Body]:
        return occluding_bodies(self.camera, body_of(self.thing))
