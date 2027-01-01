"""
Who can play which part in an action, by what the digital twin says that it is.

Nothing is said of a thing that it says nothing of.
"""

from __future__ import annotations

from dataclasses import dataclass

from kr_systems import (
    StaysWhileThingsMove,
    NOT_KNOWN,
    FactSource,
    NotKnown,
    TellsItsSource,
    YesOrNo,
)
from kr_systems.cram_interface.robots import AbstractRobotPart, Agent
from kr_systems.cram_interface.things import (
    Floor,
    Furniture,
    HasMovableJoint,
    HasRootBody,
    Human,
    IsGraspable,
    Wall,
)
from kr_systems.cram_interface.world import (
    Body,
    KinematicStructureEntity,
    SemanticAnnotation,
)
from kr_systems.world.world_agent.things import AnnotationsOf
from typing_extensions import Any


def is_in_world(*, thing: Any) -> bool:
    """
    :return: Whether something is a thing or a body that stands in a world.
    """
    return isinstance(thing, HasRootBody | Body) and thing._world is not None


def annotation_of(*, thing: Any) -> SemanticAnnotation | None:
    """
    :return: What the digital twin says that a thing or a body is. If it says several
        things of it, what can be grasped comes first. None if it says nothing.
    """
    if not is_in_world(thing=thing):
        return None
    if isinstance(thing, HasRootBody):
        return thing
    annotations = AnnotationsOf(thing=thing)()
    said = [each for each in annotations if isinstance(each, HasRootBody)]
    return next(
        (each for each in said if isinstance(each, IsGraspable)),
        said[0] if said else None,
    )


@dataclass(eq=False, kw_only=True)
class CanAct(StaysWhileThingsMove, YesOrNo, TellsItsSource):
    """
    Whether something moves by itself, as a robot, its hand or a human does.
    """

    thing: HasRootBody | KinematicStructureEntity
    """
    Who is to act, or its body.
    """

    @property
    def said(self) -> bool | NotKnown:
        """
        Yes, no, or that nobody said what it is.
        """
        annotations = AnnotationsOf(thing=self.thing)()
        if not annotations:
            return NOT_KNOWN
        return any(
            isinstance(each, AbstractRobotPart | Agent | Human) for each in annotations
        )

    @property
    def source(self) -> FactSource:
        return AnnotationsOf(thing=self.thing).source


@dataclass(eq=False, kw_only=True)
class CanBeTaken(StaysWhileThingsMove, YesOrNo, TellsItsSource):
    """
    Whether a hand can take something.

    It takes no furniture, floor or wall, unless CRAM says that it can be grasped or
    moves on a joint.
    """

    thing: HasRootBody | KinematicStructureEntity
    """
    What is to be taken, or its body.
    """

    @property
    def said(self) -> bool | NotKnown:
        """
        Yes, no, or that nobody said what it is.
        """
        if not AnnotationsOf(thing=self.thing)():
            return NOT_KNOWN
        return self.spoken_against_by is None

    @property
    def source(self) -> FactSource:
        return AnnotationsOf(thing=self.thing).source

    @property
    def spoken_against_by(self) -> SemanticAnnotation | None:
        """
        What the thing is that no hand takes, if it is one.
        """
        annotations = AnnotationsOf(thing=self.thing)()
        if any(isinstance(each, IsGraspable | HasMovableJoint) for each in annotations):
            return None
        return next(
            (
                each
                for each in annotations
                if isinstance(each, Furniture | Floor | Wall)
            ),
            None,
        )
