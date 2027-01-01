"""The scenes of events with things that are in a world.  What the digital twin says that they are comes before what somebody names them for."""

from __future__ import annotations

import typing

from kr_systems.cram_interface.robots import AbstractRobotPart, Agent
from kr_systems.cram_interface.things import Floor, Furniture, HasMovableJoint, Human, IsGraspable, Wall

from kr_systems.knowledge_systems import image_schemas
from kr_systems.knowledge_systems.image_schemas import CannotTakePart, Event, Link
from kr_systems.knowledge_systems.image_schemas.digital_twin.looking import annotations_of


class ImageSchemas(image_schemas.ImageSchemas):
    """
    What is known of events, for things in a world.  It refuses whoever cannot take part: a hand or a robot has to be one, and no hand takes furniture, a floor or a wall, unless
    CRAM says that it can be grasped or moves on a joint.  Nothing is refused of which the digital twin says nothing.
    """

    def _made(self, name: str, entry: typing.Any, things: dict[str, typing.Any]) -> Event:
        made = super()._made(name, entry, things)
        for called, thing in things.items():
            if made.kinds[called].moves_by_itself and _cannot_act(thing):
                raise CannotTakePart(f"The {called} of {name!r} cannot be a {type(annotations_of(thing)[0]).__name__}.")
        for link in [each for each in made.schemas if isinstance(each, Link)]:
            held = [called for called in link.named if called in things and not made.kinds[called].moves_by_itself]
            for called in held:
                if (fixed := _cannot_be_taken(things[called])) is not None:
                    raise CannotTakePart(f"No hand takes the {called} of {name!r} if it is a {type(fixed).__name__}.")
        return made


def _cannot_act(thing: typing.Any) -> bool:
    said = annotations_of(thing)
    return bool(said) and not any(isinstance(each, AbstractRobotPart | Agent | Human) for each in said)


def _cannot_be_taken(thing: typing.Any) -> typing.Any:
    """The annotation that speaks against it, or None."""
    said = annotations_of(thing)
    if any(isinstance(each, IsGraspable | HasMovableJoint) for each in said):
        return None
    return next((each for each in said if isinstance(each, Furniture | Floor | Wall)), None)
