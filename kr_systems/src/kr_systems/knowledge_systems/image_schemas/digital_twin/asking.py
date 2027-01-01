"""The scenes of events with things that are in a world.  What the digital twin says that they are comes before what somebody names them for."""

from __future__ import annotations

import typing

from kr_systems.world.world_agent import CanAct, CanBeTaken

from kr_systems.knowledge_systems import image_schemas
from kr_systems.knowledge_systems.image_schemas import CannotTakePart, Event, Link
from kr_systems.knowledge_systems.image_schemas.digital_twin.looking import annotations_of, body_meant


class ImageSchemas(image_schemas.ImageSchemas):
    """
    What is known of events, for things in a world.  It refuses whoever cannot take part: a hand or a robot has to be one, and no hand takes furniture, a floor or a wall, unless
    CRAM says that it can be grasped or moves on a joint.  Nothing is refused of which the digital twin says nothing.
    """

    def _made(self, name: str, entry: typing.Any, things: dict[str, typing.Any]) -> Event:
        made = super()._made(name, entry, things)
        bodies = {called: body for called, thing in things.items() if (body := body_meant(thing)) is not None and body._world is not None}
        for called, body in bodies.items():
            if made.kinds[called].moves_by_itself and CanAct(thing=body).said is False:
                raise CannotTakePart(f"The {called} of {name!r} cannot be a {type(annotations_of(body)[0]).__name__}.")
        for link in [each for each in made.schemas if isinstance(each, Link)]:
            held = [called for called in link.named if called in bodies and not made.kinds[called].moves_by_itself]
            for called in held:
                if (fixed := CanBeTaken(thing=bodies[called]).spoken_against_by) is not None:
                    raise CannotTakePart(f"No hand takes the {called} of {name!r} if it is a {type(fixed).__name__}.")
        return made
