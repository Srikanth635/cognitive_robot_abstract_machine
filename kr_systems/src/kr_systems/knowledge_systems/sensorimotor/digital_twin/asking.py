"""The phases of actions with things that are in a world.  What the digital twin says of them comes before what was felt, learned or supposed."""

from __future__ import annotations

import typing
from collections.abc import Mapping

from kr_systems import NOT_KNOWN
from kr_systems.cram_interface.robots import Arm, EndEffector
from kr_systems.cram_interface.things import HasRootBody
from kr_systems.world.world_agent import (
    CanAct,
    CanBeTaken,
    FillLevelOf,
    KnownMassOf,
    SlidingFrictionOf,
    agent_for,
    annotation_of,
    is_in_world,
)

from kr_systems.knowledge_systems import sensorimotor
from kr_systems.knowledge_systems.sensorimotor import Action, CannotTakePart, Property, Role


class SensorimotorSystem(sensorimotor.SensorimotorSystem):
    """
    What is known of actions, for things in a world.  A thing can be given as its annotation or its body, a hand also as the arm.  Whoever cannot play a part is refused: a hand
    has to be one, and no hand holds furniture, a floor or a wall.  Nothing is refused of which the digital twin says nothing.
    """

    def expect(
        self, action: str | type[Action], *, kind: str | None = None, cues: Mapping[str, float] | None = None, **things: typing.Any
    ) -> Action:
        """
        As :meth:`kr_systems.knowledge_systems.sensorimotor.SensorimotorSystem.expect`.  Without a ``kind`` the digital twin says what kind of thing the object is.

        :raises CannotTakePart: if something cannot play its part, by what the digital twin says that it is.
        """
        if kind is None and (annotation := annotation_of(thing=things.get(Role.OBJECT))) is not None:
            kind = type(annotation).__name__
        bodies = {role: _body_of(thing) for role, thing in things.items()}
        expected = super().expect(action, kind=kind, cues=cues, **bodies)
        self._refuse_whoever_cannot_take_part(expected)
        return expected

    def _told_by_world(self, *, thing: typing.Any) -> dict[str, float]:
        annotation = annotation_of(thing=thing)
        if annotation is None:
            return {}
        ask = agent_for(annotation._world).ask
        told = {
            Property.WEIGHT: ask(KnownMassOf(thing=annotation), asked_by="flanagan").holds,
            Property.FRICTION: ask(SlidingFrictionOf(thing=annotation), asked_by="flanagan").holds,
            Property.FILL_LEVEL: ask(FillLevelOf(thing=annotation), asked_by="flanagan").holds,
        }
        return {property: value for property, value in told.items() if value is not NOT_KNOWN}

    @staticmethod
    def _refuse_whoever_cannot_take_part(action: Action) -> None:
        hand = action.things.get(Role.HAND)
        if is_in_world(thing=hand) and CanAct(thing=hand).said is False:
            raise CannotTakePart(action=action.name, role=Role.HAND, is_a=type(annotation_of(thing=hand)).__name__)
        held = [each for phase in action.phases for each in phase.holding]
        for role, thing in action.things.items():
            if not is_in_world(thing=thing) or not any(each is thing for each in held):
                continue
            if (against := CanBeTaken(thing=thing).spoken_against_by) is not None:
                raise CannotTakePart(action=action.name, role=role, is_a=type(against).__name__)


def _body_of(thing: typing.Any) -> typing.Any:
    """The body that contacts are seen with: of a hand that is where it holds things.  A word, and whatever has no body, stays as it is."""
    if isinstance(thing, Arm):
        return thing.end_effector.tool_frame
    if isinstance(thing, EndEffector):
        return thing.tool_frame
    return thing.root if isinstance(thing, HasRootBody) else thing
