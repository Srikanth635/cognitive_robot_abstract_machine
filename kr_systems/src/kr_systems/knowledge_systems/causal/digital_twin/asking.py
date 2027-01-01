"""Causal models of actions with things that are in a world.  What the digital twin has measured of them comes before what is usual."""

from __future__ import annotations

import enum
from collections.abc import Mapping
from dataclasses import dataclass

from typing_extensions import Any

from kr_systems import NOT_KNOWN, NotKnown, WorldFacts
from kr_systems.cram_interface.things import HasRootBody
from kr_systems.knowledge_systems import causal
from kr_systems.knowledge_systems.causal import CannotTakePart, CausalModel
from kr_systems.knowledge_systems.causal.scales import Quantity
from kr_systems.world.world_agent import (
    BoxAround,
    CanAct,
    CanBeTaken,
    FillLevelOf,
    KnownMassOf,
    RoomInside,
    SlidingFrictionOf,
    TiltOf,
    agent_for,
    annotation_of,
    is_in_world,
)

class Part(enum.StrEnum):
    """What those who take part in the named actions are called, if not everything can play that part."""

    HAND = "hand"
    HELD = "object"


class CausalSystem(causal.CausalSystem):
    """
    What makes an action turn out as it does, for things in a world.  A thing can be given as its annotation or its body.  Whoever cannot play a part is refused: a hand has to be
    one, and no hand holds furniture, a floor or a wall.  Nothing is refused of which the digital twin says nothing.
    """

    def model_of(self, action: str, **things: Any) -> CausalModel:
        """
        As :meth:`kr_systems.knowledge_systems.causal.CausalSystem.model_of`.

        :raises CannotTakePart: if something cannot play its part, by what the digital twin says that it is.
        """
        self._refuse_whoever_cannot_take_part(action=action, things=things)
        return super().model_of(action, **things)

    def _told_by_world(self, *, thing: Any, quantity: Quantity) -> float | NotKnown:
        """Also by the body of a thing.  What stands in no world has no numbers."""
        annotation = annotation_of(thing=thing)
        if annotation is None:
            return NOT_KNOWN
        return _Measuring(thing=annotation, world=agent_for(annotation._world)).number_of(quantity=quantity)

    @staticmethod
    def _refuse_whoever_cannot_take_part(*, action: str, things: Mapping[str, Any]) -> None:
        """:raises CannotTakePart: if the hand cannot act, or what is held cannot be taken."""
        if (causal.action_called(action) or causal.joined_called(action)) is None:
            return  # a hand may well be what is washed
        hand, held = things.get(Part.HAND), things.get(Part.HELD)
        if is_in_world(thing=hand) and CanAct(thing=hand).said is False:
            raise CannotTakePart(action=action, role=Part.HAND, is_a=type(annotation_of(thing=hand)).__name__)
        if is_in_world(thing=held) and (against := CanBeTaken(thing=held).spoken_against_by) is not None:
            raise CannotTakePart(action=action, role=Part.HELD, is_a=type(against).__name__)


# %% measuring


@dataclass(frozen=True, kw_only=True)
class _Measuring:
    """Asks the world for the numbers of one thing, in the units of :class:`~kr_systems.knowledge_systems.causal.scales.Quantity`."""

    thing: HasRootBody
    """What is measured."""
    world: WorldFacts
    """Whom to ask."""

    def number_of(self, *, quantity: Quantity) -> float | NotKnown:
        """Not known also if it is something that the digital twin does not measure."""
        match quantity:
            case Quantity.MASS:
                return self._ask(question=KnownMassOf(thing=self.thing))
            case Quantity.FRICTION:
                return self._ask(question=SlidingFrictionOf(thing=self.thing))
            case Quantity.TILT:
                return self._ask(question=TiltOf(thing=self.thing))
            case Quantity.SLENDERNESS | Quantity.OPENING_WIDTH:
                return self._from_its_size(quantity=quantity)
            case Quantity.AMOUNT_INSIDE | Quantity.ROOM_INSIDE:
                return self._from_its_filling(quantity=quantity)
        return NOT_KNOWN

    def _ask(self, *, question: Any) -> Any:
        """What holds in the world."""
        return self.world.ask(question, asked_by="causes").holds

    def _from_its_size(self, *, quantity: Quantity) -> float | NotKnown:
        """How wide it opens is taken to be how wide it is from outside, as nobody measures the rim."""
        box = self._ask(question=BoxAround(thing=self.thing))
        if box is NOT_KNOWN:
            return NOT_KNOWN
        length, width, height = (float(each) for each in box.size)
        narrow = min(length, width)
        return narrow if quantity is Quantity.OPENING_WIDTH else height / narrow

    def _from_its_filling(self, *, quantity: Quantity) -> float | NotKnown:
        """How much goes into it from outside will do, if nobody has measured it."""
        level, room = self._ask(question=FillLevelOf(thing=self.thing)), self._ask(question=RoomInside(thing=self.thing, from_outside=True))
        if level is NOT_KNOWN or room is NOT_KNOWN:
            return NOT_KNOWN
        return room * (level if quantity is Quantity.AMOUNT_INSIDE else 1 - level)
