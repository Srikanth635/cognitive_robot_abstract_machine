"""
Whether an image schema holds in a world now.

===============  ==================================================================================================
image schema     what the world agent is asked
===============  ==================================================================================================
``Containment``  CRAM's ``InsideOf``
``Support``      ``StandsOn``, so CRAM's ``SupportedBy`` for the thing or one of its parts
``Contact``      CRAM's ``InContactWith``
``Link``         ``GripperHolds`` of Coraplex, if one of the two is an ``EndEffector``
``PartWhole``    ``WholesOf``, so the ``parts`` of the annotation, and the hands of a robot
``Opening``      ``StandsOpen``: whether one of its doors, or the drawer itself, stands open.  That is from half of the way on, as for all systems.
                 A vessel that CRAM calls an open one is open, unless its cap is shut or a lid lies on it
``Covering``     ``IsOpen``: a door or a cap that is not open covers, and so does a lid that lies on a vessel.  Of other covers nothing is said
``Tilted``       ``IsUpright``.  The limit is the slope up to which something carries, in ``SupportedBy``
``Above``        ``IsStraightAbove``: CRAM's ``Above``, and the middle of the upper one is over the lower one, and the two do not touch
===============  ==================================================================================================

``Blockage`` and ``Compulsion`` have nothing there that means the same, so nothing is said of them.  Movements are only seen by who looks more than once, see
:class:`MovingLooks`.  That a hand supports what it holds follows from the ``Link``.  Neither is anything said of what has no body, such as milk that is only a level in a carton.
"""

from __future__ import annotations

import typing
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from kr_systems import NotKnown, WorldFacts, YesOrNo
from kr_systems.cram_interface.relations import predicates as cram
from kr_systems.cram_interface.robots import AbstractRobot, Arm, EndEffector
from kr_systems.cram_interface.things import (
    Container,
    Drawer,
    HasBottleCap,
    HasContainerOpening,
    HasDoors,
    HasMovableJoint,
    HasParts,
    HasRim,
    HasRootBody,
    HasSupportingSurface,
    Lid,
    Pan,
    Pot,
)
from kr_systems.cram_interface.world import Body, KinematicStructureEntity, SemanticAnnotation
from kr_systems.world.world_agent import AnnotationsOf, IsOpen, IsStraightAbove, IsUpright, StandsOn, StandsOpen, WholesOf, agent_for

from kr_systems.knowledge_systems import image_schemas as schemas
from kr_systems.knowledge_systems.image_schemas import Event, ImageSchema


@dataclass(kw_only=True)
class WorldLooks:
    """
    Says of an image schema whether it holds now, for :func:`kr_systems.knowledge_systems.image_schemas.scenes_like_now` and :func:`kr_systems.knowledge_systems.image_schemas.compare`::

        event = system.imagine("Transporting", object=carton, support=shelf, other_support=table)
        scenes_like_now(event, WorldLooks())
    """

    world: WorldFacts | None = None
    """Whom to ask.  Without one it is the world agent for the world that the participants are in."""

    def __call__(self, schema: ImageSchema) -> bool | None:
        """None if the world says nothing of it."""
        look = _LOOKS.get(type(schema))
        return None if look is None else look(self, *schema.participants)

    def ask(self, question: typing.Any, about: Body) -> typing.Any:
        """What the world says, or None if it does not know."""
        holds = (self.world or agent_for(about._world)).ask(question, asked_by="image schemas").holds
        return None if isinstance(holds, NotKnown) else holds


@dataclass(kw_only=True)
class MovingLooks(WorldLooks):
    """
    Also sees what moves, by where things were a moment ago.  What moves together with a hand is held by it, also a handle, which stays on its door: that two linked things move
    together is what a ``Link`` means (Dhanabalachandran et al. 2022).

    It looks at every tick of a plan, while everything moves, so it asks the same questions without the agent.
    """

    event: Event
    span: float = 0.5
    """Over how many seconds a movement is seen."""
    tolerance: float = cram.SupportedBy.contact_tolerance
    """Up to how many metres something counts as staying where it is.  It is what CRAM takes for touching."""
    _poses: deque[tuple[float, dict[Body, np.ndarray]]] = field(default_factory=deque, init=False)

    def notice(self, at: float) -> None:
        """To be called at every moment, before anything is asked."""
        bodies = {body for each in self.event.participants.values() if (body := _body(each)) is not None}
        self._poses.append((at, {body: np.array(body.global_transform.to_np()) for body in bodies}))
        while len(self._poses) > 1 and self._poses[1][0] <= at - self.span:
            self._poses.popleft()

    def __call__(self, schema: ImageSchema) -> bool | None:
        if isinstance(schema, schemas.SourcePathGoal):
            return self._moves(_body(schema.mover))
        holds = super().__call__(schema)
        if holds is None and type(schema) is schemas.Link:
            return self._move_together(*map(_body, schema.participants))
        return holds

    def ask(self, question: typing.Any, about: Body) -> typing.Any:
        holds = question.said if isinstance(question, YesOrNo) else question()
        return None if isinstance(holds, NotKnown) else holds

    def _moves(self, body: Body | None) -> bool | None:
        if body is None or len(self._poses) < 2:
            return None
        before, now = self._poses[0][1][body], self._poses[-1][1][body]
        return self._differ(before, now)

    def _move_together(self, one: Body | None, other: Body | None) -> bool | None:
        """None if neither moves, since that says nothing."""
        moves = {self._moves(one), self._moves(other)}
        if None in moves or moves == {False}:
            return None
        if moves == {True, False}:
            return False
        before, now = ([np.linalg.inv(poses[one]) @ poses[other]] for poses in (self._poses[0][1], self._poses[-1][1]))
        return not self._differ(*before, *now)

    def _differ(self, before: np.ndarray, now: np.ndarray) -> bool:
        return bool(np.linalg.norm(before[:3, 3] - now[:3, 3]) > self.tolerance)


def _between(question: typing.Callable[[Body, Body], typing.Any]) -> typing.Callable[[WorldLooks, typing.Any, typing.Any], bool | None]:
    """For what is asked of two bodies."""

    def look(looks: WorldLooks, first: typing.Any, second: typing.Any) -> bool | None:
        one, other = _body(first), _body(second)
        return None if one is None or other is None else looks.ask(question(one, other), about=one)

    return look


def _is_linked(looks: WorldLooks, first: typing.Any, second: typing.Any) -> bool | None:
    hands, thing = (_hands(first), second) if _hands(first) else (_hands(second), first)
    body = _body(thing)
    if not hands or body is None:
        return None
    from kr_systems.cram_interface.plans import GripperHolds  # it takes long to load, and only this needs it

    if any(looks.ask(GripperHolds(end_effector=hand, body=body), about=body) for hand in hands):
        return True
    # A door stays on its hinge and a handle on its door when a hand holds it, so nothing in the world tells whether it does.
    return None if _annotated(thing, HasMovableJoint) or looks.ask(WholesOf(part=body), about=body) else False


def _hands(thing: typing.Any) -> list[EndEffector]:
    """The hands that somebody means by a hand, an arm, a robot, or the body of one of these."""
    if isinstance(thing, AbstractRobot):
        return list(thing.all_end_effectors)
    if isinstance(thing, Arm):
        return [thing.end_effector]
    if isinstance(thing, EndEffector):
        return [thing]
    return [each for each in thing._world.semantic_annotations if isinstance(each, EndEffector) and each.root is thing] if isinstance(thing, Body) else []


def _is_part(looks: WorldLooks, part: typing.Any, whole: typing.Any) -> bool | None:
    if isinstance(whole, AbstractRobot) and (hands := _hands(part)):
        return all(hand in whole.all_end_effectors for hand in hands)
    body, wholes = _body(part), _annotated(whole, HasParts)
    if body is None or not wholes:
        return None
    found = looks.ask(WholesOf(part=body), about=body)
    return any(each is one for each in found for one in wholes)


def _covers(looks: WorldLooks, cover: typing.Any, covered: typing.Any) -> bool | None:
    """A door or a cap covers as long as it is not open, and a lid as long as it lies on the vessel."""
    body = _body(cover)
    caps = [each.bottle_cap for each in _annotated(covered, HasBottleCap) if each.bottle_cap is not None]
    doors = [each for of in _annotated(covered, HasDoors) for each in of.doors]
    for part in [*doors, *caps]:
        if part.root is body:
            return _is_shut(looks, part)
    if _annotated(cover, Lid) and _annotated(covered, Container):
        return looks.ask(StandsOn(thing=body, furniture=_body(covered)), about=body)
    return None


def _is_shut(looks: WorldLooks, part: HasMovableJoint) -> bool | None:
    """Of a part that cannot move, such as a cap that nobody has given a thread, it is not known."""
    is_open = looks.ask(IsOpen(part=part), about=part.root)
    return None if is_open is None else not is_open


def _is_open(looks: WorldLooks, container: typing.Any) -> bool | None:
    """
    One open door is enough.  Of a vessel, the digital twin says itself whether it is an open one.  It is not if its cap is shut or a lid lies on it, and nothing is said of
    one that could have a cap and where nobody has found it yet.
    """
    if furniture := next(iter([*_annotated(container, HasDoors), *_annotated(container, Drawer)]), None):
        return looks.ask(StandsOpen(furniture=furniture), about=furniture.root)
    body = _body(container)
    if capped := _annotated(container, HasBottleCap):
        cap = capped[0].bottle_cap
        is_shut = None if cap is None else _is_shut(looks, cap)
        return None if is_shut is None else not is_shut
    if _annotated(container, Container) and _has_lid_on(looks, body):
        return False
    return True if _annotated(container, HasRim | HasContainerOpening | Pan | Pot) else None


def _has_lid_on(looks: WorldLooks, vessel: Body) -> bool:
    lids = [each for each in vessel._world.semantic_annotations if isinstance(each, Lid) and each.root is not vessel]
    return any(looks.ask(StandsOn(thing=each, furniture=vessel), about=vessel) for each in lids)


def _is_supported(looks: WorldLooks, supported: typing.Any, supporting: typing.Any) -> bool | None:
    """
    What stands on a shelf of a fridge is supported by the fridge too.  A gripper holds from the sides, which CRAM does not take for support, so nothing is said of that.
    """
    thing, carrier = _body(supported), _body(supporting)
    if thing is None or carrier is None or _hands(supporting):
        return None
    return looks.ask(StandsOn(thing=thing, furniture=carrier), about=thing)


def _is_tilted(looks: WorldLooks, thing: typing.Any) -> bool | None:
    body = _body(thing)
    return None if body is None else not looks.ask(IsUpright(thing=body), about=body)


def annotations_of(thing: typing.Any) -> list[SemanticAnnotation]:
    """Everything that the digital twin says of a thing, whether its body or one of its annotations was given.  Empty for a word."""
    body = _body(thing)
    return [] if body is None or body._world is None else AnnotationsOf(thing=body)()


def _annotated(thing: typing.Any, kind: typing.Any) -> list[SemanticAnnotation]:
    return [each for each in annotations_of(thing) if isinstance(each, kind)]


def _body(thing: typing.Any) -> Body | None:
    """The body of a thing.  For the surface of a table, which is a region, that is the table."""
    if isinstance(thing, HasRootBody):
        return thing.root
    if isinstance(thing, KinematicStructureEntity) and not isinstance(thing, Body):
        surfaces = (each for each in thing._world.semantic_annotations if isinstance(each, HasSupportingSurface))
        return next((each.root for each in surfaces if each.supporting_surface is thing), None)
    return thing if isinstance(thing, Body) else None


_LOOKS: dict[type[ImageSchema], typing.Callable[..., bool | None]] = {
    schemas.Containment: _between(lambda first, second: cram.InsideOf(body=first, other=second)),
    schemas.Support: _is_supported,
    schemas.Tilted: _is_tilted,
    schemas.Contact: _between(lambda first, second: cram.InContactWith(body1=first, body2=second)),
    schemas.Above: _between(lambda first, second: IsStraightAbove(upper=first, lower=second)),
    schemas.Link: _is_linked,
    schemas.Covering: _covers,
    schemas.PartWhole: _is_part,
    schemas.Opening: _is_open,
}
