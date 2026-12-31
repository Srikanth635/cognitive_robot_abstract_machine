"""
The things that can fill an open field, and what the world says of each.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from functools import partial

from kr_systems import NOT_KNOWN, FactSource, WorldFact
from krrood.entity_query_language.factories import entity, variable
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.semantic_annotations.mixins import (
    HasMovableJoint,
    HasRootBody,
    HasSupportingSurface,
    IsGraspable,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import Handle
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import TYPE_CHECKING, Any, Iterator
from kr_systems.world.world_agent import FillLevelOf

from kr_systems.coordinator import Amount, By, Decision, Fact, Grade, Option
from kr_systems.coordinator.cram.action.describing import body_behind, field_type, summary
from kr_systems.coordinator.cram.action.measuring import hand_that_holds
from kr_systems.coordinator.cram.systems.structures import CanTakeMore, IsAtHand

if TYPE_CHECKING:
    from kr_systems.coordinator.cram.action.one_action import OneAction


@dataclass(frozen=True, eq=False, kw_only=True)
class OfferedBody:
    """
    Something that Coraplex was given to try.
    """

    body: Body
    """
    The body of the thing.
    """

    decision: Decision
    """
    The decision behind it.
    """


@dataclass(kw_only=True)
class OptionsInTurn:
    """
    The options of the open field, in the order in which Coraplex is to try them.
    """

    one: OneAction
    """
    The action.
    """

    def _decisions_in_turn(self) -> Iterator[Decision]:
        """
        The coordinator is asked what comes next once everything of an option failed.

        :return: What is decided, the best first.
        """
        step, field_name = self.one.step, self.one.open
        with step.coordinator.moving(is_moving=False):
            step.recheck()
            if not step.is_ready:
                return
        while (decision := step.decisions[field_name]).chosen is not None:
            yield decision
            if decision.settled_by is By.A_TRY:
                return
            why = "Coraplex found no way to do it"
            step.did_not_work(option=decision.chosen, why=why)
            with step.coordinator.moving(is_moving=False):
                step.next_best(field_name=field_name)


@dataclass(kw_only=True)
class Candidates(OptionsInTurn):
    """
    The things that can fill an open field: whatever the world has of the type that the
    field asks for, and that stands free.

    Like the places, they are offered in the order in which Coraplex is to try them, and
    the coordinator is asked what comes next once one has failed.
    """

    offered: list[OfferedBody] = field(default_factory=list, init=False)
    """
    Everything that was offered so far.
    """

    @property
    def _asks_for_a_body(self) -> bool:
        """
        Whether the field asks for a body, and not for a thing of some sort.
        """
        return field_type(self.one.action, self.one.open) is Body

    # %% the options

    def options(self) -> list[Option]:
        """
        :return: Everything in the world that can fill the field.
        """
        found = []
        for thing in self._things_at_hand():
            kind = type(thing)
            option = Option(
                name=f"{kind.__name__} {thing.root.name.name}",
                words=summary(kind),
                sort=kind.__name__,
                thing=thing,
                look=partial(self.look, thing=thing),
            )
            found.append(option)
        return found

    def _things_at_hand(self) -> list[IsGraspable]:
        """
        :return: The things of the type that the field asks for, each once.
        """
        wanted = field_type(self.one.action, self.one.open)
        if not inspect.isclass(wanted) or not issubclass(wanted, HasRootBody):
            wanted = IsGraspable
        graspable = [
            each
            for each in self.one.context.world.semantic_annotations
            if isinstance(each, IsGraspable)
            and isinstance(each, wanted)
            and not isinstance(each, Handle | HasMovableJoint)
            and self._is_listed(thing=each)
        ]
        graspable.sort(key=lambda each: (str(each.root.name), type(each).__name__))
        taken = {each.root for each in self.one.things.values()}
        found: dict[Body, IsGraspable] = {}
        for each in graspable:
            if each.root not in taken:
                found.setdefault(each.root, each)
        return [*found.values()]

    def _is_listed(self, *, thing: HasRootBody) -> bool:
        """
        :return: Whether the plan lists a thing, or lists nothing.
        """
        listed = self.one.listed
        return listed is None or thing.root in [body_behind(each) for each in listed]

    def look(self, *, thing: HasRootBody) -> list[Fact]:
        """
        :return: Whether a thing is at hand, and, if something can flow into it from
            what the action is about, whether there is room for it.
        """
        name = f"{type(thing).__name__} {thing.root.name.name}"
        words = f"{name} is at hand, {self._where(thing=thing)}"
        at_hand = Fact(words=words, option=name, what=IsAtHand())
        level = self._ask(question=FillLevelOf(thing=self.one.thing)).holds
        if level is NOT_KNOWN or not self._asks_for_a_body:
            return [at_hand]
        return [at_hand, self._room_inside(thing=thing, name=name)]

    def _where(self, *, thing: HasRootBody) -> str:
        """
        :return: In which hand a thing is, or else on what it stands.
        """
        arm = hand_that_holds(thing=thing, world=self.one.world)
        if arm is not None:
            return f"in {arm.end_effector.name.name}"
        twin = self.one.world.world
        surface = variable(HasSupportingSurface, domain=twin.semantic_annotations)
        carries = SupportedBy(supported=thing.root, supporting=surface.root)
        found = self._ask(question=entity(surface).where(carries)).holds
        names = sorted({each.root.name.name for each in found})
        return f"on {' and '.join(names)}" if names else "on nothing that is known"

    def _room_inside(self, *, thing: HasRootBody, name: str) -> Fact:
        """
        :param name: The name of the option.
        :return: Whether something more goes into a thing.
        """
        found = self._ask(question=FillLevelOf(thing=thing))
        level = found.holds
        if level is NOT_KNOWN:
            return Fact(
                words=f"nobody has measured how full {name} is",
                holds=NOT_KNOWN,
                grade=Grade.NOT_SEEN,
                option=name,
                what=CanTakeMore(),
            )
        is_noted = found.source is FactSource.NOTED
        is_full = level >= 0.99
        consequence = "nothing more goes" if is_full else "there is room"
        verb = "is noted to be" if is_noted else "is"
        return Fact(
            words=f"{name} {verb} {level:.0%} full, so {consequence} into it",
            holds=not is_full,
            grade=Grade.NOTED if is_noted else Grade.MEASURED,
            option=name,
            what=CanTakeMore(fill_level=Amount(value=level)),
        )

    def _ask(self, *, question: Any) -> WorldFact:
        """
        :return: What the world agent answers.
        """
        return self.one.world.ask(question, asked_by="coordinator")

    # %% one after the other

    def __iter__(self) -> Iterator[Body | HasRootBody]:
        """
        :return: What Coraplex is to try, the best first.
        """
        for decision in self._decisions_in_turn():
            yield self.offer(decision=decision)

    def offer(self, *, decision: Decision) -> Body | HasRootBody:
        """
        :return: What was decided on, as the field asks for it.
        """
        thing = decision.chosen.thing
        self.offered.append(OfferedBody(body=thing.root, decision=decision))
        return thing.root if self._asks_for_a_body else thing

    def take(self, *, body: Body) -> Option | None:
        """
        What holds from now on is what Coraplex took.

        :param body: What stands in the field, which can also be in a copy of the world.
        :return: The option that it belongs to.
        """
        decision = self._decision_behind(body=body)
        if decision is None:
            return None
        self.one.step.decisions[self.one.open] = decision
        return decision.chosen

    def option_behind(self, *, body: Body) -> Option | None:
        """
        :return: The option that a body belongs to. Nothing is changed by asking.
        """
        decision = self._decision_behind(body=body)
        return None if decision is None else decision.chosen

    def _decision_behind(self, *, body: Body) -> Decision | None:
        """
        :return: The decision that a body was offered for.
        """
        return next(
            (each.decision for each in self.offered if each.body.name == body.name),
            None,
        )
