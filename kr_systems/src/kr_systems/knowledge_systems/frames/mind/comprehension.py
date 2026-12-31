"""
What an input means: what is the case by it, and what is to be done.
"""

from __future__ import annotations

import typing
from collections.abc import Iterator
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.boundary.inputs import ActionInput, Input, TextInput, WorldInput
from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator
from kr_systems.knowledge_systems.frames.frame_classes.entities import Surface
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import ContractError, FrameError, UnknownActionError
from kr_systems.knowledge_systems.frames.frame_classes.generated import GeneratedAction
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import Scenario
from kr_systems.knowledge_systems.frames.frame_classes.scenes import Scene
from kr_systems.knowledge_systems.frames.frame_classes.slots import accepted_kind
from kr_systems.knowledge_systems.frames.frame_classes.states import RoomState
from kr_systems.knowledge_systems.frames.knowledge.renaming import renamed
from kr_systems.knowledge_systems.frames.reading.readers import Vocabulary
from kr_systems.knowledge_systems.frames.reading.requests import Fact, Happened, NotRead, Part, Request, Unread, Wish

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.mind.mind import Mind


@dataclass(kw_only=True)
class Comprehension:
    mind: Mind

    def sort(self, given: Input) -> tuple[Input, str]:
        """What sort of input a text is, and what went wrong if that cannot be told."""
        if not isinstance(given, TextInput):
            return given, ""
        try:
            return self.mind.reader.sort(given, self._vocabulary()), ""
        except FrameError as problem:
            return given, str(problem)

    def take_in(self, given: Input) -> None:
        """Add to goals and beliefs.  If that fails, the report says why, and there is nothing to do."""
        if isinstance(given, WorldInput):
            self.mind.perception.look()
            if not self.mind.onlooker.look(is_asked=True):
                self.mind.report.reason = self._nothing_recognised()
            return
        try:
            if isinstance(given, ActionInput):
                self.mind.goals.append(self.mind.casting_call.request(given))
                self.mind.perception.wanted = frozenset(designator.kind for designator in self._mentioned())
                return
            parts = self._read(given)
            unread = [part for part in parts if isinstance(part, NotRead)]
            for part in parts:
                if problem := self._try(part):
                    unread.append(problem)
            if unread:
                self._leave_out(unread, is_all=len(unread) == len(parts))
        except FrameError as problem:
            self.mind.goals = []
            self.mind.report.reason = str(problem)

    def _try(self, part: Part) -> NotRead | None:
        """Take in one part, or say why that cannot be done if it asks for something that nobody knows how to do."""
        if not isinstance(part, (Request, Unread)):
            self._consider(self.mind.resolver.resolve(part))
            return None
        try:
            self._consider(self.mind.resolver.resolve(part))
        except UnknownActionError as problem:
            return NotRead(clause=part.clause if isinstance(part, Unread) else str(part), reason=str(problem))
        return None

    def _leave_out(self, unread: list[NotRead], is_all: bool) -> None:
        """
        What could not be understood does not spoil the rest.

        :raises UnknownActionError: if there is no rest.
        """
        if is_all:
            raise UnknownActionError(" ".join(dict.fromkeys(part.reason for part in unread)))
        self.mind.report.excuses += [f"I left out {part.clause!r}. {part.reason}" for part in unread]

    def _nothing_recognised(self) -> str:
        if clues := [clue.sentence for clue in self.mind.onlooker.clues]:
            return f"I know no situation that explains this: {', and '.join(clues)}."
        return "There is nothing to tell what is going on, or that anything is."

    def _read(self, given: Input) -> list[Part]:
        """What an input says, with every frame called by the name that it goes by now."""
        return renamed(self.mind.reader.read(given, self._vocabulary()), self.mind.knowledge.aliases)

    def _consider(self, part: Part) -> None:
        match part:
            case NotRead():
                return
            case Fact():
                self.mind.news_desk.accept(part)
            case Happened():
                self.mind.goals += self.mind.aftermath.response(self.mind.news_desk.take_in(part))
            case Wish() if issubclass(part.scenario, RoomState):
                here = self.mind.scene.kind
                if (
                    part.room
                    and part.room not in ("Room", "House", "Flat", "Apartment", here)
                    and here != Scene.__name__
                ):
                    self.mind.report.excuses.append(f"That is about a {part.room}, and what is known is of a {here}.")
                goal = self.mind.goal_keeper.take_on(part)
                self.mind.goals.append(goal)
                self.mind.report.assumptions += self.mind.goal_keeper.assumptions(goal)
            case _:
                goal = self.mind.interpreter.interpret(part)
                self.mind.goals.append(goal)
                if isinstance(part, Wish):
                    self.mind.report.assumptions += self.mind.interpreter.assumptions(goal, part)
                    self.mind.report.excuses += self._about_guests(part)
        self.mind.perception.wanted = frozenset(designator.kind for designator in self._mentioned())

    @staticmethod
    def _about_guests(wish: Wish) -> list[str]:
        """What visitors change for whoever looks after the house."""
        if not wish.with_guests:
            return []
        number = wish.details.get("people")
        counted = f"Only the {number:g} guests are counted" if number else "Nobody said how many guests there will be"
        return [
            f"{counted}. If the household eats with them, say for how many the table is to be set.",
            "Before guests come, people usually want the room tidy.",
            "Afterwards there will be the dishes of "
            + (f"{number:g} guests" if number else "all of them")
            + " to clear away.",
        ]

    def pin(self, thing: str, entity: str) -> None:
        """
        :raises ContractError: if there is no such thing or entity.
        """
        self.mind.perception.look()
        surface = self.mind.world.name_of(entity)
        if surface in self.mind.world.surfaces:
            self._pin_surface(thing, surface)
            return
        designator = next((d for d in self._mentioned() if str(d) == thing), None)
        if designator is None:
            raise ContractError(f"The input is not about any {thing}.")
        if entity not in self.mind.scene.things:
            raise ContractError(f"There is no {entity} in the believed world.")
        self.mind.grounder.pin(designator, entity)

    def _pin_surface(self, thing: str, surface: str) -> None:
        """A surface goes by the name of the one that was guessed."""
        with self.mind.grounder.trying_out():
            asked = [d for d, holding in self._surfaces_asked_for() if self.mind.places.meant(d, holding) == thing]
        if not asked:
            raise ContractError(f"The input leaves no choice about any {thing}.")
        for designator in asked:
            self.mind.grounder.pin_place(designator, surface)

    def _surfaces_asked_for(self) -> Iterator[tuple[Designator, str | None]]:
        """The surfaces that requests refer to, and what is said to be there."""
        for goal in self.mind.goals:
            if isinstance(goal, Scenario):
                continue
            for role, designator in goal.roles.items():
                if issubclass(accepted_kind(goal.action, role), Surface) and not designator.is_fixed:
                    yield designator, None
            if goal.origin:
                yield Designator(kind=goal.origin, is_definite=True), goal.roles[goal.origin_of].kind

    def _mentioned(self) -> Iterator[Designator]:
        """The things that the goals are about."""
        for goal in self.mind.goals:
            if isinstance(goal, Scenario):
                yield from (want.what for want in goal.wanted)
            else:
                yield from goal.roles.values()

    def _vocabulary(self) -> Vocabulary:
        """What there is to talk about, for whoever reads the instruction."""
        written = self.mind.knowledge.describer
        actions = [action for action in self.mind.knowledge.actions if issubclass(action, GeneratedAction)]
        return Vocabulary(
            kinds=tuple(dict.fromkeys([*(kind.__name__ for kind in self.mind.knowledge.kinds), *written.kind_names])),
            surfaces=self.mind.world.surfaces,
            occasions=tuple(scenario.occasion for scenario in self.mind.knowledge.scenarios),
            generated=tuple((written.written_actions | {a.__name__: a.described_by for a in actions}).values()),
            events={name: event.summary for name, event in self.mind.knowledge.events.items()},
            states={word: state.phrases for word, state in self.mind.knowledge.states.items()},
        )
