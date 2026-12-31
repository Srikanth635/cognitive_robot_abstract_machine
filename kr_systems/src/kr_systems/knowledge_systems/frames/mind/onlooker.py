"""
Works out what is going on in the room, from nothing but what is believed of it, and notices when that
changes.
"""

from __future__ import annotations

import functools
import typing
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.boundary.representation import ToFind
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item, Person, Surface
from kr_systems.knowledge_systems.frames.frame_classes.expectations import Verdict
from kr_systems.knowledge_systems.frames.frame_classes.frame import Status
from kr_systems.knowledge_systems.frames.frame_classes.situations import Terminal
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot
from kr_systems.knowledge_systems.frames.knowledge.adapting import SituationAdapter, Visit
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence
from kr_systems.knowledge_systems.frames.knowledge.imagination import Imagination
from kr_systems.knowledge_systems.frames.knowledge.situating import (
    Clue,
    Filler,
    Filling,
    Sign,
    SituationFit,
    SituationMatch,
    SituationMatcher,
    Supposing,
    Survey,
    TerminalState,
)
from kr_systems.knowledge_systems.frames.mind.inventory import Inventory

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.mind.mind import Mind


@dataclass(kw_only=True)
class RoomSurvey(Survey):
    """What is known of the room now.  To be made anew after anything has changed."""

    mind: Mind

    def __post_init__(self) -> None:
        self._imagination = Imagination(knowledge=self.mind.knowledge, context=self.mind.world.context)
        self._inventory = Inventory(mind=self.mind)
        self._fillings: dict[Terminal, Filling] = {}

    @functools.cached_property
    def _items(self) -> list[Item]:
        return self._inventory.items(Item, self._imagination)

    @functools.cached_property
    def _people(self) -> list[Person]:
        return self._inventory.people(self._imagination)

    @functools.cached_property
    def _surfaces(self) -> list[Surface]:
        return self._inventory.surfaces(Surface, self._imagination)

    # Terminals -------------------------------------------------------------------------

    def filling(self, terminal: Terminal) -> Filling:
        if terminal not in self._fillings:
            self._fillings[terminal] = self._find(terminal)
        return self._fillings[terminal]

    def _find(self, terminal: Terminal) -> Filling:
        filled: list[Filler] = []
        against: list[float] = []
        cannot_tell = False
        for thing in self._candidates(terminal):
            sure = self._sure_of(thing)
            check = terminal.check(thing)
            if check:
                sure = min([sure, *(r.belief.confidence for r in check.readings if r.belief)])
            if check is None or check.verdict is Verdict.SATISFIED:
                filled.append(Filler(thing=thing, sure=sure))
            elif check.verdict is Verdict.VIOLATED:
                against.append(sure)
            else:
                cannot_tell = True
        if filled:
            return Filling(is_filled=True, by=tuple(filled), sure=max(filler.sure for filler in filled))
        if cannot_tell or not self._has_looked(terminal):
            return Filling(is_filled=None)
        return Filling(is_filled=False, sure=min(against, default=1.0))

    def _candidates(self, terminal: Terminal) -> list[Entity]:
        knowledge = self.mind.knowledge
        if not knowledge.knows(terminal.kind):
            return []  # nobody has ever seen one
        everything = [*self._items, *self._people, *self._surfaces]
        things = [thing for thing in everything if knowledge.is_kind_of(thing.kind, terminal.kind)]
        return [thing for thing in things if terminal.place is None or self._is_at(thing, terminal.place)]

    def _is_at(self, thing: Entity, place: str) -> bool:
        if isinstance(thing, Surface):
            return self.mind.knowledge.is_kind_of(thing.kind, place)
        here = self._place_of(thing)
        return here is not None and self.mind.knowledge.is_kind_of(here, place)

    def _place_of(self, thing: Entity) -> str | None:
        if isinstance(thing, Person):
            return thing.location.kind if thing.location else None
        return self.mind.scene.place_of(thing.label)

    def _sure_of(self, thing: Entity) -> float:
        """That it is there, and is what it is taken for."""
        if isinstance(thing, Item):
            return self.mind.scene.things[thing.label].confidence * self.mind.memory.kind_confidence.get(thing.label, 1)
        belief = thing.beliefs.get("location")
        return belief.confidence if belief and belief.status is Status.OBSERVED else 1.0

    def _has_looked(self, terminal: Terminal) -> bool:
        mind = self.mind
        if terminal.kind == Person.__name__:
            return mind.world.people is not None
        kinds = {place: mind.knowledge.kind_or_new(place, Surface) for place in mind.world.surfaces}
        if terminal.place is None:
            return all(mind.scene.has_seen(place) for place, kind in kinds.items() if kind.keeps_things)
        places = [place for place in kinds if mind.knowledge.is_kind_of(place, terminal.place)]
        if not places:  # no such table, but there is a floor in every room, which nobody has mentioned
            return mind.knowledge.kind_or_new(terminal.place, Surface).keeps_things
        return all(mind.scene.has_seen(place) for place in places)

    # Clues -----------------------------------------------------------------------------

    @functools.cached_property
    def clues(self) -> tuple[Clue, ...]:
        """What is out of the ordinary."""
        entity_of = self.mind.world.entity_of
        found = []
        for person in self._people:
            at = f"at {entity_of(person.location.kind)}" if person.location else "in the room"
            found.append(self._clue(person, "person", f"{person.label} is {at}", 0.5))
        for item in self._items:
            for slot in self.mind.knowledge.signs():
                if self._is_said_to_be(item.label, slot):
                    found.append(self._clue(item, slot, f"{item.label} is {slot}", 0.5, slot))
            if elsewhere := self._out_of_place(item):
                found.append(self._clue(item, f"{item.kind} out of place", elsewhere, 0.25))
        return tuple(found)

    def _clue(self, thing: Entity, sort: str, sentence: str, weight: float, slot: str | None = None) -> Clue:
        weight, here = weight * self._sure_of(thing), self._place_of(thing)
        place = self.mind.world.kinds.get(here, here) if here else None
        sign = Sign(kind=thing.kind, place=place, slot=slot, weight=weight)
        return Clue(thing=thing.label, sort=sort, sentence=sentence, weight=weight, sign=sign)

    def _is_said_to_be(self, name: str, slot: str) -> bool:
        memory = self.mind.memory
        likely, _ = memory.suspected.get((name, slot), (None, 0.0))
        return memory.latest(name).get(slot, likely) is True

    def _out_of_place(self, item: Item) -> str | None:
        mind, here = self.mind, self.mind.scene.place_of(item.label)
        usual = mind.knowledge.slots(type(item), mind.world.context)["location"]
        if here is None:
            return None
        if usual.typical is None:
            return f"{item.label} is on {mind.world.entity_of(here)}, and nobody knows where such things are kept"
        if (
            usual.confidence < mind.knowledge.settings.situations.usual_place
            or usual.typical not in mind.world.surfaces
        ):
            return None
        if mind.knowledge.is_kind_of(here, usual.typical):
            return None
        places = (mind.world.entity_of(place) for place in (here, usual.typical))
        return "{} is on {}, and is usually on {}".format(item.label, *places)


@dataclass(kw_only=True)
class Onlooker:
    mind: Mind
    before: tuple[str, ...] = ()
    """What was going on when somebody last looked."""
    match: SituationMatch | None = None
    """What is going on now, together with what goes on besides it."""
    _survey: RoomSurvey = field(init=False)
    _is_noted: bool = False
    _is_odd: bool = False
    """Whether something is out of the ordinary that no frame explains."""

    def __post_init__(self) -> None:
        self._matcher = SituationMatcher(knowledge=self.mind.knowledge, context=self.mind.world.context)
        self._adapter = SituationAdapter(knowledge=self.mind.knowledge, matcher=self._matcher)

    def look(self, is_asked: bool = False) -> SituationMatch | None:
        """
        Work it out anew.

        :param is_asked: whether that is what the input is about.  Only then is a new frame asked for.
        """
        self._survey = RoomSurvey(mind=self.mind)
        if not self._survey.clues and not is_asked:
            return None
        self.get_ready()
        if self.match and self.match.is_given:
            self.match = self._matcher.take_for(self.match.kind, self._survey, self.match)
            return self.match
        self.match = self._matcher.recognise(self._survey, self._expected())
        if self.match is None and self._survey.clues and (self._adapt_frame() or is_asked and self._make_frame()):
            self.match = self._matcher.recognise(self._survey, self._expected())
        self._is_odd = self.match is None and bool(self._survey.clues)
        return self.match

    def take_for(self, kind: str) -> None:
        """
        Somebody says what is going on.

        :raises UnknownSituationError: if there is no frame for that.
        """
        self.mind.knowledge.situation(kind)
        self.get_ready()
        self.match = self._matcher.take_for(kind, self._survey, self.match)
        self._is_noted = self._is_odd = False

    def get_ready(self) -> None:
        """See to it that there is a slot for everything that tells one situation from another."""
        memory = self.mind.memory
        if self.mind.learning:
            self._ask_about_the_unknown()
        self.mind.knowledge.get_ready_to_see({*memory.states, *(slot for _, slot in memory.suspected)})
        self._survey = RoomSurvey(mind=self.mind)

    def _ask_about_the_unknown(self) -> None:
        """Somebody reports that a thing is, say, burning, and no frame says what to make of that."""
        memory, knowledge = self.mind.memory, self.mind.knowledge
        for name, state in list(memory.observed_states()):
            kind = memory.kind_of(name)
            for slot, value in state.items():
                if value is True and not knowledge.has_slot(slot, kind):
                    knowledge.get_to_know_slot(slot, kind)

    def _expected(self) -> list[str]:
        """What was going on is the first guess, and what usually comes after it the second."""
        now = [match.kind for match in self.matches] or self.before
        after = [slot.typical for kind in now if (slot := self._next_slot(kind)).typical]
        return [*now, *after, *self.mind.storyteller.expected()]

    @property
    def matches(self) -> tuple[SituationMatch, ...]:
        """Everything that is going on at once, the most telling first."""
        return self.match.all if self.match else ()

    def _next_slot(self, kind: str) -> Slot:
        return self.mind.knowledge.slots(self.mind.knowledge.situation(kind), self.mind.world.context)["next"]

    @property
    def _occasion(self) -> Visit:
        return Visit(context=self.mind.world.context, visit=self.mind.world.visit)

    def _adapt_frame(self) -> bool:
        """No frame fits, and it is not the first time, so the nearest one is changed until it does."""
        if not self.mind.learning:
            return False
        odd = self._adapter.odd(self._survey, self._occasion)
        description = self._adapter.adapt(odd, self._survey)
        if description is None:
            return False
        self.mind.knowledge.learn_situation(description)
        return True

    def _make_frame(self) -> bool:
        """No frame fits, so ask for one that does."""
        knowledge = self.mind.knowledge
        clues = tuple(clue.sentence for clue in self.clues)
        for description in knowledge.adviser.describe_situation(clues):
            if self._matcher.would_fit(description, self._survey):
                knowledge.learn_situation(description)
                return True
        return False

    # In words --------------------------------------------------------------------------

    @property
    def clues(self) -> tuple[Clue, ...]:
        """One of each sort."""
        return tuple({clue.sort: clue for clue in self._survey.clues}.values())

    def change(self, match: SituationMatch) -> str | None:
        """What was going on before, if it was something else that this took the place of."""
        now = [other.kind for other in self.matches]
        over = [kind for kind in self.before if kind not in now]
        if match.kind in self.before or not over:
            return None
        usual = [kind for kind in over if self._next_slot(kind).typical == match.kind]
        new = [kind for kind in now if kind not in self.before]
        return usual[0] if usual else over[0] if len(over) == len(new) == 1 else None

    def next(self, kind: str) -> str | None:
        """What usually comes after it, if that was not only seen once."""
        slot = self._next_slot(kind)
        return slot.typical if slot.confidence >= self.mind.knowledge.settings.situations.known_next else None

    def why_not(self, match: SituationMatch, other: SituationFit) -> str:
        """What speaks against a situation that was not chosen."""
        if other.differences:
            against = [str(s) for s in other.states if s.holds is False and s.weight >= self._matcher.settings.matters]
            return ", and ".join(against)
        if self._is_general_case_of(match.kind, other.kind):
            return f"{match.kind} is a special case of it, and says more"
        leftover = [clue.sentence for clue in other.unexplained if clue not in match.fit.unexplained]
        if leftover:
            return f"it does not explain that {', and that '.join(leftover)}"
        shared = {str(state) for state in match.fit.states if state.holds is False}
        if faint := [str(s) for s in other.states if s.holds is False and s.weight and str(s) not in shared]:
            return ", and ".join(faint)
        mine, its = ({str(state) for state in fit.states if state.holds} for fit in (match.fit, other))
        if its < mine:
            return "it says less of what is seen"
        return "nothing that was seen tells them apart"

    def _is_general_case_of(self, special: str, kind: str) -> bool:
        return issubclass(self.mind.knowledge.situation(special), self.mind.knowledge.situation(kind))

    def to_find(self, match: SituationMatch) -> list[ToFind]:
        """What belongs to the situation and has not been seen, and what it would mean."""
        return [self._to_find(state) for state in match.fit.states if state.filling.is_filled is None]

    def _to_find(self, state: TerminalState) -> ToFind:
        terminal, mind = state.terminal, self.mind
        would_be = {}
        for is_filled in (True, False):
            supposed = Supposing(survey=self._survey, name=terminal.name, is_filled=is_filled)
            then = self._matcher.recognise(supposed, [self.match.kind])
            would_be[is_filled] = then.in_words() if then else "nothing I know"
        places = [p for p in mind.world.surfaces if terminal.place and mind.knowledge.is_kind_of(p, terminal.place)]
        return ToFind(
            terminal=terminal.name,
            sentence=terminal.in_words(state.expected),
            likelihood=state.confidence,
            where=tuple(mind.world.entity_of(p) for p in places if not mind.scene.has_seen(p)),
            if_so=would_be[state.expected],
            if_not=would_be[not state.expected],
        )

    # Learning --------------------------------------------------------------------------

    def learn(self) -> None:
        """What such a situation looks like, and what comes after what."""
        if self._is_odd:
            self._remember_odd()
        if self.match is None or self._is_noted or not self.match.is_certain:
            return
        self._is_noted = True
        for match in self.matches:
            self._learn_from(match)

    def _learn_from(self, match: SituationMatch) -> None:
        mind = self.mind
        if match.link and mind.knowledge.learn_similarity(match.link):
            mind.report.learned.append(f"When recognising what is going on: {match.link}.")
        for state in match.fit.states:
            if state.filling.is_filled is not None:
                sure = state.filling.sure * (1.0 if match.is_given else match.fit.goodness)
                self._record(match.kind, state.terminal.name, state.filling.is_filled, sure, mind.world.context)
        before = self.change(match)
        if before and not self._is_related(before, match.kind):
            self._record(before, "next", match.kind, 1.0, None)

    def _remember_odd(self) -> None:
        """Nothing explains it so far.  Perhaps it does once this has been seen again."""
        self._is_odd = False
        odd = self._adapter.odd(self._survey, self._occasion)
        if sum(sign.weight for sign in odd.signs) >= self.mind.knowledge.settings.adapting.enough:
            self.mind.knowledge.remember_odd(odd)

    def in_passing(self) -> list[str]:
        """Things that are where they are because of what is going on.  That says nothing about where they are kept."""
        states = [state for match in self.matches if match.is_certain for state in match.fit.states]
        return [filler.thing.label for state in states if state.terminal.place for filler in state.filling.by]

    def _record(self, kind: str, slot: str, value: bool | str, sure: float, individual: str | None) -> None:
        mind = self.mind
        evidence = Evidence(
            kind=kind,
            slot=slot,
            value=value,
            source=mind.source_of_evidence,
            context=mind.world.context,
            individual=individual,
            visit=mind.world.visit,
            confidence=sure,
        )
        mind.knowledge.record(evidence, varies=True)

    def _is_related(self, one: str, other: str) -> bool:
        """One may only be a closer look at the other."""
        classes = [self.mind.knowledge.situation(name) for name in (one, other)]
        return issubclass(*classes) or issubclass(*reversed(classes))
