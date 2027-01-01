"""
Which entity of the believed world each thing in a frame is.  "The cup" is a designator until
something in the world is found that it can stand for.  Every choice is kept with its reason and
with what else could have been meant, so that whoever asked can see it, and overrule it.
"""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import typing
from collections.abc import Iterator
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.boundary.beliefs import BelievedWorld
from kr_systems.knowledge_systems.frames.frame_classes.designators import Bindings, Designator, Having
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item, Vessel
from kr_systems.knowledge_systems.frames.frame_classes.naming import is_a_sort_of
from kr_systems.knowledge_systems.frames.frame_classes.scenes import Scene
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.wording import FILLED_WITH, HOW_MANY, Wording
from kr_systems.knowledge_systems.frames.mind.memory import Memory


class Certainty(enum.Enum):
    """How a thing in a frame relates to the believed world."""

    GIVEN = "given"
    """Whoever uses the generator said which one it is."""
    ONLY = "the only one"
    CHOSEN = "chosen"
    """Several would do, and one was taken for the stated reason."""
    AMBIGUOUS = "ambiguous"
    """One of them was meant, and it is not clear which.  The one named is a guess."""
    OPEN = "open"
    """Several are equally usual, and none was chosen.  The one named only stands in for them, so that the frame is whole."""
    DOUBTFUL = "doubtful"
    """It may not even be of the right kind."""
    ASSUMED = "assumed"
    """Nothing in the believed world matches.  The thing is there only because the frame expects it."""


@dataclass(frozen=True, kw_only=True)
class Grounding:
    """What was decided about one thing."""

    entity: str | None
    """The name that the caller has for it."""
    certainty: Certainty
    reason: str
    others: tuple[str, ...] = ()
    """What else it could have been."""

    def __str__(self) -> str:
        others = f" It could also be {', '.join(self.others)}." if self.others else ""
        return f"{self.entity or 'nothing'} ({self.certainty.value}): {self.reason}{others}"


@dataclass(frozen=True, kw_only=True)
class Preference:
    """One way to choose among several things of a kind."""

    reason: str
    settles: bool
    """Whether it tells which one is meant.  Otherwise it only says which one is handiest."""
    holds: typing.Callable[[Grounder, str, str | None], bool]
    """Given an individual, and the place where the thing is said to be."""


PREFERENCES = (
    Preference(
        reason="the others are broken",
        settles=True,
        holds=lambda grounder, name, stated: not grounder.scene.things[name].is_broken,
    ),
    Preference(
        reason="of the others it is less certain that they are one",
        settles=True,
        holds=lambda grounder, name, stated: not grounder.scene.things[name].is_doubtful,
    ),
    Preference(
        reason="the others were hardly seen",
        settles=False,
        holds=lambda grounder, name, stated: (
            grounder.scene.things[name].confidence >= grounder.knowledge.settings.believing.well_enough
        ),
    ),
    Preference(
        reason="it is in the hand",
        settles=True,
        holds=lambda grounder, name, stated: grounder.scene.place_of(name) is None,
    ),
    Preference(
        reason="it is where it was said to be",
        settles=True,
        holds=lambda grounder, name, stated: grounder.scene.place_of(name) == stated,
    ),
    Preference(
        reason="it is in front of the robot",
        settles=False,
        holds=lambda grounder, name, stated: grounder.scene.place_of(name) == grounder.world.robot_at,
    ),
)
"""Tried in this order.  A later one only counts among those that are equal so far."""


@dataclass(kw_only=True)
class Grounder:
    knowledge: KnowledgeBase
    world: BelievedWorld
    scene: Scene
    memory: Memory
    groundings: dict[Designator, Grounding] = field(default_factory=dict)
    places: dict[str, Grounding] = field(default_factory=dict)
    """Why a surface is meant, for every one that the input refers to."""
    _place_of: dict[Designator, str] = field(default_factory=dict)
    """Which surface was taken, where there was a choice."""
    _bindings: Bindings = field(default_factory=Bindings)
    _pinned: set[Designator] = field(default_factory=set)

    def start_over(self) -> None:
        """For a new input, in which "the cup" may be another one."""
        self.groundings, self._bindings, self._pinned = {}, Bindings(), set()
        self.places, self._place_of = {}, {}

    # Finding ---------------------------------------------------------------------------

    def ground(self, designator: Designator, stated: str | None = None) -> str | None:
        """
        The individual that is meant, chosen now if there is a choice.  That is settled then, until
        it is gone or turns out to be something else.

        :param stated: where it is said to be, if anybody said so.
        """
        if known := self._bindings.individual(designator):
            if known in self.scene.things and self.is_meant(known, designator):
                return known
            self.release(known)
        if stated and not self.scene.has_seen(stated):
            return None  # "the cup from the shelf" is not the one that happens to be here
        suitable = [name for name in self._fitting(designator) if not self._bindings.is_taken(name)]
        suitable = self._as_said(suitable, designator.having)
        if not suitable:
            return None
        chosen = min(suitable, key=lambda name: [not p.holds(self, name, stated) for p in PREFERENCES])
        self._bindings.bind(designator, chosen)
        others = tuple(name for name in suitable if name != chosen)
        found = self._explain(designator, chosen, others, stated)
        if unseen := [slot for slot, _ in designator.having if slot not in {HOW_MANY, *self._known_of(name=chosen)}]:
            found = dataclasses.replace(found, reason=f"{found.reason}, but nobody has seen its {' and '.join(unseen)}")
        self.groundings[designator] = found
        return chosen

    def _as_said(self, names: list[str], having: Having) -> list[str]:
        """Those that are seen to be as somebody says, or else those of which nothing speaks against it."""
        wanted = dict(having).get(FILLED_WITH)
        seen = {name: self._known_of(name=name, wanted=wanted) for name in names}
        having = tuple((slot, value) for slot, value in having if slot != HOW_MANY)
        fitting = [name for name in names if all(seen[name].get(slot, value) == value for slot, value in having)]
        certain = [name for name in fitting if all(slot in seen[name] for slot, _ in having)]
        return certain or fitting

    def _known_of(self, *, name: str, wanted: Value | None = None) -> dict[str, Value]:
        """
        What was seen of an individual, and what is in it if it was named after that.

        :param wanted: what somebody says is in it, which is also right if it is less exact: a drink for milk.
        """
        if (inside := self.contents(name=name)) is None:
            return self.memory.latest(name)
        is_it = wanted is not None and self.knowledge.is_kind_of(inside, wanted)
        return self.memory.latest(name) | {FILLED_WITH: wanted if is_it else inside}

    def contents(self, *, name: str) -> str | None:
        """The substance in an individual, if that is what it was named after."""
        return Wording(knowledge=self.knowledge).substance(category=self.world.called(name))

    def _fitting(self, designator: Designator) -> list[str]:
        """Those of its kind.  Any vessel with cereal in it is whatever that is in, also if that is a box."""
        found, wanted = self.seen(designator.kind), dict(designator.having).get(FILLED_WITH)
        if wanted is None or designator.kind != Vessel.__name__:
            return found
        others = (name for name in self.scene.things if name not in found)
        return found + [name for name in others if self._known_of(name=name, wanted=wanted).get(FILLED_WITH) == wanted]

    def grounding(self, designator: Designator) -> Grounding:
        """What was decided about a thing, or that nothing in the world matches it."""
        entity = self._bindings.individual(designator)
        if entity and designator in self.groundings:
            return self.groundings[designator]
        if entity:
            return Grounding(entity=entity, certainty=Certainty.CHOSEN, reason="this very one is to be moved")
        reason = f"no {designator.kind} is known in this world"
        if known := self.seen(designator.kind):
            is_other = not self._as_said(known, designator.having)
            what = "is as it is said to be" if is_other else "is not needed for something else"
            reason = f"no {designator.kind} is known that {what}"
        return Grounding(entity=None, certainty=Certainty.ASSUMED, reason=reason)

    def _explain(self, designator: Designator, chosen: str, others: tuple[str, ...], stated: str | None) -> Grounding:
        if self.scene.things[chosen].is_doubtful:
            reason = f"it was not recognised with certainty as a {designator.kind}"
            return Grounding(entity=chosen, certainty=Certainty.DOUBTFUL, reason=reason, others=others)
        if chosen in self._called(designator.kind):
            reason = f"there is no other {designator.kind}, and a {self.scene.things[chosen].kind} is one by its name"
            return Grounding(entity=chosen, certainty=Certainty.CHOSEN, reason=reason, others=others)
        if not others:
            reason = f"there is no other {designator.kind}"
            return Grounding(entity=chosen, certainty=Certainty.ONLY, reason=reason)
        rivals = list(others)
        reason, is_settled = "nothing tells them apart", False
        for preference in PREFERENCES:
            left = [name for name in rivals if preference.holds(self, name, stated)]
            if preference.holds(self, chosen, stated) and len(left) < len(rivals):
                reason, is_settled = preference.reason, preference.settles and not left
                rivals = left
            if not rivals:
                break
        if rivals:
            reason, is_settled = "nothing tells it apart from " + " and ".join(rivals), False
        unclear = designator.is_definite and not is_settled
        certainty = Certainty.AMBIGUOUS if unclear else Certainty.CHOSEN
        return Grounding(entity=chosen, certainty=certainty, reason=reason, others=others)

    # Surfaces --------------------------------------------------------------------------

    def place(self, designator: Designator, matches: list[str], holding: str | None = None) -> str:
        """
        The surface that is meant, of those that a name fits.  It stays the same for the whole input.

        :param holding: a kind of thing that is said to be there.
        """
        if (known := self._place_of.get(designator)) in self.world.surfaces:
            return known
        if len(matches) == 1:
            self.name_place(matches[0], designator.kind)
            return matches[0]
        having = self.places_with(holding, matches) if holding else []
        here = self.world.robot_at
        chosen = min(having or matches, key=lambda m: (not self.scene.room.get(m, True), m != here))
        if len(having) == 1:
            certainty, reason = Certainty.CHOSEN, f"of these, only it has a {holding}"
        elif designator.is_definite:
            certainty, reason = Certainty.AMBIGUOUS, f"{designator.kind} fits all of them"
        else:
            certainty, reason = Certainty.CHOSEN, f"any {designator.kind} would do"
        self._place_of[designator] = chosen
        others = tuple(self.world.entity_of(m) for m in matches if m != chosen)
        self.places[chosen] = Grounding(
            entity=self.world.entity_of(chosen), certainty=certainty, reason=reason, others=others
        )
        return chosen

    def places_with(self, kind: str, places: list[str]) -> list[str]:
        """Those of the places where something of a kind is."""
        return [place for place in places if any(self.scene.place_of(name) == place for name in self.seen(kind))]

    def name_place(self, name: str, word: str) -> None:
        """The input calls a surface by a word that fits no other."""
        if self._rivals(name):
            reason = f"{word} fits no other"
            entity = self.world.entity_of(name)
            self.places.setdefault(name, Grounding(entity=entity, certainty=Certainty.CHOSEN, reason=reason))

    def pin_place(self, designator: Designator, name: str) -> None:
        if before := self._place_of.get(designator):
            self.places.pop(before, None)
        self._place_of[designator] = name
        self.places[name] = Grounding(
            entity=self.world.entity_of(name), certainty=Certainty.GIVEN, reason="somebody said so"
        )

    def place_grounding(self, name: str) -> Grounding:
        """Why a surface in a frame is this one, and not another of its kind."""
        if name not in self.world.surfaces:
            return Grounding(entity=None, certainty=Certainty.ASSUMED, reason="there is none on the map")
        if name in self.places:
            return self.places[name]
        kind, entity = self.world.kinds[name], self.world.entity_of(name)
        if self.world.is_assumed:
            return Grounding(entity=None, certainty=Certainty.ASSUMED, reason="such a room usually has one")
        rivals = self._rivals(name)
        if not rivals:
            return Grounding(entity=entity, certainty=Certainty.ONLY, reason=f"there is no other {kind}")
        there = next((n for n in self._bindings.individuals.values() if self.scene.place_of(n) == name), None)
        if there:
            reason = f"{there} is there"
        elif name == self.world.robot_at:
            reason = "the robot is there"
        else:
            reason = f"a default says only {kind}, and this one was taken for it"
        others = tuple(map(self.world.entity_of, rivals))
        return Grounding(entity=entity, certainty=Certainty.CHOSEN, reason=reason, others=others)

    def _rivals(self, name: str) -> list[str]:
        """Other surfaces of the same kind."""
        kinds = self.world.kinds
        return [other for other in self.world.surfaces if other != name and kinds[other] == kinds.get(name)]

    # Deciding from outside -------------------------------------------------------------

    def pin(self, designator: Designator, entity: str) -> None:
        """Somebody says which one it is, and so it is, whatever kind it seems to be."""
        if before := self._bindings.designator(entity):
            self.unbind(before)
        self._bindings.bind(designator, entity)
        self._pinned.add(designator)
        self.groundings[designator] = Grounding(entity=entity, certainty=Certainty.GIVEN, reason="somebody said so")

    def bind(self, designator: Designator, individual: str) -> None:
        self._bindings.bind(designator, individual)

    def claim(self, claims: dict[Designator, str]) -> None:
        """Take over which individual could be what an end state wants.  Any of its kind would do."""
        pinned = {d: name for d in self._pinned if (name := self._bindings.individual(d))}
        self._bindings.replace(claims | pinned)
        self.groundings = {d: g for d, g in self.groundings.items() if d in self._pinned}
        for designator, name in claims.items():
            if designator not in self._pinned:
                reason = "any of its kind would do"
                self.groundings[designator] = Grounding(entity=name, certainty=Certainty.CHOSEN, reason=reason)

    def unbind(self, designator: Designator) -> None:
        if name := self._bindings.individual(designator):
            self.release(name)

    def release(self, name: str) -> None:
        """An individual is gone or no longer meant, so what it stood for may be another one."""
        if designator := self._bindings.designator(name):
            self.groundings.pop(designator, None)
            self._pinned.discard(designator)
        self._bindings.release(name)

    @contextlib.contextmanager
    def trying_out(self) -> Iterator[None]:
        """Whatever is decided meanwhile is forgotten afterwards."""
        before = dict(self.groundings), dict(self._bindings.individuals), set(self._pinned)
        places = dict(self.places), dict(self._place_of)
        try:
            yield
        finally:
            self.groundings, individuals, self._pinned = before
            self._bindings.replace(individuals)
            self.places, self._place_of = places

    # Asking ----------------------------------------------------------------------------

    def seen(self, kind: str) -> list[str]:
        """
        Every individual of a kind that is known, wherever it is now.  If there is none, those whose name says that they
        are one: "the carton" is the milk carton, although nobody said that this is a kind of carton.
        """
        exact = [name for name, where in self.scene.things.items() if where.kind == kind]
        if exact or not self.knowledge.knows(kind):
            return exact
        special = [name for name, where in self.scene.things.items() if self.knowledge.is_kind_of(where.kind, kind)]
        return special or self._called(kind)

    def _called(self, kind: str) -> list[str]:
        """The individuals that are one by their name, and not by what is known of them."""
        return [
            name
            for name, where in self.scene.things.items()
            if is_a_sort_of(where.kind, kind) and self._can_be_related(where.kind, kind)
        ]

    def _can_be_related(self, one: str, other: str) -> bool:
        """Whether two kinds have a family in common, or one of them has none yet.  A hot dog is not a dog."""
        if self.knowledge.is_kind_of(one, other):
            return False  # it is known to be one, so the name says nothing new
        first, second = self.knowledge.kind(one), self.knowledge.kind(other)
        shared = next(family for family in first.__mro__ if issubclass(second, family))
        return shared not in (Entity, Item) or Item in (first.__base__, second.__base__)

    def is_meant(self, name: str, designator: Designator) -> bool:
        if designator.is_fixed or designator in self._pinned:
            return True
        return name in self._fitting(designator) or self.memory.kind_of(name) == designator.kind

    def is_taken(self, name: str) -> bool:
        return self._bindings.is_taken(name)

    def designator(self, name: str) -> Designator | None:
        return self._bindings.designator(name)
