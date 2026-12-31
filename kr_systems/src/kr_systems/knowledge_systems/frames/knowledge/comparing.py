"""
What is known of similar things, for holding a value against it.  Everything that a person wrote or that was observed counts, also
what is only on file and was never needed so far.  What a language model said does not, since one false fact must not speak for
the next.
"""

from __future__ import annotations

import dataclasses
import math
import typing
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cached_property

from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value
from kr_systems.knowledge_systems.frames.knowledge.defaults import A_GUESS
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Default, Description, Origin
from kr_systems.knowledge_systems.frames.knowledge.likelihood import material_frame
from kr_systems.knowledge_systems.frames.knowledge.physics import physics_of
from kr_systems.knowledge_systems.frames.knowledge.trust import Trust

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase

SIZES = ("width", "height", "length")
SMOOTHING = 3.0
"""How many members of a family what is usual of the next wider one is worth."""
SECOND_BEST = 0.5
"""How much a place counts where something is only kept if its usual place is not there."""


@dataclass(kw_only=True, eq=False)
class Peer:
    """Another frame, with what can be relied on of what it says."""

    name: str
    families: tuple[str, ...]
    """The frame itself and what is above it, the closest first."""
    tell: typing.Callable[[], dict[str, Default]]
    """Works out what it says, which is only done for those that something is compared with."""

    @cached_property
    def says(self) -> dict[str, Default]:
        return self.tell()

    def number(self, slot: str) -> float | None:
        said = self.says.get(slot)
        return said.value if said and _is_number(said.value) and said.value > 0 else None

    def words(self, slot: str) -> dict[str, float]:
        """What it has in a slot, usually or now and then."""
        said = self.says.get(slot)
        found = {said.value: 1.0} | {other: 1.0 for other, _ in said.others} if said else {}
        return {word: counts for word, counts in found.items() if isinstance(word, str)}


@dataclass(frozen=True, kw_only=True)
class Usual:
    """How often other things have some word in a slot."""

    chance: float
    family: str
    """The closest family that says something of the slot, or that says nothing although wider ones do."""
    instead: tuple[str, ...]
    """What its members have."""
    is_unheard_of: bool
    """Nothing at all has that.  It may only be new."""
    silent: int = 0
    """How many there are in the closest family of which none has anything in the slot."""


class Peers:
    """All frames that something can be compared with."""

    def __init__(self, knowledge: KnowledgeBase):
        self._knowledge = knowledge
        self._library = knowledge.describer.by_heart()
        self._met: dict[str, Peer] = {}
        for kind in (*knowledge.kinds, *knowledge.actions):
            self._met[kind.__name__] = Peer(
                name=kind.__name__,
                families=tuple(above.__name__ for above in kind.lineage()),
                tell=lambda kind=kind: dict(self._reliable(kind)),
            )
        for name in self._library.kind_names if self._library else ():
            self._on_file(name)

    def _reliable(self, kind: type[Frame]) -> Iterator[tuple[str, Default]]:
        """What a kind that was met says for certain things of its sort, and not only so that there is some value."""
        for name, slot in self._knowledge.slots(kind).items():
            if slot.typical is None or slot.transient or slot.is_part or slot.confidence <= A_GUESS:
                continue
            if self._knowledge.trust(kind, name) not in (None, Trust.CONFIRMED):
                continue
            yield name, _as_default(slot)

    def _on_file(self, name: str) -> Peer | None:
        """What was written down of something that nobody has spoken of yet, with what it inherits."""
        if name in self._met or self._library is None:
            return self._met.get(name)
        written: Description | None = self._library.on_file(name)
        above = self._on_file(written.parent) if written else None
        if above is None:
            return None
        own = {} if written.origin is Origin.MODEL else written.defaults | {
            trait.name: Default(value=trait.value, confidence=trait.confidence, least=trait.least, most=trait.most)
            for trait in written.traits
        }  # fmt: skip
        self._met[name] = Peer(name=name, families=(name, *above.families), tell=lambda: above.says | own)
        return self._met[name]

    def get(self, name: str) -> Peer | None:
        return self._met.get(name)

    def families_of(self, name: str) -> tuple[str, ...]:
        return self._met[name].families if name in self._met else (name,)

    def others(self, frame: type[Frame]) -> Iterator[tuple[str, list[Peer]]]:
        """
        Those of the same family, its parent among them, and then of each wider one.  Without the frame itself, what is below it, and
        the wider families as such, which only say in general what their members say.
        """
        lineage = [above.__name__ for above in frame.lineage()]
        for general in frame.lineage()[1:]:
            if general in (Entity, Action, Frame):
                return
            yield (
                general.__name__,
                [
                    peer
                    for peer in self._met.values()
                    if general.__name__ in peer.families
                    and lineage[0] not in peer.families
                    and peer.name not in lineage[2:]
                ],
            )

    def like_it(self, frame: type[Frame], form: Value | None) -> list[Peer]:
        """Everything of the same form, whatever family it is in."""
        lineage = {above.__name__ for above in frame.lineage()}
        return [
            peer
            for peer in self._met.values()
            if form in peer.words("form") and peer.name not in lineage and frame.__name__ not in peer.families
        ]

    def how_usual(self, frame: type[Frame], slot: str, word: str) -> Usual | None:
        """
        How often things like this have such a word in a slot.  The fewer of a family there are, the more the wider ones count.  None if
        nothing can be said.
        """
        chance, usual, is_heard_of = 0.0, None, False
        for family, peers in reversed(list(self.others(frame))):
            said = [words for peer in peers if (words := self._words(peer, slot))]
            if not said:
                if usual and not usual.silent:
                    usual = dataclasses.replace(usual, silent=len(peers), family=family)
                continue
            alike = sum(self._counts(slot, word, words) for words in said)
            is_heard_of = is_heard_of or alike > 0
            wider = chance if usual else alike / len(said)
            chance = (alike + SMOOTHING * wider) / (len(said) + SMOOTHING)
            instead = tuple(dict.fromkeys(str(other) for words in said for other in words))
            usual = Usual(chance=chance, family=family, instead=instead, is_unheard_of=not is_heard_of)
        return usual

    def _counts(self, slot: str, word: str, words: dict[str, float]) -> float:
        return max((counts for other, counts in words.items() if self._is_alike(slot, word, other)), default=0.0)

    def share_of_solid(self, peer: Peer) -> float | None:
        material = next(iter(peer.words("material")), None)
        return share_of_solid(self._knowledge, peer.number("weight"), [peer.number(s) for s in SIZES], material)

    def _words(self, peer: Peer, slot: str) -> dict[str, float]:
        words = peer.words(slot)
        if words and slot == "location" and self._library:
            for place, _ in self._library.other_places(self._knowledge, peer.name, tuple(words)):
                words.setdefault(place, SECOND_BEST)
        return words

    def _is_alike(self, slot: str, one: str, other: str) -> bool:
        """The same, or for a place, one of which the other is a special case."""
        if one == other:
            return True
        return slot == "location" and (one in self.families_of(other) or other in self.families_of(one))


def share_of_solid(
    knowledge: KnowledgeBase, weight: float | None, sizes: Iterable[float | None], material: Value | None
) -> float | None:
    """None if one of these is not known.  What is not known to be of some material is compared with water."""
    sizes = list(sizes)
    if weight is None or None in sizes:
        return None
    return weight / (density(knowledge, material) or 1.0) / (math.prod(sizes) / 1e6)


def density(knowledge: KnowledgeBase, material: Value | None) -> float | None:
    """In kg per litre."""
    known = material_frame(knowledge, material) if isinstance(material, str) else None
    value, _ = physics_of(known).get("density", (None, 0.0)) if known else (None, 0.0)
    return value if isinstance(value, float) else None


def _as_default(slot: Slot) -> Default:
    least, most = slot.usual_range or (None, None)
    return Default(value=slot.typical, confidence=slot.confidence, others=slot.alternatives, least=least, most=most)


def _is_number(value: Value | None) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)
