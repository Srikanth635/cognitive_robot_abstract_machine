"""
Making a frame out of the nearest one, if nothing that is known explains what is seen.  Once or twice may be
chance.  If something of the same sort is seen a third time, the frame that came closest is copied, what was
different every time is changed, and it is kept as a frame of its own.
"""

from __future__ import annotations

import dataclasses
import itertools
import re
import typing
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.entities import Item, Person
from kr_systems.knowledge_systems.frames.frame_classes.generated import NewSlot
from kr_systems.knowledge_systems.frames.frame_classes.situations import Situation, SituationDescription, Terminal
from kr_systems.knowledge_systems.frames.knowledge.checks import check_situation
from kr_systems.knowledge_systems.frames.knowledge.situating import Sign, SituationFit, SituationMatcher, Survey

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase

DERIVED = "derived"


@dataclass(frozen=True, kw_only=True)
class Visit:
    """When and where something was seen.  Without a visit, nobody can tell two occasions in a room apart."""

    context: str
    visit: str | None

    def is_another_than(self, other: Visit) -> bool:
        return self != other


@dataclass(frozen=True, kw_only=True)
class OddSituation:
    """A room in which something was going on that no frame explained."""

    occasion: Visit
    signs: tuple[Sign, ...]
    """What was out of the ordinary."""
    nearest: str | None = None
    """The frame that came closest."""
    misfits: tuple[str, ...] = ()
    """The terminals of that frame that were not as they should be."""


def common_kind(knowledge: KnowledgeBase, one: str, other: str) -> str | None:
    """The most special kind that both are."""
    if one == other:
        return one
    if not knowledge.knows(one) or not knowledge.knows(other):
        return None
    its = knowledge.kind(other).lineage()
    return next((kind.__name__ for kind in knowledge.kind(one).lineage() if kind in its), None)


@dataclass(kw_only=True)
class SituationAdapter:
    knowledge: KnowledgeBase
    matcher: SituationMatcher

    def odd(self, survey: Survey, occasion: Visit) -> OddSituation:
        """What there is to remember of a room that nothing explains."""
        nearest = self.matcher.nearest(survey)
        return OddSituation(
            occasion=occasion,
            signs=self._signs(clue.sign for clue in survey.clues if clue.sign),
            nearest=nearest.kind if nearest else None,
            misfits=tuple(difference.slot for difference in nearest.differences) if nearest else (),
        )

    def adapt(self, odd: OddSituation, survey: Survey) -> SituationDescription | None:
        """A frame for it, if something of the same sort was seen often enough before."""
        alike, common = [], odd.signs
        for earlier in reversed(self.knowledge.odd_situations):
            shared = self._common(earlier.signs, common)
            is_another = earlier.occasion.is_another_than(odd.occasion)
            if is_another and self._is_much_the_same(shared, earlier.signs, odd.signs):
                alike.append(earlier)
                common = shared
            if len(alike) == self.knowledge.settings.adapting.times - 1:
                break
        else:
            return None
        for description in self._attempts(alike, odd, common, survey):
            if not check_situation(self.knowledge, description) and self.matcher.would_fit(description, survey):
                return description
        return None

    # What both have in common ----------------------------------------------------------

    def _signs(self, signs: Iterable[Sign]) -> tuple[Sign, ...]:
        """One for all things that show the same in the same place, whatever they are."""
        found: dict[tuple[str | None, str | None, str | None], Sign] = {}
        for sign in signs:
            key = (sign.slot, sign.place, None if sign.slot else sign.kind)
            if key in found:
                sign = dataclasses.replace(sign, kind=common_kind(self.knowledge, found[key].kind, sign.kind))
            found[key] = sign
        return tuple(found.values())

    def _common(self, ones: tuple[Sign, ...], others: tuple[Sign, ...]) -> tuple[Sign, ...]:
        found, left = [], list(others)
        for one in ones:
            for other in left:
                if shared := self._shared(one, other):
                    found.append(shared)
                    left.remove(other)
                    break
        return tuple(found)

    def _is_much_the_same(self, common: tuple[Sign, ...], *all_signs: tuple[Sign, ...]) -> bool:
        shared, *totals = (sum(sign.weight for sign in signs) for signs in (common, *all_signs))
        return shared >= max(
            self.knowledge.settings.adapting.enough,
            *(self.knowledge.settings.adapting.most * total for total in totals),
        )

    def _shared(self, one: Sign, other: Sign) -> Sign | None:
        """What two signs both say, or None if that is nothing worth mentioning."""
        place = related_kind(self.knowledge, one.place, other.place) if one.place and other.place else None
        if one.slot != other.slot or place is None and (one.place or other.place):
            return None  # that something was used somewhere says little
        if one.slot is None and Person.__name__ not in (one.kind, other.kind):  # so the kind and the place are all
            kind = related_kind(self.knowledge, one.kind, other.kind)
            return dataclasses.replace(one, kind=kind, place=place) if kind else None
        kind = common_kind(self.knowledge, one.kind, other.kind)
        if kind is None or not self.knowledge.is_kind_of(kind, Item.__name__) and kind != Person.__name__:
            return None
        return dataclasses.replace(one, kind=kind, place=place)

    # The new frame ---------------------------------------------------------------------

    def _attempts(
        self, alike: list[OddSituation], odd: OddSituation, common: tuple[Sign, ...], survey: Survey
    ) -> Iterator[SituationDescription]:
        """The nearest frame, changed as little as possible, and then one made of nothing but the clues."""
        if odd.nearest and all((e.nearest, set(e.misfits)) == (odd.nearest, set(odd.misfits)) for e in alike):
            yield self._like(self.knowledge.situation(odd.nearest), odd.misfits, common, survey)
        if len(common) < 2:
            return  # somebody at the shelf is not much of a situation
        terminals = tuple(self._terminal(sign) for sign in common)
        yield SituationDescription(
            name=self._name(
                "And".join(_camel(t.name) for t in terminals[: self.knowledge.settings.adapting.most_named])
            ),
            summary=_sentence(f"{t.if_filled}" for t in terminals),
            new_slots=_slots_for(self.knowledge, common),
            terminals=terminals,
            origin=DERIVED,
        )

    def _like(
        self, nearest: type[Situation], misfits: tuple[str, ...], common: tuple[Sign, ...], survey: Survey
    ) -> SituationDescription:
        """
        If something is only there as well, it is a special case of the nearest frame.  If something is the
        other way round, it is not a case of it, and has to be a copy.
        """
        name = nearest.__name__
        added = tuple(self._terminal(sign) for sign in self._left_open(self.matcher.fit(name, survey), common))
        with_these = "And".join(
            _camel(terminal.name) for terminal in added[: self.knowledge.settings.adapting.most_named]
        )
        if not misfits:
            return SituationDescription(
                name=self._name(f"{name}With{with_these}"),
                parent=name,
                summary=_sentence([f"like {name}, and", *(t.if_filled for t in added)], first=" "),
                new_slots=_slots_for(self.knowledge, common),
                terminals=added,
                origin=DERIVED,
            )
        slots = self.knowledge.slots(nearest, self.matcher.context)
        copied = []
        for terminal in nearest.terminals.values():
            expected, confidence = bool(slots[terminal.name].typical), slots[terminal.name].confidence
            if terminal.name in misfits:
                expected, confidence = not expected, self.knowledge.settings.adapting.at_first
            copied.append(dataclasses.replace(terminal, expected=expected, confidence=round(confidence, 2)))
        changed = [terminal for terminal in copied if terminal.name in misfits]
        what = "".join(f"{'With' if t.expected else 'Without'}{_camel(t.name)}" for t in changed)
        words = [f"like {name}, but", *(t.in_words(t.expected) for t in changed), *(t.if_filled for t in added)]
        described = nearest.lineage()[:-2]  # without Situation and Frame
        return SituationDescription(
            name=self._name(f"{name}{what}{f'And{with_these}' if added else ''}"),
            summary=_sentence(words, first=" "),
            new_slots=tuple(
                dict.fromkeys(
                    [
                        *(new for frame in described for new in frame.described_by.new_slots),
                        *_slots_for(self.knowledge, common),
                    ]
                )
            ),
            terminals=(*copied, *added),
            relations=nearest.relations,
            origin=DERIVED,
        )

    def _left_open(self, fit: SituationFit, common: tuple[Sign, ...]) -> tuple[Sign, ...]:
        """What all the rooms had, and the nearest frame has no place for."""
        open_signs = self._signs(clue.sign for clue in fit.unexplained if clue.sign)
        return self._common(common, open_signs)

    def _terminal(self, sign: Sign) -> Terminal:
        where = f"on the {_words(sign.place)}" if sign.place else "somewhere"
        if sign.kind == Person.__name__:
            name, filled, empty = "somebody", "somebody is", "nobody is"
            where = where.replace("on the", "at the").replace("somewhere", "around")
        else:
            name = f"{sign.slot} {_words(sign.kind)}" if sign.slot else _words(sign.kind)
            article = "an" if name[0] in "aeio" else "a"
            filled, empty = f"there is {article} {name}", f"there is no {name}"
        return Terminal(
            name=re.sub(r"\W+", "_", f"{name} {where}".replace(" the ", " ")),
            kind=sign.kind,
            place=sign.place,
            given=f"target.{sign.slot} == True" if sign.slot else None,
            confidence=self.knowledge.settings.adapting.at_first,
            if_filled=f"{filled} {where}",
            if_empty=f"{empty} {where}",
        )

    def _name(self, wanted: str) -> str:
        return unused(wanted, self.knowledge.situations)


def unused(wanted: str, taken: typing.Container[str]) -> str:
    names = itertools.chain([wanted], (f"{wanted}{number}" for number in itertools.count(2)))
    return next(name for name in names if name not in taken)


def _slots_for(knowledge: KnowledgeBase, signs: Iterable[Sign]) -> tuple[NewSlot, ...]:
    slots = dict.fromkeys(sign.slot for sign in signs if sign.slot)
    return tuple(new for name in slots if (new := knowledge.new_slot(name)))


def _camel(name: str) -> str:
    return "".join(part[:1].upper() + part[1:] for part in name.split("_"))


def _words(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|_", " ", name).lower()


def _sentence(parts: Iterable[str], first: str = ", and ") -> str:
    """A sentence out of clauses.  What comes after the first one may be joined to it in another way."""
    head, *rest = parts
    text = head + (first if rest else "") + ", and ".join(rest)
    return f"{text[:1].upper()}{text[1:]}."


def related_kind(knowledge: KnowledgeBase, one: str, other: str) -> str | None:
    """The more general of two kinds, if one is a special case of the other."""
    common = common_kind(knowledge, one, other)
    return common if common in (one, other) else None
