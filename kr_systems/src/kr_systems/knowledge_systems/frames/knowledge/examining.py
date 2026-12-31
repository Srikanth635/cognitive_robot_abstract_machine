"""
Going through what a model said of a frame, check after check, before anything rests on it.  Most need no
model.  For the last two it is asked again, in other words and in the part of somebody who doubts it.
"""

from __future__ import annotations

import abc
import dataclasses
import datetime
import enum
import math
import typing
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.entities import Food, Substance, Vessel
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.looks import PROPORTIONS
from kr_systems.knowledge_systems.frames.frame_classes.materials import Material
from kr_systems.knowledge_systems.frames.frame_classes.naming import is_a_sort_of
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value
from kr_systems.knowledge_systems.frames.knowledge.comparing import SIZES, Peer, Peers, density, share_of_solid
from kr_systems.knowledge_systems.frames.knowledge.expected import CUTS, EXPECTED, FOR_USE_ONLY, IN_GENERAL
from kr_systems.knowledge_systems.frames.knowledge.likelihood import material_frame
from kr_systems.knowledge_systems.frames.knowledge.physics import physics_of
from kr_systems.knowledge_systems.frames.knowledge.placing import SWEEPING
from kr_systems.knowledge_systems.frames.knowledge.plausibility import HEAVIEST, impossible, impossible_together
from kr_systems.knowledge_systems.frames.knowledge.trust import RISKY, Claim, Trust, is_careful, is_careless

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase


FOLLOWS_FROM: dict[str, tuple[str, bool]] = {
    "flammable": ("burns", False),
    "heat_resistant": ("burns", True),
    "fragile": ("brittle", False),
    "absorbent": ("soaks_up_water", False),
    "waterproof": ("soaks_up_water", True),
    "soft": ("hard", True),
}
"""Properties of things that are those of their material under another name, or, if true, the opposite of one."""
FULL = 1.1
"""In kg per litre.  What is usually in a vessel is hardly heavier than water."""
SPARE = 1.3
"""How much heavier something may be than its material alone, since it may have parts of another one."""


GROWN = (Food, Substance)
"""What has the colour that it has by nature."""
COMPARED_WORDS = ("location", "material", "form", "kept_in", "texture", "open_at", "colour")
"""The slots with a word of which it means something if no relative has it."""
VARIED = ("colour", "form", "texture")
"""Those that differ so much within a family that a rare one is hardly ever wrong for that."""


@dataclass(frozen=True, kw_only=True)
class Odd:
    """Something that is not as with other things."""

    why: str
    is_slight: bool = False
    """It may well be so, and only a person should look at it."""


class Way(enum.Enum):
    """How a fact is asked for once more.  Whoever only made it up will hardly hit the same value three times."""

    OPENLY = "openly"
    AS_A_RANGE = "as a range"
    BY_COMPARISON = "by comparison"


@dataclass(kw_only=True)
class Case:
    """Everything that was said of one frame at once."""

    knowledge: KnowledgeBase
    frame: type[Frame]
    claims: dict[str, Claim]
    peers: Peers
    """What it can be held against."""
    refused: dict[str, Claim] = field(default_factory=dict)
    """What was said as well, and has met with an objection since."""

    def value(self, slot: str) -> Value | None:
        """What was said, or else what is usual for such things."""
        if slot in self.claims:
            return self.claims[slot].value
        known = self.knowledge.slots(self.frame).get(slot)
        return known.typical if known else None

    @property
    def materials(self) -> list[tuple[str, type[Material]]]:
        """
        What it may be made of.  If what was said of that is odd, it may still be right, so that both this and what is usual for such
        things come into question.
        """
        claim = self.refused.get("material") or self.knowledge.claim(self.frame.__name__, "material")
        said = [claim.value] if claim and claim.objection else []
        words = [word for word in dict.fromkeys([*said, self.value("material")]) if isinstance(word, str)]
        frames = ((word, material_frame(self.knowledge, word)) for word in words)
        return [(word, frame) for word, frame in frames if frame]

    def number(self, slot: str) -> float | None:
        value = self.value(slot)
        return value if isinstance(value, float) and value > 0 else None

    def share_of_solid(self) -> float | None:
        """What it weighs, divided by what it would if the box that it fits in were full of what it is made of."""
        sizes = [self.number(name) for name in SIZES]
        return share_of_solid(self.knowledge, self.number("weight"), sizes, self.value("material"))


class Check(abc.ABC):
    """One reason to doubt a claim."""

    name: typing.ClassVar[str]

    @abc.abstractmethod
    def objections(self, case: Case) -> dict[str, str] | None:
        """What speaks against which slots.  None if it could not be checked, because nobody can be asked."""

    def doubts(self, case: Case) -> dict[str, str]:
        """What is only a little odd, so that a person should look at it when there is time."""
        return {}


class IsPossible(Check):
    """Neither the value itself nor what goes together is out of this world."""

    name = "possible"

    def objections(self, case: Case) -> dict[str, str]:
        found = {
            slot: problem
            for slot, claim in case.claims.items()
            if (problem := impossible(slot, claim.value, claim.unit, case.frame))
        }
        together = {slot: case.value(slot) for slot in ("width", "height", "length", "weight")}
        if "weight" in case.claims and "weight" not in found and (problem := impossible_together(together)):
            found["weight"] = problem
        return found


class Comparison(Check):
    """Holds each claim against what is known of other things.  The same thing can be odd, or only a little."""

    def objections(self, case: Case) -> dict[str, str]:
        return {slot: odd.why for slot, odd in self._found(case).items() if not odd.is_slight}

    def doubts(self, case: Case) -> dict[str, str]:
        return {slot: odd.why for slot, odd in self._found(case).items() if odd.is_slight}

    def _found(self, case: Case) -> dict[str, Odd]:
        """What is odd, though less so if somebody gave a reason for it."""
        found = {}
        for slot, claim in case.claims.items():
            if odd := self.compare(case, claim):
                found[slot] = dataclasses.replace(odd, is_slight=odd.is_slight or bool(claim.because))
        return found

    @abc.abstractmethod
    def compare(self, case: Case, claim: Claim) -> Odd | None:
        """What is odd about one claim, or None."""


class FitsFamily(Comparison):
    """It is not far from what is known of its relatives, its parent among them.  If it is, there has to be a reason."""

    name = "like its relatives"

    def compare(self, case: Case, claim: Claim) -> Odd | None:
        if isinstance(claim.value, bool):
            return self._yes_or_no(case, claim)
        if isinstance(claim.value, float):
            return self._number(case, claim)
        return self._word(case, claim)

    def _number(self, case: Case, claim: Claim) -> Odd | None:
        """Whether it is far from all of them.  A weight is compared for things of the same size and material."""
        settings, slot = case.knowledge.settings.trusting, claim.slot
        mine = case.share_of_solid() if slot == "weight" else None
        measured = (lambda peer: case.peers.share_of_solid(peer)) if mine else (lambda peer: peer.number(slot))
        family, known = self._nearest(case, measured)
        if not known or claim.value <= 0:
            return None
        value = mine or claim.value
        is_enough = len(known) >= settings.family
        far = settings.far_in_size if is_enough and slot in SIZES else settings.far
        least, most = min(known), max(known)
        times = max(least / value, value / most)
        if times <= (settings.rather_far if is_enough else far):
            return None
        shown = Slot(unit=claim.unit).describe
        if mine:
            as_heavy = f"{'less' if value < least else 'more'} than any of its relatives"
            why = f"for its size it weighs {_rounded(times):g} times {as_heavy} ({family})"
        elif least == most:
            why = f"its relatives have {shown(least)} ({family})"
        else:
            why = f"its relatives have {shown(least)} to {shown(most)} ({family})"
        # One value for all is only what was supposed for the whole family.  For how large and heavy things are it still says enough.
        is_one_default = least == most and (len(known) > 1 or slot not in (*SIZES, "weight", "capacity"))
        return Odd(why=why, is_slight=times <= far or is_one_default)

    @staticmethod
    def _nearest(case: Case, measured: typing.Callable[[Peer], float | None]) -> tuple[str, list[float]]:
        """The numbers of the closest family of which enough are known, or else of the widest one."""
        found: tuple[str, list[float]] = "", []
        for family, peers in case.peers.others(case.frame):
            numbers = [number for peer in peers if (number := measured(peer))]
            if numbers:
                found = family, numbers
            if len(numbers) >= case.knowledge.settings.trusting.family:
                break
        return found

    def _yes_or_no(self, case: Case, claim: Claim) -> Odd | None:
        """The closest family that has something to say decides."""
        settings, name = case.knowledge.settings.trusting, case.frame.__name__
        if claim.slot == "sharp" and any(name == each or is_a_sort_of(name, each) for each in CUTS):
            return None if claim.value else Odd(why="by its name it is there to cut or prick")
        for family, peers in case.peers.others(case.frame):
            said = [peer.says[claim.slot] for peer in peers if claim.slot in peer.says]
            known = [each for each in said if isinstance(each.value, bool)]
            if family not in SWEEPING and any(each.value is claim.value for each in known):
                return None  # it would not be the only one
            # What only a few mention is mentioned because the rest is otherwise.
            if known and len(known) >= len(peers) / 2 and all(each.value is not claim.value for each in known):
                if sum(each.confidence for each in known) / len(known) >= settings.unanimous:
                    why = f"for its relatives it is {str(not claim.value).lower()} ({family})"
                    return Odd(why=why, is_slight=len(known) < settings.family)
            if (usual := EXPECTED.get(family, {}).get(claim.slot)) is not None:
                if usual is claim.value:
                    return None
                is_vague = family in IN_GENERAL and (is_careful(claim.slot, claim.value) or self._has_no_family(case))
                return Odd(why=f"for nearly every {family} it is {str(usual).lower()}", is_slight=is_vague)
        return None

    @staticmethod
    def _has_no_family(case: Case) -> bool:
        """Whether nobody has said yet what sort of thing it is, so that it may well be something to eat."""
        return case.frame.lineage()[1].__name__ in IN_GENERAL

    @staticmethod
    def _word(case: Case, claim: Claim) -> Odd | None:
        """Whether its relatives have such a word at least now and then."""
        settings, slot, word = case.knowledge.settings.trusting, claim.slot, claim.value
        if slot not in COMPARED_WORDS:
            return None
        if slot == "colour":
            if not issubclass(case.frame, GROWN) or word in case.frame.__name__.lower():
                return None  # what people make has any colour
        if (usual := case.peers.how_usual(case.frame, slot, word)) is None:
            return None
        if slot == "location" and word in FOR_USE_ONLY and usual.chance < settings.doubtful_word:
            return Odd(why=f"{word} is a place for using things, and nothing like it is kept there")
        if usual.silent >= settings.large_family:
            return Odd(why=f"nothing else in the family {usual.family} says anything of the {slot}", is_slight=True)
        if usual.chance >= settings.doubtful_word:
            return None
        others = [other for other in usual.instead if other != word][:4]
        return Odd(
            why=f"its relatives {'mostly ' if word in usual.instead else ''}have {', '.join(others)} ({usual.family})",
            is_slight=usual.chance >= settings.odd_word or usual.is_unheard_of or slot in VARIED,
        )


class FitsMaterial(Check):
    """It is what something made of that can be: a steel spoon does not burn, and a plastic cup hardly breaks."""

    name = "like its material"

    def objections(self, case: Case) -> dict[str, str]:
        found = self._by_material(case)
        return {slot: why for slot, why in found[0].items() if all(slot in each for each in found)} if found else {}

    def doubts(self, case: Case) -> dict[str, str]:
        """What only fits one of the materials that come into question."""
        return {slot: why for each in self._by_material(case) for slot, why in each.items()}

    def _by_material(self, case: Case) -> list[dict[str, str]]:
        return [self._against(case, word, material) for word, material in case.materials]

    def _against(self, case: Case, word: str, material: type[Material]) -> dict[str, str]:
        settings, found = case.knowledge.settings.trusting, {}
        for slot, claim in case.claims.items():
            sure = self._sure_of(material, slot, claim.value)
            limit = settings.careless if is_careless(slot, claim.value) else 1 - settings.unanimous
            if sure is not None and sure <= limit:
                found[slot] = f"that is not what {word} is like"
        sizes = {slot: case.value(slot) for slot in ("width", "height", "length", "weight")}
        problem = impossible_together(
            sizes,
            heaviest=self._heaviest(case, density(case.knowledge, word)),
        )
        if "weight" in case.claims and problem:
            found["weight"] = f"it cannot weigh that much if it is made of {word}"
        return found

    def _sure_of(self, material: type[Material], slot: str, value: Value) -> float | None:
        """How sure it is that something of this material has this value, or None if the material does not matter."""
        if slot == "finish" and value == "transparent":
            slot, value = "transparent", True
        if not isinstance(value, bool):
            return None
        same, is_opposite = FOLLOWS_FROM.get(slot, (slot, False))
        typical, confidence = physics_of(material).get(same, (None, 0.0))
        if not isinstance(typical, bool):
            return None
        return confidence if (typical != is_opposite) == value else 1 - confidence

    def _heaviest(self, case: Case, density: float | None) -> float:
        if density is None:
            return HEAVIEST
        filled = max(density, FULL) if issubclass(case.frame, Vessel) else density
        return min(HEAVIEST, filled * SPARE)


class FitsShape(Check):
    """Its sizes are those of its form.  A ball is as high as it is wide, and a bar is longer than that."""

    name = "like its form"

    def objections(self, case: Case) -> dict[str, str]:
        form, sizes = case.value("form"), {name: case.value(name) for name in ("width", "height", "length")}
        proportions = PROPORTIONS.get(form) if isinstance(form, str) else None
        said = [name for name in ("form", *sizes) if name in case.claims]
        if proportions is None or not said:
            return {}
        for one, other, low, high in proportions:
            a, b = sizes[one], sizes[other]
            if not (isinstance(a, float) and isinstance(b, float) and a > 0 and b > 0) or low <= a / b <= high:
                continue
            blamed = [name for name in ("form", one, other) if name in case.claims]
            return dict.fromkeys(blamed, f"a {form} is not {a:g} mm in {one} and {b:g} mm in {other}")
        return {}


class FitsLookalikes(Check):
    """Its proportions, and how much fits in, are those of other things of the same form, whatever they are."""

    name = "in proportion"

    def objections(self, case: Case) -> dict[str, str]:
        found = {}
        if worst := self._worst_size(case):
            found[worst] = f"that is out of proportion for a {case.value('form')}, going by its other sizes"
        if "weight" in case.claims and self._has_an_odd_weight(case):
            found["weight"] = f"that is far from what a {case.value('form')} of this size and material weighs"
        if "capacity" in case.claims and self._holds_an_odd_amount(case):
            found["capacity"] = "that is far from what fits into other vessels of this size"
        return found

    def _worst_size(self, case: Case) -> str | None:
        """
        The size that is furthest from what the two others make one expect.  One wrong size makes the others look odd as well, but less
        so.
        """
        sizes = {name: number for name in SIZES if (number := case.number(name))}
        like_it = case.peers.like_it(case.frame, case.value("form"))
        if len(sizes) < len(SIZES) or len(like_it) < case.knowledge.settings.trusting.family:
            return None
        beyond = {}
        for name in SIZES:
            known = [ratio for peer in like_it if (ratio := _proportion(name, {s: peer.number(s) for s in SIZES}))]
            mine = _proportion(name, sizes)
            beyond[name] = max(min(known) / mine, mine / max(known)) if known else 0.0
        worst = max(beyond, key=beyond.__getitem__)
        is_odd = beyond[worst] > case.knowledge.settings.trusting.rather_far
        return worst if is_odd and worst in case.claims else None

    @staticmethod
    def _has_an_odd_weight(case: Case) -> bool:
        mine, settings = case.share_of_solid(), case.knowledge.settings.trusting
        like_it = case.peers.like_it(case.frame, case.value("form"))
        known = [share for peer in like_it if (share := case.peers.share_of_solid(peer))]
        if mine is None or len(known) < settings.large_family:
            return False
        return max(min(known) / mine, mine / max(known)) > settings.far_in_size

    @staticmethod
    def _holds_an_odd_amount(case: Case) -> bool:
        mine = _filling(case.number)
        known = [share for _, peers in case.peers.others(case.frame) for peer in peers if (share := _filling(peer.number))]
        if mine is None or len(known) < case.knowledge.settings.trusting.family:
            return False
        return max(min(known) / mine, mine / max(known)) > case.knowledge.settings.trusting.rather_far


def _proportion(name: str, sizes: dict[str, float | None]) -> float | None:
    """How large one size is for the two others."""
    others = [size for other, size in sizes.items() if other != name]
    return sizes[name] / math.sqrt(math.prod(others)) if sizes[name] and all(others) else None


def _filling(number: typing.Callable[[str], float | None]) -> float | None:
    """How much of the box that a vessel fits in is room for what is in it."""
    sizes, capacity = [number(name) for name in SIZES], number("capacity")
    return capacity * 1000 / math.prod(sizes) if capacity and all(sizes) else None


def _rounded(number: float) -> float:
    return float(f"{number:.2g}")


class AgreesWithItself(Check):
    """What can do harm, or is odd, is asked for again.  The answers have to be much the same."""

    name = "the same when asked again"

    def __init__(self, about: Iterable[str]):
        """
        :param about: the slots that need it.
        """
        self._about = tuple(about)

    def objections(self, case: Case) -> dict[str, str] | None:
        found, was_asked = {}, False
        ask = case.knowledge.adviser.ask_again
        for slot in self._about:
            claim = case.claims[slot]
            answers = [a for way in Way if (a := ask(case.frame.__name__, claim, way)) is not None]
            if not answers:
                continue
            was_asked = True
            alike = sum(self._is_alike(case, claim.value, answer) for answer in answers)
            if alike <= len(answers) / 2:
                shown = Slot(unit=claim.unit).describe
                found[slot] = f"asked again it was {', '.join(shown(answer) for answer in answers)}"
        return found if was_asked or not self._about else None

    def _is_alike(self, case: Case, one: Value, other: Value) -> bool:
        if isinstance(one, float) and isinstance(other, float) and one > 0 and other > 0:
            return max(one, other) / min(one, other) <= case.knowledge.settings.trusting.alike
        if isinstance(one, str) and isinstance(other, str):  # a model that is asked openly says "spray bottle" for SprayBottle
            return _letters(one) == _letters(other)
        return one == other


def _letters(word: str) -> str:
    return "".join(letter for letter in word.lower() if letter.isalnum())


class SecondOpinion(Check):
    """Somebody who is asked to refute it cannot."""

    name = "not refuted"

    def objections(self, case: Case) -> dict[str, str] | None:
        return case.knowledge.adviser.object_to(case.frame.__name__, tuple(case.claims.values()))


WITHOUT_ASKING: tuple[Check, ...] = (IsPossible(), FitsFamily(), FitsMaterial(), FitsShape(), FitsLookalikes())
"""The checks that need no model, in their order."""


@dataclass(kw_only=True)
class Examination:
    knowledge: KnowledgeBase

    def of(self, frame: type[Frame], claims: Iterable[Claim]) -> list[Claim]:
        """The claims with what came of every check."""
        told = {claim.slot: claim for claim in claims}
        case = Case(knowledge=self.knowledge, frame=frame, claims=told, peers=self.knowledge.peers or Peers(self.knowledge))
        for check in WITHOUT_ASKING:
            self._apply(case, check, Trust.DISPUTED if isinstance(check, IsPossible) else Trust.PROPOSED)
        again = [
            slot
            for slot, claim in case.claims.items()
            if claim.trust is not Trust.DISPUTED and (claim.objection or claim.doubt or slot in RISKY)
        ]
        self._ask_again(case, again)
        self._apply(case, SecondOpinion(), Trust.DISPUTED)
        return [
            dataclasses.replace(claim, trust=Trust.PLAUSIBLE) if not claim.objection else claim
            for claim in case.claims.values()
        ]

    def _apply(self, case: Case, check: Check, if_not: Trust) -> None:
        standing = {slot: claim for slot, claim in case.claims.items() if not claim.objection}
        if not standing:
            return
        refused = {slot: claim for slot, claim in case.claims.items() if claim.objection}
        still_open = dataclasses.replace(case, claims=standing, refused=refused)
        found = check.objections(still_open)
        if found is None:
            return
        doubts = check.doubts(still_open)
        for slot, claim in standing.items():
            if slot in found:
                case.claims[slot] = dataclasses.replace(claim, objection=found[slot], trust=if_not)
            elif slot in doubts:
                case.claims[slot] = dataclasses.replace(claim, doubt=claim.doubt or doubts[slot])
            else:
                case.claims[slot] = dataclasses.replace(claim, passed=(*claim.passed, check.name))

    def _ask_again(self, case: Case, slots: list[str]) -> None:
        """Whoever sticks to something odd may be right."""
        check = AgreesWithItself(slots)
        if not slots or (found := check.objections(case)) is None:
            return
        for slot in slots:
            claim = case.claims[slot]
            if slot in found:
                case.claims[slot] = dataclasses.replace(claim, objection=found[slot], trust=Trust.DISPUTED)
            else:
                case.claims[slot] = dataclasses.replace(claim, objection="", doubt="", passed=(*claim.passed, check.name))


def now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def claims_of(
    values: typing.Mapping[str, tuple[Value, str | None, str]], by: str, question: str = ""
) -> Iterator[Claim]:
    """
    :param values: for every slot its value, unit and the reason that was given.
    """
    at = now()
    for slot, (value, unit, because) in values.items():
        yield Claim(slot=slot, value=value, unit=unit, because=because, by=by, question=question, at=at)
