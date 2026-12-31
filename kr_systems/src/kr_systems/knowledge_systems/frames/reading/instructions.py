"""
Sentence patterns.  Reads instructions made of going, picking up and placing, in any combination, and wishes for
how things should be in the end.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Collection
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.actions import Action, Navigating, PickingUp, Placing, Searching
from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import UnknownActionError
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import Scenario, SetTable
from kr_systems.knowledge_systems.frames.frame_classes.states import RoomState
from kr_systems.knowledge_systems.frames.knowledge.wording import singular
from kr_systems.knowledge_systems.frames.reading.clauses import Clauses, is_verb
from kr_systems.knowledge_systems.frames.reading.phrasing import (
    ARTICLE,
    PARTICLE,
    ROOM_NAME,
    as_request,
    gerund,
    infinitive,
    particle_verb,
    plain,
    rephrased,
    says_what_not_to_do,
    sentences,
    without_particle,
    without_politeness,
)
from kr_systems.knowledge_systems.frames.reading.requests import OR, NotRead, Part, Request, Unread, Wish

ON = r"(?:on|onto|to|in|into|at)"


NUMBERS = {
    word: number
    for number, word in enumerate(
        ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"), start=1
    )
} | {"both": 2}

PRONOUNS = ("It", "Them", "They", "That", "This")


def thing(role: str) -> str:
    return rf"(?P<{role}_article>{ARTICLE} )?(?P<{role}>[a-z0-9][a-z0-9 ]*?)"


def is_definite(article: str | None) -> bool:
    """Whether somebody has a certain one in mind."""
    return article in ("the ", "my ")


def number(word: str) -> int | None:
    return int(word) if word.isdigit() else NUMBERS.get(word)


def counted(words: str) -> tuple[int, str]:
    """``two paper cups`` is two of ``paper cup``."""
    first, _, rest = words.partition(" ")
    if rest and (count := number(first)):
        return count, singular(rest)
    return 1, words


def frame_name(words: str) -> str:
    return "".join(word.capitalize() for word in words.split())


@dataclass(frozen=True, kw_only=True)
class WishPhrase:
    """One way to ask for an end state.  The named groups are slots of it, and ``occasion``."""

    scenario: type[Scenario]
    pattern: str

    def read(self, clause: str) -> Wish | None:
        if not (match := re.fullmatch(self.pattern, clause)):
            return None
        words = {name: text for name, text in match.groupdict().items() if text}
        occasion, room = words.pop("occasion", None), words.pop("room", None)
        details = {n: float(number(t)) if number(t) is not None else frame_name(t) for n, t in words.items()}
        return Wish(scenario=self.scenario, occasion=occasion, details=details, room=frame_name(room) if room else None)


@dataclass(frozen=True, kw_only=True)
class Phrase:
    """One way to ask for an action.  The named groups are its roles, and ``origin``."""

    action: type[Action]
    pattern: str

    def read(self, clause: str) -> list[Request] | None:
        """One request for each of the things, if there are several."""
        if not (match := re.fullmatch(self.pattern, clause)):
            return None
        words = {role: text for role, text in match.groupdict().items() if text}
        whereto = words.pop("whereto", "")
        if any(re.search(rf"\b(?:{PREPOSITIONS}|{PARTICLE})\b", text) for role, text in words.items() if "_article" not in role):
            return None  # there is more to it than this pattern knows
        definite = {role for role in match.re.groupindex if is_definite(words.pop(f"{role}_article", None))}
        origin = words.pop("origin", None)
        count, words["target"] = counted(words["target"])
        names = {role: frame_name(text) for role, text in words.items()}
        return [
            Request(
                action=self.action,
                origin=frame_name(origin) if origin else None,
                whereto=whereto,
                roles={
                    role: Designator(
                        kind=name,
                        tag=str(nth) if role == "target" and nth > 1 else "",
                        is_definite=role in definite and count == 1,
                    )
                    for role, name in names.items()
                },
            )
            for nth in range(1, count + 1)
        ]


COUNT = rf"(?:\d+|{'|'.join(NUMBERS)})"
PEOPLE = rf"(?P<people>{COUNT})(?: people| persons| guests)?"
FOR_PEOPLE = f"for {PEOPLE}"
FOR_MEAL = r"for (?:(?:a|an|the) (?:[a-z]+ )?)?(?P<occasion>[a-z]+)"
SET_TABLE = r"(?:set up|set|lay|prepare) (?:the |a |my )?"
ROOM = rf"(?:the |my |our )?(?:(?P<room>{ROOM_NAME})|place)"
STATE = rf"[a-z]+(?:{OR}[a-z]+)*"
TABLE = r"(?:restaurant |kitchen )?(?P<table>(?:dining )?table)"

PHRASES: tuple[Phrase | WishPhrase, ...] = (
    WishPhrase(scenario=SetTable, pattern=rf"{SET_TABLE}{TABLE}(?: {FOR_PEOPLE})?(?: {FOR_MEAL})?"),
    WishPhrase(scenario=SetTable, pattern=rf"{SET_TABLE}{TABLE} {FOR_MEAL} {FOR_PEOPLE}"),
    WishPhrase(scenario=SetTable, pattern=rf"{SET_TABLE}{TABLE} for (?:a |the )?(?P<occasion>[a-z]+) with {PEOPLE}"),
    WishPhrase(scenario=SetTable, pattern=rf"{SET_TABLE}(?P<occasion>[a-z]+) (?P<table>table)(?: {FOR_PEOPLE})?"),
    WishPhrase(scenario=RoomState, pattern=rf"(?:make|get|prepare) {ROOM} (?:ready for )?(?P<occasion>{STATE})"),
    WishPhrase(scenario=RoomState, pattern=rf"(?P<occasion>tidy)(?: up)? {ROOM}"),
    WishPhrase(scenario=RoomState, pattern=r"(?P<occasion>tidy)(?: up)? (?:the |my )(?P<place>[a-z][a-z ]*)"),
    WishPhrase(scenario=RoomState, pattern=rf"{ROOM} (?:should|must|has to) be (?:ready for )?(?P<occasion>[a-z]+)"),
    Phrase(action=Navigating, pattern=rf"(?:go|drive|navigate) (?:over )?to {thing('target')}"),
    Phrase(
        action=Placing,
        pattern=rf"(?:place|put|set|move|bring|carry|take) (?:down )?{thing('target')}"
        rf"(?: from {thing('origin')})? (?P<whereto>{ON}) {thing('destination')}",
    ),
    Phrase(
        action=PickingUp, pattern=rf"(?:pick up|take|grab|get|fetch|lift) {thing('target')}(?: from {thing('origin')})?"
    ),
    Phrase(action=Searching, pattern=rf"(?:find|locate) {thing('target')}"),
)


PREPOSITIONS = (
    "with|using|into|onto|in|on|to|from|over|at|for|off|beside|behind|before|under|against|around|through|by|above|below|"
    "near|across|along"
)
PUTTING = "Putting|Placing|Setting|Moving|Bringing|Carrying|Taking|Laying|Leaving|Returning|Transporting|Relocating"
"""What brings something to a place, so that only one of several places is where it goes."""
WHERETO, WHERE, NEXT_TO = ("to", "into", "onto"), ("on", "in", "at", "over", "under"), ("beside", "behind", "before")
NOT_VERBS = (
    "the|a|an|is|are|was|were|be|there|here|this|that|these|those|it|i|we|you|he|she|they|somebody|someone|what|why|"
    "how|when|who|which|where|my|your|our|his|her|their|no|not|yes|all|some|any|if|and|or|thanks|has|have|had"
)
"""Words that a request does not begin with."""


def take_apart(clause: str) -> Unread | None:
    if meant := particle_verb(clause):
        read = _take_apart(f"do {meant[1]}")
        return read and dataclasses.replace(read, action=meant[0], clause=clause, is_named=True)
    return _take_apart(without_particle(clause))


def _take_apart(clause: str) -> Unread | None:
    match = re.fullmatch(r"(?P<verb>[a-z]+) (?P<rest>.+)", clause)
    if not match or re.match(rf"(?:{PREPOSITIONS})\b", match["rest"]) or re.fullmatch(NOT_VERBS, match["verb"]):
        return None
    first, *others = re.split(rf" ({PREPOSITIONS}) ", match["rest"])
    action = gerund(match["verb"])
    said = list(zip(others[::2], others[1::2]))
    kept = _where_it_goes(said) if re.fullmatch(PUTTING, action) else _first_of_each(said)
    nouns = {"": first} | dict(kept)
    names = {p: frame_name(re.sub(rf"^{ARTICLE} ", "", words)) for p, words in nouns.items()}
    definite = frozenset(p for p, words in nouns.items() if re.match(r"(?:the|my) ", words))
    besides = tuple(f"{p} {words}" for p, words in said if (p, words) not in kept)
    return Unread(action=action, nouns=names, clause=clause, definite=definite, besides=besides)


def _first_of_each(said: list[tuple[str, str]]) -> list[tuple[str, str]]:
    found: dict[str, str] = {}
    for word, noun in said:
        found.setdefault(word, noun)
    return list(found.items())


def _where_it_goes(said: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """
    *Put the book from the bed on the table behind the lamp* names three places, and only the second is where it goes.  What
    follows *to* is the best sign of that, and otherwise the first place that is named.  The others say which thing or
    which place is meant.
    """
    found = _first_of_each(said)
    goal = next((each for each in found if each[0] in WHERETO), None)
    goal = goal or next((each for each in found if each[0] in (*WHERE, *NEXT_TO)), None)
    return [each for each in found if each is goal or each[0] not in (*WHERETO, *WHERE, *NEXT_TO, "with")]


def in_known_words(text: str, states: dict[str, tuple[str, ...]]) -> str:
    """Replace whole clauses that are known to ask for a state of the room by the plain way to ask for it."""
    meant: dict[str, list[str]] = {}
    for word, phrases in states.items():
        for phrase in phrases:
            meant.setdefault(phrase, []).append(word)
    known = {phrase: f"make the room {OR.join(words)}" for phrase, words in meant.items()}
    pieces = re.split(r"([.;,!?]|\b(?:and then|and|then)\b)", text)
    said = [piece.strip().lower() for piece in pieces]
    return "".join(f" {known[words]} " if words in known else piece for piece, words in zip(pieces, said))


def read_instruction(instruction: str, things: Collection[str] = (), actions: Collection[str] = ()) -> list[Part]:
    """
    :param things: the names of those that there are frames for, to tell another thing from another verb.
    :param actions: the same for actions.
    """
    clauses: list[str] = []
    apart = Clauses(things=things, actions=actions)
    for sentence in sentences(plain(instruction)) or [""]:
        text = " ".join(re.sub(r"[^a-z0-9, ]", " ", sentence).split())
        clauses += apart.of(without_politeness(as_request(without_politeness(text))))
    return [*read_clauses(clauses), *map(_more_about, apart.set_aside)]


def _more_about(words: str) -> NotRead:
    return NotRead(clause=words, reason="It only says more about something that is mentioned.")


def read_clauses(clauses: list[str]) -> list[Part]:
    parts: list[Part] = []
    last: list[Designator] = []
    """What 'it' or 'them' would mean."""
    for clause in clauses:
        try:
            read = _read_clause(rephrased(as_request(rephrased(clause.strip(" ,")))))
        except UnknownActionError as problem:
            parts.append(NotRead(clause=clause, reason=str(problem)))
            continue
        if isinstance(read, Wish):
            parts.append(read)
        elif isinstance(read, Unread):
            if read.nouns[""] in PRONOUNS:
                read = dataclasses.replace(read, nouns={**read.nouns, "": _meant(last, clause)[0].kind})
            last = [Designator(kind=read.nouns[""])]
            parts += [read, *map(_more_about, read.besides)]
        else:
            if read[0].roles["target"].kind in PRONOUNS:
                read = [
                    dataclasses.replace(read[0], roles={**read[0].roles, "target": what})
                    for what in _meant(last, clause)
                ]
            if read[0].action is not Navigating:
                last = [request.roles["target"] for request in read]
            parts = _join(parts, read)
    return parts


def _meant(last: list[Designator], clause: str) -> list[Designator]:
    if not last:
        raise UnknownActionError(f"It is unclear what 'it' means in: {clause}")
    return last


def _join(parts: list[Part], new: list[Request]) -> list[Part]:
    """Picking things up and then placing the same ones is planned as one task for each."""
    before = parts[-len(new) :]
    picked_before = (
        len(before) == len(new)
        and all(isinstance(b, Request) and b.action is PickingUp for b in before)
        and all(n.action is Placing for n in new)
        and all(b.roles["target"] == n.roles["target"] for b, n in zip(before, new))
    )
    if not picked_before:
        return [*parts, *new]
    return [*parts[: -len(new)], *(dataclasses.replace(n, origin=b.origin) for b, n in zip(before, new))]


def _read_clause(clause: str) -> list[Request] | Unread | Wish:
    if says_what_not_to_do(clause):
        raise UnknownActionError(f"This says what is not to be done, so there is no action in it: {clause!r}.")
    if particle_verb(clause) and not re.match(r"(?:pick up|put down|set down|get) ", clause):
        if unread := take_apart(clause):
            return unread
    for phrase in PHRASES:
        if read := phrase.read(clause):
            return read
    if unread := take_apart(clause):
        return unread
    if is_verb(verb := infinitive(clause) or clause):
        raise UnknownActionError(f"Nobody said what {verb!r} is about.")
    raise UnknownActionError(f"I do not understand: {clause!r}.")
