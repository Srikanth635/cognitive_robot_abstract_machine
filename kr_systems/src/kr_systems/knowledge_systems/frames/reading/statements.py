"""
Sentence patterns for what is the case and for what happened, next to those for instructions in
``instructions.py``.
"""

from __future__ import annotations

import re
from collections.abc import Collection

from kr_systems.knowledge_systems.frames.frame_classes.exceptions import UnknownActionError
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import SetTable
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value
from kr_systems.knowledge_systems.frames.knowledge.wording import household_words
from kr_systems.knowledge_systems.frames.reading.instructions import (
    COUNT,
    NOT_VERBS,
    PREPOSITIONS,
    frame_name,
    gerund,
    number,
    read_clauses,
    singular,
)
from kr_systems.knowledge_systems.frames.reading.clauses import Clauses, is_verb
from kr_systems.knowledge_systems.frames.reading.phrasing import infinitive, plain, rephrased
from kr_systems.knowledge_systems.frames.reading.requests import Fact, Happened, Part, Wish

ARTICLE = r"(?:the|a|an|some|my) "
NOUN = r"[a-z0-9][a-z0-9 ]*?"
SOMEBODY = rf"(?:{ARTICLE}|one |our )?(?:somebody|someone|i|we|he|she|they|guest|child|cat|dog|person)"

ADJECTIVES: dict[str, tuple[str, Value]] = {
    "clean": ("clean", True),
    "dirty": ("clean", False),
    "open": ("open", True),
    "closed": ("open", False),
    "shut": ("open", False),
    "empty": ("empty", True),
    "full": ("clear", False),
    "gone": ("present", False),
    "missing": ("present", False),
}
"""What common adjectives say about a thing.  Any other is a slot of its own, which is true."""

IRREGULAR = {
    "fell": "fall", "fallen": "fall", "broke": "break", "broken": "break", "spilt": "spill", "put": "put",
    "burnt": "burn", "spoilt": "spoil", "tore": "tear", "torn": "tear", "ran": "run", "froze": "freeze",
    "frozen": "freeze", "cut": "cut", "shut": "shut", "ate": "eat", "drank": "drink", "threw": "throw", "gave": "give",
    "brought": "bring", "stole": "steal", "stolen": "steal", "swept": "sweep", "made": "make", "stuck": "stick",
    "took": "take", "taken": "take", "lost": "lose", "vanished": "vanish", "disappeared": "disappear",
}  # fmt: skip
"""Past forms that do not end in -ed."""

GOING_ON = "(?:leaking|dripping|overflowing|spilling)"
"""What happens for a while, so that people say it while it does.  Other words of that form say how something is."""

def read_scenario(text: str, things: Collection[str] = (), actions: Collection[str] = ()) -> list[Part]:
    """How things are, clause by clause.  What sounds like an event or an instruction is taken for one."""
    parts: list[Part] = []
    for clause in _clauses(text):
        if is_command(clause, things, actions):
            parts += read_clauses([clause])
        elif read := _occasion(clause) or _fact(clause) or _event(clause):
            parts.append(read)
        else:
            parts += read_clauses([clause])
    return parts


def read_event(text: str, things: Collection[str] = (), actions: Collection[str] = ()) -> list[Part]:
    parts: list[Part] = []
    for clause in _clauses(text):
        if (read := _event(clause) or _fact(clause)) is None:
            raise UnknownActionError(f"I do not understand what happened: {clause!r}.")
        parts.append(read)
    return parts


def sort_of(text: str, things: Collection[str] = (), actions: Collection[str] = ()) -> str:
    """Whether a text sounds like an instruction, an event or a scenario."""
    clauses = _clauses(Clauses(things=things, actions=actions).without_asides(plain(text)))
    if clauses and all(is_command(clause, things, actions) for clause in clauses):
        return "instruction"
    others = [clause for clause in clauses if not is_command(clause, things, actions)]
    if any(not _occasion(clause) and not _fact(clause) and _event(clause) for clause in others):
        return "event"
    is_known = any(_occasion(clause) or _fact(clause) for clause in others)
    return "scenario" if is_known else "instruction"


def is_command(clause: str, things: Collection[str] = (), actions: Collection[str] = ()) -> bool:
    """Whether it starts with a verb: "wipe the used table", unlike "milk on the table is gone"."""
    if _begins_with_known_verb(clause, things, actions):
        return True
    after_a_verb = rf"{ARTICLE}|(?:{COUNT}|it|them|up|(?P<where>{PREPOSITIONS}))\b"
    match = re.match(rf"(?:please )?(?P<verb>[a-z]+) (?:{after_a_verb})", clause)
    if not match or re.fullmatch(rf"{NOT_VERBS}|{SOMEBODY}", match["verb"]):
        return False
    if match["verb"] != "put" and _infinitive(match["verb"]):
        return False
    return not (match["where"] and re.search(r"\b(?:is|are|was|were|has|have)\b", clause))


def _begins_with_known_verb(clause: str, things: Collection[str], actions: Collection[str]) -> bool:
    """*Make iced tea* and *putting birdseed in the cage* ask for something, although iced and birdseed end in -ed."""
    first, _, rest = clause.partition(" ")
    verb = infinitive(first) or first
    if not rest or not is_verb(verb, actions) or re.search(r"\b(?:is|are|was|were|has|have|had)\b", clause):
        return False
    known, second = Clauses(things=things), rest.split()[0]
    return not known.is_thing(first) and not known.is_thing(f"{first} {second}")


def _clauses(text: str) -> list[str]:
    text = " ".join(re.sub(r"[^a-z0-9.;, ]", " ", plain(text)).split())
    return [clause for part in re.split(r"[.;,]| and (?:then )?| then ", text) if (clause := rephrased(part.strip()))]


def _occasion(clause: str) -> Wish | None:
    """People and a meal mean a table set for them."""
    people = rf"(?:(?P<people>{COUNT}) (?:people|persons|guests|of us)|{SOMEBODY})"
    wanting = r"(?:want|wants|would like|have|are having|is having|come for|are coming for|sit down for)"
    if visit := _visit(clause):
        return visit
    match = re.fullmatch(rf"{people} {wanting}(?: to have)? (?:some )?(?P<occasion>[a-z]+)", clause)
    match = match or re.fullmatch(
        rf"it is (?:time for )?(?P<occasion>[a-z]+?)(?: time)?(?: for (?P<people>{COUNT}))?", clause
    )
    if not match or match["occasion"] in ADJECTIVES:
        return None
    details = {"people": float(number(match["people"]))} if match["people"] else {}
    return Wish(scenario=SetTable, occasion=match["occasion"], details=details)


def _visit(clause: str) -> Wish | None:
    """Four guests are coming for dinner tomorrow.  For the house that means a larger table to set."""
    guests = rf"(?:(?:the|our|some|my) )?(?:(?P<people>{COUNT}) )?(?:guests?|visitors?|friends?)"
    when = r"(?: (?:today|tonight|tomorrow|later|soon|this evening|on [a-z]+))?"
    match = re.fullmatch(
        rf"{guests} (?:(?:is|are) (?:coming|staying)|come|comes|stay|stays)(?: over| round)?"
        rf" (?:for|to) (?P<occasion>[a-z]+){when}",
        clause,
    ) or re.fullmatch(
        rf"(?:we|i) (?:have|are having|am having|expect|are expecting|am expecting) {guests}"
        rf" (?:for|to) (?P<occasion>[a-z]+){when}",
        clause,
    )
    if not match:
        return None
    details = {"people": float(number(match["people"]))} if match["people"] else {}
    return Wish(scenario=SetTable, occasion=match["occasion"], details=details, with_guests=True)


def _fact(clause: str) -> Fact | None:
    there = re.fullmatch(
        rf"there (?:is|are) (?P<thing>{ARTICLE}{NOUN}) (?:on|in|at) (?:the |a |my )?(?P<place>{NOUN})", clause
    )
    where = re.fullmatch(
        rf"(?P<thing>{NOUN}) (?:is|are|stands|lies) (?:on|in|at) (?:the |a |my )?(?P<place>{NOUN})", clause
    )
    if match := there or where:
        return _about(match["thing"], "location", frame_name(match["place"]))
    match = re.fullmatch(rf"(?P<thing>{NOUN}) (?:is|are) (?P<negation>not )?(?P<adjective>[a-z]+)", clause)
    if not match:
        return None
    slot, value = ADJECTIVES.get(match["adjective"], (match["adjective"], True))
    if match["negation"]:
        if not isinstance(value, bool):
            return None
        value = not value
    return _about(match["thing"], slot, value)


def _about(words: str, slot: str, value: Value) -> Fact:
    article = re.match(ARTICLE, words)
    noun = words[article.end() :] if article else singular(words)
    definite = bool(article) and article[0] in ("the ", "my ")
    return Fact(kind=frame_name(noun), slot=slot, value=value, is_definite=definite)


def _event(clause: str) -> Happened | None:
    """Subject, verb and what follows.  If somebody did it, it happened to the object."""
    words = re.sub(rf" (?:is|are|was|were) ({GOING_ON})\b", r" \1", clause).split()
    position = next((i for i, w in enumerate(words) if i and _infinitive(w)), None)
    if position is None:
        return None
    subject, rest = " ".join(words[:position]), " ".join(words[position + 1 :])
    subject = re.sub(r" (?:was|were|is|are|has|have|had|got)(?: been)?$", "", subject)
    first, *others = re.split(rf"(?:^| )({PREPOSITIONS}|by) ", rest)
    happened_to = first if re.fullmatch(SOMEBODY, subject) else subject
    if not happened_to:
        return None
    nouns = {"": happened_to} | dict(zip(others[::2], others[1::2]))
    nouns.pop("by", None)
    definite = frozenset(word for word, noun in nouns.items() if re.match("(?:the|my) ", noun))
    names = {word: frame_name(re.sub(rf"^{ARTICLE}", "", noun)) for word, noun in nouns.items()}
    name = gerund(_infinitive(words[position]))
    words = household_words()
    name = words["event_particles"].get(f"{name} {rest.partition(' ')[0]}", name)
    return Happened(event=words["events"].get(name, name), nouns=names, clause=clause, definite=definite)


def _infinitive(word: str) -> str | None:
    """spilled: spill, dripping: drip, dropped: drop, moved: mov, which is good enough for the gerund."""
    if word in IRREGULAR:
        return IRREGULAR[word]
    if not re.fullmatch(rf"[a-z]{{2,}}ed|{GOING_ON}", word):
        return None
    stem = word.removesuffix("ed").removesuffix("ing")
    return stem[:-1] if re.search(r"([bdgmnprt])\1$", stem) else stem
