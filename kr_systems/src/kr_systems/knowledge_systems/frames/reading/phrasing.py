"""
What people say around what they mean: please, could you, carefully.  And the many ways to say the same: hand me the
cup, give the cup to me.  All of it is put in plain words here, so that the patterns behind it can stay few.
"""

from __future__ import annotations

import functools
import re

from kr_systems.knowledge_systems.frames.knowledge.wording import household_words

SHORT_FORMS = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not", "isn't": "is not", "aren't": "are not",
    "wasn't": "was not", "can't": "cannot", "won't": "will not", "i'm": "i am", "i'd": "i would", "we're": "we are",
    "it's": "it is", "there's": "there is", "where's": "where is", "that's": "that is", "let's": "let us",
}  # fmt: skip

POLITE = (
    r"(?:please|kindly|hey|hi|hello|ok|okay|robot|now|just|first|then|(?:could|can|would|will) you|"
    r"(?:i|we) (?:want|need|would like) you to|(?:i|we) (?:want|need|have|would like) to|to(?= [a-z]+ )|go and|let us|you (?:should|must|have to|need to))"
)
AFTERWARDS = (
    r"(?:please|for me|for us|right now|now|immediately|quickly|again|thanks|thank you|if you can|for a moment)"
)
MANNERS = (
    "still|already|again|really|very|too|quite|almost|just|finally|suddenly|probably|"
    "carefully|slowly|gently|quickly|softly|completely|neatly|properly|thoroughly|nicely|briefly|carelessly|firmly|"
    "lightly|quietly"
)
PLACES = {
    r"on top of": "on", r"inside(?: of)?": "in", r"next to|close to|near|beside|by the side of": "beside",
    r"in front of": "before", r"in between|between": "beside", r"out of": "from", r"up to": "to", r"back (?=in|on|to)": "",
    r"(?:on|at|in) the (?:left|right|other) (?:side|hand side) of": "on", r"(?:to|on|at) the (?:left|right) of": "beside",
}  # fmt: skip
"""Two words for one place."""

ARTICLE = r"(?:the|a|an|my|some|your|our|his|her|their|this|that|these|those)"

A_THING = r"(?:(?:the|a|an|my|some|your|our|his|her|this|that|these|those) )?[a-z0-9][a-z0-9 ]*?"
TO_SOMEBODY = r"(?:me|us|him|her|them)"
GIVING = r"(?:bring|give|hand|pass|fetch|get|offer|deliver)"
WHERE = r"(?:with|using|into|onto|in|on|to|from|over|at|for|off|beside|behind|before|under)"

SOMEBODY = r"(?:somebody|someone|i|we|he|she|they|you)"
ROOM_NAME = (
    r"(?:kitchen|bathroom|bedroom|living room|dining room|laundry room|hallway|office|room|house|flat|apartment|home|garage|study|basement|attic)s?"
)

REPHRASED: tuple[tuple[str, str], ...] = (
    # somebody made it so
    (rf"({A_THING}) has a (?:crack|hole|chip)", r"\1 is broken"),
    (rf"{SOMEBODY} left ({A_THING}) (open|closed|empty|on|dirty)", r"\1 is \2"),
    (rf"({A_THING}) (?:went|has gone|is) (?:bad|off|rotten|mouldy)", r"\1 is spoiled"),
    (rf"there (?:is|are) ({A_THING}) (on|in) ({A_THING})", r"\1 is \2 \3"),
    # a drink and what it is in
    (rf"pour (?:a|the|some) ({{VESSEL}}) of ({A_THING})", r"pour \2 into the \1"),
    (rf"(make|brew|prepare|cook|boil|heat) (?:a|some|the) {{VESSEL}} of ({A_THING})", r"\1 some \2"),
    # who gets it
    (rf"{GIVING} {TO_SOMEBODY} ({A_THING})(| from {A_THING})", r"hand \1 to me\2"),
    (rf"{GIVING} ({A_THING})(| from {A_THING}) to {TO_SOMEBODY}", r"hand \1 to me\2"),
    (rf"(?:bring|carry|take) ({A_THING}) from ({A_THING}) to ({A_THING})", r"put \1 from \2 on \3"),
    # looking for something
    (rf"where (?:is|are) ({A_THING})", r"find \1"),
    (rf"(?:look|search) for ({A_THING})", r"find \1"),
    (rf"do (?:we|you) have (?:any )?({A_THING})", r"find \1"),
    (rf"(?:is|are) there (?:any |some )?({A_THING})(?: left)?", r"find \1"),
    (rf"(?:is|are) (the {A_THING}) [a-z]+", r"find \1"),  # whoever looks for it sees how it is
    # wishes
    (rf"(?:i|we) (?:would like|want|need) (?:to have )?((?:a|an|some) {A_THING})", r"serve \1"),
    (rf"(?:i|we) (?:would like|want|need) (?:some )?(?:more|another) ({A_THING})", r"serve some \1"),
    (rf"(?:season|flavour|sprinkle|garnish) ({A_THING}) with ({A_THING})", r"add \2 to \1"),
    (rf"({A_THING}) is (?:getting|becoming|turning) ([a-z]+)", r"\1 is \2"),
    (rf"(?:move|take|put|push) ({A_THING}) away from ({A_THING})", r"push \1 from \2"),
    # what there is no more of
    (rf"(?:we|i) (?:ran|have run|are|am) (?:out of|from) ({A_THING})", r"the \1 is gone"),
    (rf"there is no (?:more )?({A_THING})(?: left)?", r"the \1 is gone"),
    (rf"({A_THING}) (?:was|is|has been) left (open|closed|empty|on|dirty)", r"\1 is \2"),
)
"""
Whole clauses, and how else to say them.  Those that are about certain things or actions of a household, such as taking out the trash, are
not in here but among the idioms in ``words.json``.
"""


@functools.cache
def ways_to_say_it() -> tuple[tuple[re.Pattern[str], str], ...]:
    """The idioms of the household and then the general ways of putting something, each with how else to say it."""
    words = household_words()
    stands_for = {
        "{A_THING}": A_THING, "{ROOM_NAME}": ROOM_NAME, "{ARTICLE}": ARTICLE,
        "{VESSEL}": f"(?:{'|'.join(words['vessels_of_drinks'])})",
    }  # fmt: skip
    found = []
    for pattern, instead in (*words["idioms"], *REPHRASED):
        for name, meaning in stands_for.items():
            pattern = pattern.replace(name, meaning)
        found.append((re.compile(pattern), instead))
    return tuple(found)


MOST_TURNS = 3
"""How often a clause is put in other words.  Each way of saying it leads to a plainer one, so that few are needed."""

PARTICLE = r"(?:out|up|down|away|apart|aside|together|off)"

MEAN_LITTLE = "put|set|get|take|bring|turn|come|go|make|give|let|keep"
"""Verbs that mean something else with every particle."""

NOT_TO = r"(?:do not|never|must not|should not|you must not|you should not|avoid|stop) .+"


SHORTENED = r"etc|e\.g|i\.e|approx|min|max"
"""What ends in a full stop without ending the sentence."""

HAS_LOST_AN_E = (
    r".*[cuvz]|.*[bcdfgkptz]l|.*[nr]s|(?:.*[^aeiou])?[aeiou][ks]|[^aeiou]*[aeiou]l|.*[^aeiou][aiu]r|"
    r".*[aeiou].*[^aeiou]at|(?:ch|arr|exch)ang"
)
"""What is left of such a verb without its -ing: mov, handl, rins, mak, fil, prepar, decorat, chang."""
NO_VERBS = r"(?:some|any|every|no)?thing|morning|evening|ceiling|during"


def sentences(text: str) -> list[str]:
    """A text taken apart at its full stops and the like, but not at the one in 1.5 or behind *etc.*"""
    text = re.sub(rf"\b({SHORTENED})\.(?=\s)", r"\1", text, flags=re.IGNORECASE)
    return [sentence.strip() for sentence in re.split(r"[.;!?]+(?=\s|$)", text) if sentence.strip()]


def plain(text: str) -> str:
    """The same in lower case, without short forms, and with one word for each place."""
    text = re.sub(r"\b(re|de|un)[- ](?=[a-z]+)", r"\1", text.lower().replace("’", "'"))
    for short, long in SHORT_FORMS.items():
        text = re.sub(rf"\b{short}\b", long, text)
    text = re.sub(r"(?<=[a-z])'s (?!(?:from|to|on|in|into|onto|and)\b)", " ", text).replace("'s", "s")
    text = re.sub(rf"\b(?:{MANNERS})\b", " ", text)
    for words, place in (PLACES | household_words()["places"]).items():
        text = re.sub(rf"\b(?:{words})\b", place, text)
    return " ".join(text.split())


def rephrased(clause: str) -> str:
    """One clause without politeness, and in the way that the patterns know."""
    clause = without_politeness(re.sub(rf"\b({GIVING} .+) for (?:me|us)\b", r"\1 to me", clause.strip()))
    clause = re.sub(r"\b(?:all|both|every|each)(?: of)? (?=the|my|your|our|these|those)", "", clause)
    clause = re.sub(r"\ball (?!the)", "the ", clause)
    for _ in range(MOST_TURNS):
        found = next(((m, instead) for pattern, instead in ways_to_say_it() if (m := pattern.fullmatch(clause))), None)
        if found is None:
            return for_somebody(clause)
        clause = found[0].expand(found[1])
    return clause


def without_politeness(text: str) -> str:
    """What is wanted, without could you and please."""
    while (shorter := re.sub(rf"^{POLITE}\b,? ?|,? ?\b{AFTERWARDS}$", "", text).strip()) != text and shorter:
        text = shorter
    return text


def for_somebody(clause: str) -> str:
    """*Make me a sandwich* is to make a sandwich, and who gets it goes without saying."""
    return re.sub(rf"^([a-z]+) {TO_SOMEBODY} (?=(?:a|an|some|the|two|three)\b)", r"\1 ", clause)


def says_what_not_to_do(clause: str) -> bool:
    return re.fullmatch(NOT_TO, clause) is not None


def gerund(verb: str) -> str:
    """wipe: Wiping, pour: Pouring, cut: Cutting, transfer: Transferring, tie: Tying."""
    if verb.endswith("ie"):
        verb = verb[:-2] + "y"
    elif verb.endswith("e") and not verb.endswith(("ee", "oe", "ye")):
        verb = verb[:-1]
    elif re.fullmatch(r"[^aeiou]*[aeiou][bdgmnprt]|.*[^f]fer", verb):
        verb += verb[-1]
    return f"{verb.capitalize()}ing"


def infinitive(word: str) -> str | None:
    """Mopping: mop, making: make, cleaning: clean.  None for what is no such form, as bring or ceiling."""
    stem = word.removesuffix("ing")
    if stem == word or not re.search(r"[aeiouy]", stem) or re.fullmatch(NO_VERBS, word):
        return None
    if re.search(r"([bdgmnprt])\1$", stem) and stem not in ("add", "egg"):
        return stem[:-1]
    has_lost_an_e = gerund(stem).lower() != word or re.fullmatch(HAS_LOST_AN_E, stem)
    return f"{stem}e" if has_lost_an_e else stem


def as_request(clause: str) -> str:
    """*Mopping floors*, as chores are called in a list, asks for the same as *mop floors*."""
    first, _, rest = clause.partition(" ")
    if not rest or re.search(r"\b(?:is|are|was|were|has|have)\b", rest) or not (verb := infinitive(first)):
        return clause
    return f"{verb} {rest}"


def particle_verb(clause: str) -> tuple[str, str] | None:
    """
    The action that a verb and its particle mean together, and what is left of the clause: *turn the light off* is
    SwitchingOff, *the light*.
    """
    verb, _, rest = clause.partition(" ")
    for words, action in household_words()["particles"].items():
        known, particle = words.split()
        if verb != known:
            continue
        if rest.startswith(f"{particle} "):
            return action, rest.removeprefix(f"{particle} ")
        if match := re.fullmatch(rf"({A_THING}) {particle}(| {WHERE} .+)", rest):
            return action, match[1] + match[2]
    return None


def without_particle(clause: str) -> str:
    """
    *Wring out the cloth* is to wring it.  The particle only adds that it is done to the end, except with such verbs as
    put or set, where it says what is meant.
    """
    if re.match(rf"(?:{MEAN_LITTLE}) ", clause):
        return clause
    return re.sub(rf"^([a-z]+) {PARTICLE} (?={A_THING})", r"\1 ", clause)


def shared_out(text: str) -> str:
    """*Put the cup and the bowl on the table* as two clauses with the same verb and the same place."""
    article = r"(?:the|a|an|my|some|two|three)"
    pattern = (
        rf"(?P<verb>[a-z]+(?: up| down| away)?) (?P<one>{article} [a-z0-9 ]+?)"
        rf"(?P<more>(?:,? (?:and )?{article} [a-z0-9 ]+?)+?)(?P<rest>(?: {WHERE} [a-z0-9 ]+)?)"
    )
    match = re.fullmatch(pattern, text)
    if not match or re.search(rf"\b{WHERE}\b", match["one"]):
        return text
    if not re.search(r"\band\b|,", match["more"]):
        return text
    things = [match["one"], *re.split(rf",? and (?={article} )|, (?={article} )", match["more"].strip(" ,"))]
    things = [re.sub(r"^(?:and |, )", "", thing) for thing in things if thing]
    return " and ".join(f"{match['verb']} {thing}{match['rest']}" for thing in things)
