"""
From a sentence to its clauses.  People leave out what goes without saying: heat and chill an apple, put the pan and
knife in the sink, cook the potato and place in the fridge.  Here every clause gets back its verb and its thing, so that
each can be read by itself.  What only says more about a thing is set aside, and it is said that it was.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Collection
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.naming import class_name
from kr_systems.knowledge_systems.frames.knowledge.wording import household_words, singular
from kr_systems.knowledge_systems.frames.writing.library import Library
from kr_systems.knowledge_systems.frames.reading.phrasing import ARTICLE, PARTICLE, gerund, infinitive, shared_out

PLACE_WORD = r"(?:into|onto|in|on|to|from|at|under|over|beside|behind|before|off|with|using)"
VERB_ON = r"(?:put|putting|switch|switching|turn|turning) on|(?:take|taking|switch|switching|turn|turning) off"
VERB = rf"(?:{VERB_ON}|[a-z]+(?: {PARTICLE}| me| us)?)"
"""With what belongs to it: put on, wring out, bring me."""
SPLIT = r"(?:, | )?(?:\b(?:and then|then|and|while)\b|,) "
CONTENTS = r"(?:with|containing|holding) ((?:(?! (?:in|on|to|into|onto) (?!it\b|them\b)).)+?) (?:inside|(?:in|on|inside)(?: of)? (?:it|them))\b"
"""A mug *with a pen in it*."""
CONTAINING = rf"\b(?:containing|holding) ((?:(?! {PLACE_WORD}\b).)+)"
RELATIVE = r"\b(?:that|which) (?:you|i|we|they|is|are|was|were)\b(?:(?!,| and | then ).)*"
"""The soap *that you found in the cabinet*."""
AFTER = r"(?<=[a-z])(?<! up) (?:after|during|until|in time for|because of) .*"
"""When or why something is to be done, which no frame of an action has a role for."""
INTO_PIECES = r"(?<=[a-z]) (?:in|into) (?:[a-z]+ )?(?:pieces|slices|halves|half|cubes|chunks|strips|wedges)\b"
OUTSIDE = r"(?<=[a-z]) (?:outdoors|indoors|outside)$"
PART_OF_PLACE = (
    r"(?:back|front|edge|side|corner|end|middle|center|centre|top|bottom|surface|inside)"
    r"(?: (?:side|edge|corner|end|part))?|(?:[a-z]+ ){0,2}burner"
)
TRAILING = r"(?: (?:below|above|across|nearby|afterwards|afterward|there|down|together|back))+"


@functools.cache
def known_verbs() -> frozenset[str]:
    """What the library can do and what people do besides, by the names that such actions have: Wiping."""
    words = household_words()
    with_particle = (gerund(phrase.split()[0]) for phrase in words["particles"])
    others = (*words["actions"], *words["actions"].values(), *words["by_target"], *words["verbs"])
    return frozenset({*with_particle, *others, *Library().written_actions})


def is_verb(word: str, actions: Collection[str] = ()) -> bool:
    """
    :param actions: the names of others that there are frames for by now.
    """
    return word.isalpha() and ((name := gerund(word)) in known_verbs() or name in actions)


@dataclass(kw_only=True)
class Clauses:
    """One sentence, taken apart."""

    things: Collection[str] = ()
    """The names of the things that there are frames for."""
    actions: Collection[str] = ()
    """The names of the actions that there are frames for."""
    set_aside: list[str] = field(default_factory=list)
    """What was said and is in none of the clauses."""

    def of(self, sentence: str) -> list[str]:
        text = shared_out(self.without_asides(sentence))
        pieces = [piece.strip(" ,") for piece in re.split(SPLIT, text)]
        return self._completed(self._shared([piece for piece in pieces if piece]))

    def is_verb(self, word: str) -> bool:
        return is_verb(word, self.actions)

    def is_thing(self, words: str) -> bool:
        """Whether there is a frame for it, or for what its last word says, as with a *tomato slice*."""
        words = re.sub(rf"^{ARTICLE} ", "", words)
        *_, last = words.split() or [""]
        known = household_words()["things"]
        names = (class_name(form) for word in (words, last) for form in (word, singular(word)))
        return any(name in self.things or name in known for name in names) or (
            singular(last).capitalize() in household_words()["portions"] and " " in words
        )

    # What only says more about something --------------------------------------------------

    def without_asides(self, text: str) -> str:
        """The sentence without what is said of its things besides, which is kept in :attr:`set_aside`."""
        text = re.sub(r", (?=(?:containing|holding|with) )", " ", text)
        for pattern in (CONTENTS, RELATIVE, CONTAINING, INTO_PIECES, AFTER, OUTSIDE):
            for match in re.finditer(pattern, text):
                self.set_aside.append(match[0].strip())
            text = re.sub(pattern, " ", text)
        text = re.sub(rf"\b(?:{ARTICLE} )?(?:piece|slice|bit|part|half) of (?=it\b|them\b)", "", text)
        text = re.sub(r"\b(?:in order )?to be [a-z]+ed\b", " ", text)
        text = re.sub(rf"\bfrom (?:under|in|on|inside|behind|off) (?={ARTICLE} )", "from ", text)
        text = re.sub(rf"\b(?:{ARTICLE} )?(?:{PART_OF_PLACE}) of (?={ARTICLE} |[a-z]+)", "", text)
        text = re.sub(rf" together (?={PLACE_WORD}\b)", " ", text)
        text = re.sub(rf"\b(put|place|set|lay) (.+?) down (?={PLACE_WORD}\b)", r"\1 \2 ", text)
        text = re.sub(rf"(?<=[a-z]){TRAILING}(?=$|,| and )", self._keep_particle, text)
        text = re.sub(r"\b(?:in order|so as) to\b", "to", text)
        text = re.sub(r" to ([a-z]+) (?=[a-z])", self._purpose, text)
        return " ".join(text.split())

    @staticmethod
    def _keep_particle(match: re.Match[str]) -> str:
        """A table *below* is a table, while a verb and its particle belong together: put it *down*."""
        clause = re.split(r",| and | then ", match.string[: match.start()])[-1]
        return "" if re.search(rf"\b{PLACE_WORD} [a-z ]+$", clause) else match[0]

    def _purpose(self, match: re.Match[str]) -> str:
        """Clean a fork *to put it on the table* asks for both."""
        verb = match[1]
        return f" and {verb} " if self.is_verb(verb) and not self.is_thing(verb) else match[0]

    # What was left out -------------------------------------------------------------------

    def _shared(self, pieces: list[str]) -> list[str]:
        """*Put the pan and knife in the sink*: a second thing for the same verb, and the same place for both."""
        clauses: list[str] = []
        first = 0
        """Where the things that share a place begin."""
        for piece in pieces:
            before = re.fullmatch(rf"(?P<verb>{VERB}) (?P<rest>.+)", clauses[-1]) if clauses else None
            verb = before and before["verb"]
            if not verb or not self.is_verb(verb.split()[0]) or not self._is_more(piece):
                first = len(clauses)
                clauses.append(piece)
                continue
            place = re.search(rf" {PLACE_WORD} .+", piece)
            if place:
                named = [re.sub(rf"^{VERB} ", "", clause) for clause in clauses]
                missing = [i for i in range(first, len(clauses)) if not re.search(rf" {PLACE_WORD} ", named[i])]
                for i in missing:
                    clauses[i] += place[0]
            clauses.append(f"{verb} {piece}")
        return clauses

    def _is_more(self, piece: str) -> bool:
        """Whether a piece of a sentence is only another thing, and has no verb."""
        first, _, rest = piece.partition(" ")
        thing = re.split(rf" {PLACE_WORD} ", piece)[0]
        is_part_of_something = rest.startswith("of ") and singular(first).capitalize() in household_words()["portions"]
        if is_part_of_something or re.match(rf"{ARTICLE} ", piece):
            return True
        follows = re.search(rf"\b(?:{ARTICLE}|it|them|not)\b", thing.partition(" ")[2])
        return not follows and self.is_thing(thing) and not (self.is_verb(first) and rest and thing != first)

    def _completed(self, clauses: list[str]) -> list[str]:
        """*Heat and chill an apple*, and *cook the apple and place in the fridge*: the same thing for both verbs."""
        full: list[str] = []
        for i, clause in enumerate(clauses):
            match = re.fullmatch(rf"(?!{VERB_ON} )([a-z]+)( {PARTICLE})?((?: {PLACE_WORD} .+)?)", clause)
            verb = match and (infinitive(match[1]) or match[1])
            if match and self.is_verb(verb) and len(clauses) > 1:
                if any(re.match(r"[a-z]+ [a-z]", done) for done in full):
                    clause = f"{verb} it{match[2] or ''}{match[3]}"
                elif not match[2] and (object_ := self._object_of(clauses[i + 1 :])):
                    clause = f"{verb} {object_}{match[3]}"
            full.append(clause)
        return full

    def _object_of(self, clauses: list[str]) -> str | None:
        """What the first of the clauses that names a thing does something to."""
        for clause in clauses:
            verb, _, rest = clause.partition(" ")
            thing = re.split(rf"(?:^| ){PLACE_WORD} ", rest)[0]
            if self.is_verb(verb) and thing not in ("", "it", "them"):
                return thing
        return None
