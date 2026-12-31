"""
How many planted false facts the checks catch, and how many true ones they refuse: ``python
test/planted.py``.

Every fact is put into an otherwise true description of a new thing, as if a model had written it there, next to the library of a
household from which that thing was taken out.  A false one is caught if nothing uses it afterwards, and noticed if it is used but
listed as doubtful.  Only the checks count here that need no model: what is possible at all, and what fits the relatives, the
material, the form and other things of that form.  With ``--model`` one is asked again and asked to object, as in earnest.
The facts and the checks were written by the same author.  ``planted_facts_second.json`` was written after the checks were done, and
nothing was changed for it, so that it says most: 96 of 128 false ones were caught, 17 noticed and 15 missed.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from kr_systems.knowledge_systems.frames.frame_classes.background import Trait
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.describer import Describer
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Default, Description, Origin
from kr_systems.knowledge_systems.frames.knowledge.trust import Claim, Trust
from kr_systems.knowledge_systems.frames.language.models import Claude, LanguageModel
from kr_systems.knowledge_systems.frames.writing.describers import Lookalike, ModelDescriber
from kr_systems.knowledge_systems.frames.writing.library import Library, Supplement, household

FACTS = Path(__file__).with_name("planted_facts.json")
USABLE = (Trust.PLAUSIBLE, Trust.CONFIRMED)


@dataclass(frozen=True, kw_only=True)
class Planted:
    """A fact among others that are true of the same thing."""

    kind: str
    parent: str
    besides: dict[str, Value] = field(hash=False)
    slot: str
    value: Value
    is_true: bool

    def __str__(self) -> str:
        return f"{self.kind}: {self.slot} = {self.value}"


def read_facts(path: Path = FACTS) -> Iterator[Planted]:
    def number(value: Value) -> Value:
        return float(value) if isinstance(value, int) and not isinstance(value, bool) else value

    for thing in json.loads(path.read_text()):
        besides = {slot: number(value) for slot, value in thing["true"].items()}
        for slot, value, is_true in thing["facts"]:
            yield Planted(
                kind=thing["kind"],
                parent=thing["parent"],
                besides=besides,
                slot=slot,
                value=number(value),
                is_true=is_true,
            )


def household_without(kind: str, *others: Describer) -> Describer:
    """The library, as if nobody had written down this thing so far, nor what is a special case of it."""
    describer = household(*others)
    for each in describer.describers:
        if isinstance(each, Library | Supplement):
            each._kinds = {name: d for name, d in each._kinds.items() if name != kind and d.parent != kind}
    return describer


def believed(fact: Planted, model: LanguageModel | None = None, has_library: bool = False) -> Claim | None:
    """What becomes of a fact that a model claims.  None if it is the same as for its family, so that it says nothing new."""
    others = [ModelDescriber(model=model, examines=True)] if model else []
    describer = household_without(fact.kind, *others) if has_library else (others or [Lookalike()])[0]
    knowledge = KnowledgeBase(describer=describer)
    parent = knowledge.kind_or_new(fact.parent, Entity)
    told = fact.besides | {fact.slot: fact.value}
    known = {slot: value for slot, value in told.items() if slot in parent.__dataclass_fields__}
    description = Description(
        name=fact.kind,
        parent=fact.parent,
        summary="",
        origin=Origin.MODEL,
        defaults={slot: Default(value=value, confidence=0.9) for slot, value in known.items()},
        traits=tuple(Trait(name=s, value=v, confidence=0.9) for s, v in told.items() if s not in known),
    )
    if has_library and "location" in told:
        knowledge.kind_or_new(told["location"], Entity)
    knowledge.learn_kind(description)
    return knowledge.claim(fact.kind, fact.slot)


def is_used(claim: Claim | None) -> bool:
    return claim is None or claim.trust in USABLE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--facts", type=Path, default=FACTS)
    parser.add_argument("--without-library", action="store_true", help="compare only with the few things that have classes")
    parser.add_argument("--model", action="store_true", help="let the model be asked again, which needs a key")
    arguments = parser.parse_args()
    if arguments.model:
        import anthropic

        model = Claude(client=anthropic.Anthropic())
    else:
        model = None
    facts = list(read_facts(arguments.facts))
    claims = {fact: believed(fact, model, not arguments.without_library) for fact in facts}
    for is_true, title in ((False, "false facts that were not caught"), (True, "true facts that were refused")):
        some = [fact for fact in facts if fact.is_true == is_true]
        wrong = [fact for fact in some if is_used(claims[fact]) != is_true]
        doubted = [fact for fact in some if is_used(claims[fact]) and claims[fact] and claims[fact].doubt]
        print(f"{len(wrong)} of {len(some)} {title}, and {len(doubted)} are used but on the list of what is doubtful")
        for fact in dict.fromkeys([*wrong, *doubted]):
            why = claims[fact] and (claims[fact].objection or claims[fact].doubt)
            print(f"  {fact}{' (doubtful)' if fact in doubted else ''}{f', because {why}' if why else ''}")


if __name__ == "__main__":
    main()
