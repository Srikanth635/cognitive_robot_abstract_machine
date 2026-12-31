"""
Where a frame belongs among the others.  A library that grows stays of use only if every new thing hangs under the closest
family there is, says only how it differs from that, and does not end up beside everything else under Item or Vessel.
What is said of a family is then true of all its members, and a question about bottles finds the wine bottle.

The rules here are examined for every new frame, whoever describes it: a person, a language model or a world model.
"""

from __future__ import annotations

import dataclasses
import re
import typing

from kr_systems.knowledge_systems.frames.frame_classes.applicable_states import applicable_states_of
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item, Substance, Surface
from kr_systems.knowledge_systems.frames.frame_classes.materials import Material
from kr_systems.knowledge_systems.frames.frame_classes.naming import is_a_sort_of
from kr_systems.knowledge_systems.frames.frame_classes.parts import Part
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Default, Description, Origin
from kr_systems.knowledge_systems.frames.knowledge.wording import Wording, household_words, words_in

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase

SWEEPING = ("Entity", "Item", "Surface", "Vessel", "Substance", "Liquid")
"""Kinds that are so general that being one says next to nothing.  What is below them has to be a family of its own."""

BRANCHES: tuple[type[Entity], ...] = (Item, Surface, Substance, Part, Material)
"""What has nothing in common.  A laundry basket is a place, so that it is no basket to be carried says nothing against it."""

GUESSED = (Origin.BORROWED, Origin.WORLD_MODEL, Origin.DERIVED)
"""Who only guesses says so, or knows no more than a name.  That is neither held to these rules nor a reason for them."""

ENDS_OF_A_NOUN = re.compile(
    r"\s*(?:[,.;:(]|\b(?:with|that|which|of|for|to|in|on|from|and|or|where|whose|below|under|above|behind|at|by|used|made|kept|people|between)\b)"
)

ALIKE = 0.15
"""How far two confidences may be apart and still say the same."""


def branch(knowledge: KnowledgeBase, name: str) -> type[Entity]:
    return next((each for each in BRANCHES if knowledge.is_kind_of(name, each.__name__)), Entity)


def what_it_is_called(summary: str) -> str:
    """The noun that a definition begins with: *a tall carton of milk* is a TallCarton."""
    words = re.sub(r"^\W*(?:an?|the|some|any)\s+", "", summary.strip(), flags=re.IGNORECASE)
    if end := ENDS_OF_A_NOUN.search(words):
        words = words[: end.start()]
    return "".join(word.capitalize() for word in re.findall(r"[A-Za-z]+", words))


def closer_family(knowledge: KnowledgeBase, descriptions: tuple[Description, ...]) -> tuple[str, str] | None:
    """
    The family that the last of these should be in instead of its parent, and what speaks for it: its own name, another
    word for it or the way it is described.
    """
    name, parent, summary = descriptions[-1].name, descriptions[-1].parent, descriptions[-1].summary
    met = [kind.__name__ for kind in knowledge.kinds if knowledge.origin(kind) not in GUESSED]
    known = [*met, *knowledge.describer.kind_names]
    names = [each for each in dict.fromkeys(known) if each not in (name, *SWEEPING)]
    top = descriptions[0].parent
    same = branch(knowledge, top)
    lineage = [*(each.name for each in descriptions), *_families(knowledge, top)]

    def fits(general: str) -> bool:
        above = _families(knowledge, general)
        return general not in lineage and name not in above and same.__name__ in above

    if found := [each for each in names if is_a_sort_of(name, each) and fits(each)]:
        return max(found, key=lambda each: len(words_in(each))), "its name says so"
    if (word := household_words()["things"].get(name)) and word in names and fits(word):
        if parent in _families(knowledge, word):
            return word, "that is another word for it"
    called = what_it_is_called(summary)
    for each in names:
        is_said = called == each or is_a_sort_of(called, each)
        if is_said and fits(each) and parent in _families(knowledge, each):
            return each, "its description says so"
    return None


def _families(knowledge: KnowledgeBase, name: str) -> list[str]:
    """A kind and everything above it, whether it was met yet or is only on file."""
    found = []
    while name not in found:
        found.append(name)
        if knowledge.knows(name):
            return [*found, *(k.__name__ for k in knowledge.kind(name).lineage()[::-1] if k.__name__ != name)]
        if (above := knowledge.describer.parent_of(name)) is None:
            break
        name = above
    return found


def branch_for(knowledge: KnowledgeBase, name: str, otherwise: type[Entity]) -> type[Entity]:
    """The branch that something is in, even if it is only on file so far."""
    families = _families(knowledge, name)
    return next((each for each in BRANCHES if each.__name__ in families), otherwise)


def family_towards(knowledge: KnowledgeBase, parent: str, like: str) -> str:
    """
    The family right below a very general parent that something else is in which is much like the new thing, or the parent itself if it
    says enough or the other one is elsewhere.
    """
    if parent not in SWEEPING or not knowledge.knows(like):
        return parent
    lineage = [kind.__name__ for kind in knowledge.kind(like).lineage()]
    families = families_below(knowledge, parent)
    return next((name for name in lineage if name in families), parent)


def is_a_family(knowledge: KnowledgeBase, name: str) -> bool:
    """Whether something else on file or already known is a sort of it."""
    describer = knowledge.describer
    return any(describer.parent_of(each) == name for each in describer.kind_names) or any(
        kind.__base__.__name__ == name for kind in knowledge.kinds
    )


def families_below(knowledge: KnowledgeBase, parent: str) -> list[str]:
    """What a sweeping kind is divided into: the kinds right below it that have others below them."""
    describer = knowledge.describer
    parents = {kind.__name__: kind.__base__.__name__ for kind in knowledge.kinds if kind is not Entity}
    parents |= {name: above for name in describer.kind_names if (above := describer.parent_of(name))} | parents
    return sorted({name for name in parents.values() if parents.get(name) == parent and name not in SWEEPING})


def misplaced(knowledge: KnowledgeBase, descriptions: tuple[Description, ...]) -> list[str]:
    """
    What is wrong with where a new kind is put, as sentences.  It comes last, after new families above it.  Who has a
    reason to put it somewhere else can give that, and it is kept with the frame.
    """
    *_, new = descriptions
    if new.why_here.strip() or new.origin in GUESSED:
        return []
    if found := closer_family(knowledge, descriptions):
        family, why = found
        return [
            f"{new.name} belongs under {family} and not under {new.parent}, because {why}. Take {family} as the "
            f"parent, or say under why_here what speaks against it."
        ]
    if (
        new.parent in SWEEPING
        and not is_a_family(knowledge, new.name)
        and (families := families_below(knowledge, new.parent))
    ):
        return [
            f"{new.name} is put right under {new.parent}, which says next to nothing about it. Take the closest of its "
            f"families as the parent, which are {', '.join(families)}, or describe the family that is missing under "
            f"between. If it is really like nothing else, say under why_here why."
        ]
    return []


def only_what_differs(knowledge: KnowledgeBase, description: Description) -> Description:
    """The same without what holds for the whole family anyway.  What is said twice has to be corrected twice."""
    if not knowledge.knows(description.parent):
        return description
    parent = knowledge.kind(description.parent)
    slots = {
        name: Default(
            value=slot.typical,
            confidence=slot.confidence,
            others=slot.alternatives,
            least=slot.usual_range[0] if slot.usual_range else None,
            most=slot.usual_range[1] if slot.usual_range else None,
        )
        for name, slot in knowledge.slots(parent).items()
        if slot.typical is not None
    }
    traits = tuple(
        each
        for each in description.traits
        if not (each.name in slots and _is_the_same(_default_of(each), slots[each.name]))
    )
    states = applicable_states_of(parent)
    return dataclasses.replace(
        description,
        defaults={n: d for n, d in description.defaults.items() if not (n in slots and _is_the_same(d, slots[n]))},
        traits=traits,
        serves=() if set(description.serves) == set(knowledge.purposes(parent)) else description.serves,
        applicable_states=tuple(each for each in description.applicable_states if each not in states),
    )


def _default_of(trait: typing.Any) -> Default:
    return Default(value=trait.value, confidence=trait.confidence, least=trait.least, most=trait.most)


def _is_the_same(new: Default, inherited: Default) -> bool:
    return (
        new.value == inherited.value
        and (new.least is None or (new.least, new.most) == (inherited.least, inherited.most))
        and (not new.others or dict(new.others) == dict(inherited.others))
        and abs(new.confidence - inherited.confidence) <= ALIKE
    )


def get_to_know_families(knowledge: KnowledgeBase, bound: type[Entity]) -> None:
    """
    Take in every family on file that something new could belong to, before a language model is asked for one.  It can only
    choose among what it is shown.  Nobody is asked anything for that.
    """
    usual = knowledge.describer
    if (on_file := usual.by_heart()) is None:
        return
    parents = {on_file.parent_of(name) for name in on_file.kind_names}
    knowledge.describer = on_file
    try:
        for name in sorted(parent for parent in parents if parent and not knowledge.knows(parent)):
            if bound.__name__ in _families(knowledge, name):
                Wording(knowledge=knowledge).get_to_know(name)
    finally:
        knowledge.describer = usual
