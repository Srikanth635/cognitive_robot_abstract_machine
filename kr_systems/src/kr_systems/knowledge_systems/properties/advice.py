"""
What a careful person would tell somebody who is about to do something with certain things.  It is advice: nothing here refuses or changes an
action, and whoever carries it out decides.
"""

from __future__ import annotations

import enum
import typing
from collections.abc import Mapping
from dataclasses import dataclass

from kr_systems import Happening

from kr_systems.knowledge_systems.properties.actions import Action, Danger, Need, action_called
from kr_systems.knowledge_systems.properties.dispositions import Blockage, Filling, Hazard
from kr_systems.knowledge_systems.properties.things import Thing
from kr_systems.knowledge_systems.properties.values import NOT_KNOWN, Care, NotKnown, PropertyError


class About(enum.StrEnum):
    """What a piece of advice is about."""

    DOES_NOT_SUIT = "does not suit"
    """Something that the thing would need for its role, but does not have, or that keeps it from playing it now, such as being full."""
    NOT_KNOWN = "not known"
    """The same, or whether something can go wrong, but nobody can say."""
    CARE = "care"
    """Something can go wrong, and this is what prevents it."""
    MEASURE = "measure"
    """A number that is good to know beforehand."""


@dataclass(frozen=True, kw_only=True, repr=False)
class Advice:
    """One piece of advice."""

    action: Action
    role: str
    thing: Thing
    about: About
    words: str
    because: str
    confidence: float
    """How sure what it rests on is."""
    trait: str = ""
    """The disposition behind it, such as fragile."""
    care: tuple[Care, ...] = ()
    """What to do, in words that a program can compare."""
    is_unseen: bool = False
    """Whether it is about a danger that takes a state which nobody has seen, such as being hot."""

    @property
    def is_assumed(self) -> bool:
        """Whether a look at the thing could change it."""
        return self.confidence < 1

    def __repr__(self) -> str:
        return f"{self.role} ({self.thing}): {self.words}, because {self.because} ({self.confidence:.2f})"


def advise(action: typing.Any, things: Mapping[str, Thing | NotKnown]) -> list[Advice]:
    """
    :param things: what plays each role, by the name of the role.  Roles can be left out.
    :raises NoSuchName: if the action has no such role.
    """
    wanted = action_called(action)
    known: dict[str, Thing] = {}
    for called, thing in things.items():
        role = wanted.role(called).name
        if role in known:
            raise PropertyError(f"The {role} of {wanted} is there twice, once as {called}.")
        known[role] = thing
    known = {role: thing for role, thing in known.items() if not isinstance(thing, NotKnown)}
    found = [*_suited(wanted, known), *_careful(wanted, known), *_measures(wanted, known)]
    order = list(About)
    return sorted(found, key=lambda each: (order.index(each.about), -each.confidence))


def _suited(action: Action, things: Mapping[str, Thing]) -> typing.Iterator[Advice]:
    for need in action.needs:
        if (thing := things.get(need.role)) is None:
            continue
        found = thing.details(need.trait)
        if found.value is True:
            yield from _hindered(action, need, thing)
            continue
        if need.is_met_by(thing):
            continue
        about = About.NOT_KNOWN if found.value is NOT_KNOWN else About.DOES_NOT_SUIT
        suits = need.disposition.suits or need.trait
        words = f"nobody can say whether it is {suits}" if about is About.NOT_KNOWN else f"it is not {suits}"
        yield Advice(
            action=action, role=need.role, thing=thing, about=about, words=words, because=found.because,
            confidence=found.confidence, trait=need.trait,
        )  # fmt: skip
    obstacle = things.get("obstacle")
    if obstacle is not None and any(isinstance(each, Blockage) for each in obstacle.dispositions):
        found = obstacle.details("blocking")
        yield Advice(
            action=action, role="obstacle", thing=obstacle, about=About.CARE, words="go around it",
            because=found.because, confidence=found.confidence, trait="blocking",
        )  # fmt: skip


def _hindered(action: Action, need: Need, thing: Thing) -> typing.Iterator[Advice]:
    """What the thing is good for as such, but not as it is now."""
    hindered_by = need.disposition.hindered_by
    if hindered_by is not None and hindered_by.holds_for(thing) is True:
        found = thing.details(hindered_by.property)
        yield Advice(
            action=action, role=need.role, thing=thing, about=About.DOES_NOT_SUIT, words=hindered_by.words,
            because=found.because, confidence=found.confidence, trait=need.trait,
        )  # fmt: skip


def _careful(action: Action, things: Mapping[str, Thing]) -> typing.Iterator[Advice]:
    """What can go wrong with the things and how to prevent it, and of what nobody can say whether it could."""
    done: set[tuple[str, type[Hazard]]] = set()
    yield from _not_known(action=action, things=things)
    for danger in action.dangers:
        thing = things.get(danger.role)
        if thing is None or (danger.role, danger.hazard) in done:
            continue
        done.add((danger.role, danger.hazard))
        for hazard in thing.hazards:
            if isinstance(hazard, danger.hazard) and (advice := _against(action, danger, hazard, things)):
                yield advice


def _not_known(*, action: Action, things: Mapping[str, Thing]) -> typing.Iterator[Advice]:
    """For each thing, the dangers of which nobody can say whether there are any, so that saying nothing means that there are none."""
    for role, thing in things.items():
        traits = dict.fromkeys(danger.hazard.trait for danger in action.dangers if danger.role == role)
        open_ones = [found for trait in traits if not (found := thing.details(trait)).is_known]
        if open_ones:
            yield Advice(
                action=action, role=role, thing=thing, about=About.NOT_KNOWN,
                words=f"nobody can say whether it is {' or '.join(each.name for each in open_ones)}",
                because="; ".join(dict.fromkeys(each.because for each in open_ones)), confidence=0.0,
            )  # fmt: skip


def _against(action: Action, danger: Danger, hazard: Hazard, things: Mapping[str, Thing]) -> Advice | None:
    possible = hazard.can_be_realised()
    if not isinstance(possible, NotKnown) and not possible:
        return None
    destination = things.get("destination")
    if danger.trait == "rollable" and destination is not None and destination.hollow == True:
        return None  # its rim holds it
    care = tuple(each for each in hazard.care_for() if _is_of_use(each, action, danger.role))
    given = f" (as long as {hazard.given})" if hazard.given and possible is not True else ""
    return Advice(
        action=action, role=danger.role, thing=hazard.bearer, about=About.CARE,
        words=f"{', '.join(care) or 'take care'}: if {hazard.trigger}, {hazard.then}{given}", because=hazard.because,
        confidence=hazard.confidence, trait=hazard.trait, care=care, is_unseen=hazard.is_unseen,
    )  # fmt: skip


def _is_of_use(care: Care, action: Action, role: str) -> bool:
    """What is emptied cannot be kept upright, and there is no edge to mind unless something is put down."""
    if care == Care.UPRIGHT:
        return Happening.EMPTIED not in action.happens_to(role)
    return care != Care.AWAY_FROM_THE_EDGE or bool(action.happens_to(role) & {Happening.SET_DOWN, Happening.LET_GO})


def _measures(action: Action, things: Mapping[str, Thing]) -> typing.Iterator[Advice]:
    """How far the hand has to open and what it has to carry, for what is lifted, and how much fits into what is filled."""
    for role, thing in things.items():
        if Happening.LIFTED in (happenings := action.happens_to(role)):
            yield from _measure(action, role, thing, "grip_width", "the hand has to open further than {}")
            yield from _measure(action, role, thing, "weight", _weight_words(thing))
        if Happening.FILLED in happenings and thing.fillable is True:
            yield from _measure(action, role, thing, "capacity", "stop well before {} are in it", Filling.trait)
            yield from _measure(action, role, thing, "opening_width", "the opening to hit is {} wide", Filling.trait)


def _weight_words(thing: Thing) -> str:
    """Of a vessel of which nobody says how full it is, both ends are told."""
    weight = thing.weight
    if thing.details("weight").rests_on == ("empty_weight",):
        up_to = "" if weight.high is NOT_KNOWN else f", and up to {weight.high:.3g} {weight.unit} if it is full of water"
        return "it weighs about {} when it is empty" + up_to
    return "it weighs about {}"


def _measure(
    action: Action, role: str, thing: Thing, name: str, words: str, trait: str = ""
) -> typing.Iterator[Advice]:
    found = thing.details(name)
    if found.is_known:
        yield Advice(
            action=action, role=role, thing=thing, about=About.MEASURE, words=words.format(found.value),
            because=found.because, confidence=found.confidence, trait=trait,
        )  # fmt: skip
