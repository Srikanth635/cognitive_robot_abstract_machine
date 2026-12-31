"""
The verbs of :class:`~kr_systems.knowledge_systems.frames.asking.known.KnownFrame` as predicates of KRROOD's entity query language (EQL), as everybody writes
them who builds on KRROOD: ``Involves(whole=action, part=thing)`` is the same as ``action.involves(thing)``.  Two things are only
possible with these: a variable can stand on one side alone, whichever it is, and KRROOD can say the query in English::

    entity(place).where(BelongsIn(thing=frames.frame("Plate"), place=place))
    verbalize_expression(entity(action).where(Causes(frame=action, state="clean")))
    # Find a KnownAction such that it causes 'clean'

Whatever stands in them is a frame, the name of one, or whatever else :meth:`~kr_systems.knowledge_systems.frames.asking.frames.Frames.frame` takes, such as an
annotation of the semantic digital twin: ``BelongsIn(thing=mug, place=table)``.  What fills a slot is asked for in ``predicates.py``.
"""

from __future__ import annotations

import typing
from abc import ABC
from collections.abc import Mapping
from dataclasses import dataclass

from krrood.entity_query_language.predicate import Triple, VerbalizationField
from krrood.entity_query_language.verbalization.fragments.base import (
    VerbalizationFragment,
    WordFragment,
)
from krrood.entity_query_language.verbalization.vocabulary.parts_of_speech import (
    Copula,
    Noun,
    VerbForm,
    clause,
)

from kr_systems.knowledge_systems.frames.frame_classes.slots import Value
from kr_systems.knowledge_systems.frames.asking.in_use import known_of
from kr_systems.knowledge_systems.frames.asking.known import KnownFrame, KnownState

Fields = Mapping[str, VerbalizationField]


@dataclass(kw_only=True, eq=False)
class IsA(Triple[KnownFrame, KnownFrame]):
    """Whether a frame is another one, or a special case of it."""

    frame: KnownFrame
    kind: typing.Any

    @property
    def subject(self) -> KnownFrame:
        return self.frame

    @property
    def object(self) -> typing.Any:
        return self.kind

    def __call__(self) -> bool:
        return bool(known_of(self.frame).is_a(self.kind))

    @classmethod
    def _verbalization_fragment_(cls, *, fields: Fields) -> VerbalizationFragment:
        return _being(fields, "a kind of", "frame", "kind")


IsAKindOf = IsA
"""The same under a name that the property system does not have, for a query with both."""


@dataclass(kw_only=True, eq=False)
class HasSlot(Triple[KnownFrame, str]):
    """Whether a frame has a slot at all, whatever is in it: only what is open or closed has the slot open."""

    frame: KnownFrame
    slot: str

    @property
    def subject(self) -> KnownFrame:
        return self.frame

    @property
    def object(self) -> str:
        return self.slot

    def __call__(self) -> bool:
        return bool(known_of(self.frame).has_slot(self.slot))

    @classmethod
    def _verbalization_fragment_(cls, *, fields: Fields) -> VerbalizationFragment:
        slot = Noun(content=fields["slot"])
        return clause(Noun(content=fields["frame"]), VerbForm(form="has"), WordFragment(text="a slot"), slot)


@dataclass(kw_only=True, eq=False)
class IsFixed(Triple[KnownFrame, str]):
    """Whether what a frame has in a slot is always so, and not only usual."""

    frame: KnownFrame
    slot: str

    @property
    def subject(self) -> KnownFrame:
        return self.frame

    @property
    def object(self) -> str:
        return self.slot

    def __call__(self) -> bool:
        return bool(known_of(self.frame).is_fixed(self.slot))

    @classmethod
    def _verbalization_fragment_(cls, *, fields: Fields) -> VerbalizationFragment:
        slot = Noun(content=fields["slot"])
        return clause(
            Noun(content=fields["frame"]),
            WordFragment(text="always"),
            VerbForm(form="has"),
            WordFragment(text="the same"),
            slot,
        )


@dataclass(kw_only=True, eq=False)
class IsDoubtful(Triple[KnownFrame, str]):
    """Whether a person should look at what was said of a slot of a frame, since it is unlike similar things."""

    frame: KnownFrame
    slot: str

    @property
    def subject(self) -> KnownFrame:
        return self.frame

    @property
    def object(self) -> str:
        return self.slot

    def __call__(self) -> bool:
        return bool(known_of(self.frame).is_doubtful(self.slot))

    @classmethod
    def _verbalization_fragment_(cls, *, fields: Fields) -> VerbalizationFragment:
        slot = Noun(content=fields["slot"])
        return clause(Noun(content=fields["frame"]), VerbForm(form="has"), WordFragment(text="a doubtful"), slot)


@dataclass(kw_only=True, eq=False)
class Involves(Triple[KnownFrame, KnownFrame]):
    """Whether something usually plays a part in something else."""

    whole: KnownFrame
    part: typing.Any
    role: str | None = None
    """Only in this role of an action or event."""

    @property
    def subject(self) -> KnownFrame:
        return self.whole

    @property
    def object(self) -> typing.Any:
        return self.part

    def __call__(self) -> bool:
        return bool(known_of(self.whole).involves(self.part, self.role))

    @classmethod
    def _verbalization_fragment_(cls, *, fields: Fields) -> VerbalizationFragment:
        role = _given(fields, "role")
        added = [WordFragment(text=f"as its {role}")] if role else []
        return clause(Noun(content=fields["whole"]), VerbForm(form="involves"), Noun(content=fields["part"]), *added)


@dataclass(kw_only=True, eq=False)
class BelongsIn(Triple[KnownFrame, KnownFrame]):
    """Whether a thing is usually kept somewhere."""

    thing: KnownFrame
    place: typing.Any

    @property
    def subject(self) -> KnownFrame:
        return self.thing

    @property
    def object(self) -> typing.Any:
        return self.place

    def __call__(self) -> bool:
        return bool(known_of(self.thing).belongs_in(self.place))


@dataclass(kw_only=True, eq=False)
class CouldGoIn(Triple[KnownFrame, KnownFrame]):
    """Whether a thing is usually kept somewhere, or could be if nothing of that is there."""

    thing: KnownFrame
    place: typing.Any

    @property
    def subject(self) -> KnownFrame:
        return self.thing

    @property
    def object(self) -> typing.Any:
        return self.place

    def __call__(self) -> bool:
        return bool(known_of(self.thing).could_go_in(self.place))

    @classmethod
    def _verbalization_fragment_(cls, *, fields: Fields) -> VerbalizationFragment:
        return _being(fields, "able to go in", "thing", "place")


@dataclass(kw_only=True, eq=False)
class IsUsedIn(Triple[KnownFrame, KnownFrame]):
    """Whether people usually do something with a thing."""

    thing: KnownFrame
    action: typing.Any

    @property
    def subject(self) -> KnownFrame:
        return self.thing

    @property
    def object(self) -> typing.Any:
        return self.action

    def __call__(self) -> bool:
        return bool(known_of(self.thing).is_used_in(self.action))

    @classmethod
    def _verbalization_fragment_(cls, *, fields: Fields) -> VerbalizationFragment:
        return _being(fields, "used in", "thing", "action")


@dataclass(kw_only=True, eq=False)
class CouldBeUsedIn(Triple[KnownFrame, KnownFrame]):
    """Whether people usually do something with a thing, or the action at least allows such things."""

    thing: KnownFrame
    action: typing.Any

    @property
    def subject(self) -> KnownFrame:
        return self.thing

    @property
    def object(self) -> typing.Any:
        return self.action

    def __call__(self) -> bool:
        return bool(known_of(self.thing).could_be_used_in(self.action))

    @classmethod
    def _verbalization_fragment_(cls, *, fields: Fields) -> VerbalizationFragment:
        return _being(fields, "of use in", "thing", "action")


@dataclass(kw_only=True, eq=False)
class AboutState(Triple[KnownFrame, KnownState], ABC):
    """A verb that has a state for its object: that something is so, or with ``value`` that a slot holds something else."""

    frame: KnownFrame
    state: str | KnownState
    value: Value = True
    of: typing.Any = None
    """What it has to be about.  The same variable in two conditions is the same thing."""

    @property
    def subject(self) -> KnownFrame:
        return self.frame

    @property
    def object(self) -> str | KnownState:
        return self.state

    @classmethod
    def _verbalization_fragment_(cls, *, fields: Fields) -> VerbalizationFragment:
        value, said = _given(fields, "value", True), [Noun(content=fields["state"])]
        if value is not True:
            said.append(WordFragment(text=f"to be {value}"))
        if _given(fields, "of") is not None:
            said += [WordFragment(text="for"), Noun(content=fields["of"])]
        return clause(Noun(content=fields["frame"]), VerbForm(form=cls.__name__.lower()), *said)


@dataclass(kw_only=True, eq=False)
class Requires(AboutState):
    """Whether something has to be so for it."""

    def __call__(self) -> bool:
        return bool(known_of(self.frame).requires(self.state, self.value, self.of))


@dataclass(kw_only=True, eq=False)
class Causes(AboutState):
    """Whether something becomes so by it, or may become so."""

    def __call__(self) -> bool:
        return bool(known_of(self.frame).causes(self.state, self.value, self.of))


@dataclass(kw_only=True, eq=False)
class Enables(Triple[KnownFrame, KnownFrame]):
    """Whether one brings about something that the other one requires, of the same thing."""

    first: KnownFrame
    then: typing.Any

    @property
    def subject(self) -> KnownFrame:
        return self.first

    @property
    def object(self) -> typing.Any:
        return self.then

    def __call__(self) -> bool:
        return bool(known_of(self.first).enables(self.then))


@dataclass(kw_only=True, eq=False)
class CallsFor(Triple[KnownFrame, KnownFrame]):
    """Whether something else is usually done for it."""

    frame: KnownFrame
    other: typing.Any

    @property
    def subject(self) -> KnownFrame:
        return self.frame

    @property
    def object(self) -> typing.Any:
        return self.other

    def __call__(self) -> bool:
        return bool(known_of(self.frame).calls_for(self.other))


@dataclass(kw_only=True, eq=False)
class Precedes(Triple[KnownFrame, KnownFrame]):
    """Whether one usually comes before the other."""

    first: KnownFrame
    then: typing.Any

    @property
    def subject(self) -> KnownFrame:
        return self.first

    @property
    def object(self) -> typing.Any:
        return self.then

    def __call__(self) -> bool:
        return bool(known_of(self.first).precedes(self.then))


def _given(fields: Fields, name: str, otherwise: typing.Any = None) -> typing.Any:
    """What stands in a field, which KRROOD leaves out if the query says nothing of it."""
    return fields[name].value if name in fields else otherwise


def _being(fields: Fields, words: str, subject: str, other: str) -> VerbalizationFragment:
    """Such as "is able to go in", which the name of the class does not give by itself."""
    return clause(Noun(content=fields[subject]), Copula(), WordFragment(text=words), Noun(content=fields[other]))
