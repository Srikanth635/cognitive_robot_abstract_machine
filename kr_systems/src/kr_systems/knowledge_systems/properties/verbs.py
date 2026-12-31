"""
What can be asked about two things at once, as predicates of KRROOD's entity query language (EQL), as everybody writes them who builds on
KRROOD.  They take whatever :meth:`~kr_systems.knowledge_systems.properties.asking.Properties.of` takes, such as annotations of the semantic digital twin.  What is
asked about one thing is in ``predicates.py``.  A variable can stand on either side, and KRROOD can say the query in English::

    set_of(source, target).where(Matches(one=source, other=target, action=Pouring))
    verbalize_expression(entity(thing).where(Affords(thing=thing, action=PickingUp)))
"""

from __future__ import annotations

import typing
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

from kr_systems.knowledge_systems.properties.actions import Action, action_called, disposition_called
from kr_systems.knowledge_systems.properties.asking import known_of
from kr_systems.knowledge_systems.properties.things import Thing
from kr_systems.knowledge_systems.properties.values import NotKnown

Fields = Mapping[str, VerbalizationField]


@dataclass(kw_only=True, eq=False)
class IsA(Triple[Thing, typing.Any]):
    """Whether a thing or action is of a kind, or a special case of it."""

    thing: Thing
    kind: typing.Any

    @property
    def subject(self) -> Thing:
        return self.thing

    @property
    def object(self) -> typing.Any:
        return self.kind

    def __call__(self) -> bool:
        return bool(known_of(self.thing).is_a(self.kind))

    @classmethod
    def _verbalization_fragment_(cls, *, fields: Fields) -> VerbalizationFragment:
        kind = Noun(content=fields["kind"])
        return clause(Noun(content=fields["thing"]), Copula(), WordFragment(text="a kind of"), kind)


@dataclass(kw_only=True, eq=False)
class HasDisposition(Triple[Thing, typing.Any]):
    """Whether a thing has a disposition: a class such as ``Breaking`` or ``Containment``, its name, or its trait such as ``"fragile"``."""

    thing: Thing
    disposition: typing.Any

    @property
    def subject(self) -> Thing:
        return self.thing

    @property
    def object(self) -> typing.Any:
        return self.disposition

    def __call__(self) -> bool:
        wanted = disposition_called(self.disposition)
        return any(isinstance(each, wanted) for each in known_of(self.thing).dispositions)

    @classmethod
    def _verbalization_fragment_(cls, *, fields: Fields) -> VerbalizationFragment:
        which = Noun(content=fields["disposition"])
        return clause(Noun(content=fields["thing"]), VerbForm(form="has"), WordFragment(text="the disposition"), which)


@dataclass(kw_only=True, eq=False)
class Affords(Triple[Thing, Action]):
    """Whether a thing can play a part in an action, or one certain part."""

    thing: Thing
    action: typing.Any
    role: str | None = None

    @property
    def subject(self) -> Thing:
        return self.thing

    @property
    def object(self) -> typing.Any:
        return self.action

    def __call__(self) -> bool:
        if self.role is not None:
            action_called(self.action).role(self.role)  # tells if there is none
        return bool(known_of(self.thing).affords(self.action, self.role))

    @classmethod
    def _verbalization_fragment_(cls, *, fields: Fields) -> VerbalizationFragment:
        return clause(Noun(content=fields["thing"]), VerbForm(form="affords"), Noun(content=fields["action"]))


@dataclass(kw_only=True, eq=False)
class Matches(Triple[Thing, Thing]):
    """
    The dispositional match of Beßler et al.: both have a disposition that affords the same task, and each fits the role of the other's
    trigger.  A plate and a table match for placing, and milk and a bowl for pouring.
    """

    one: Thing
    other: Thing
    action: typing.Any = None
    """Only for this one.  Without it, any will do."""
    role: str | None = None
    """Only if the first one plays this role."""

    @property
    def subject(self) -> Thing:
        return self.one

    @property
    def object(self) -> Thing:
        return self.other

    def __call__(self) -> bool:
        wanted = action_called(self.action) if self.action is not None else None
        return any(
            mine.matches(its)
            for mine in known_of(self.one).affordances
            for its in known_of(self.other).affordances
            if _plays(mine, wanted, self.role)
        )

    @classmethod
    def _verbalization_fragment_(cls, *, fields: Fields) -> VerbalizationFragment:
        return clause(Noun(content=fields["one"]), VerbForm(form="matches"), Noun(content=fields["other"]))


@dataclass(kw_only=True, eq=False)
class CanHarm(Triple[Action, Thing]):
    """Whether something can go wrong with a thing during an action, because of a disposition that the thing has."""

    action: typing.Any
    thing: Thing
    role: str | None = None
    """Only if the thing plays this role."""
    because: typing.Any = None
    """Only because of this disposition, such as ``"tippable"``."""

    @property
    def subject(self) -> typing.Any:
        return self.action

    @property
    def object(self) -> Thing:
        return self.thing

    def __call__(self) -> bool:
        action, thing = action_called(self.action), known_of(self.thing)
        wanted = disposition_called(self.because) if self.because is not None else None
        role = None if self.role is None else action.role(self.role).name
        return any(
            role in (None, danger.role) and isinstance(each, danger.hazard) and not _ruled_out(each)
            for danger in action.dangers
            if _can_be(thing, action, danger.role)
            for each in thing.hazards
            if wanted is None or isinstance(each, wanted)
        )

    @classmethod
    def _verbalization_fragment_(cls, *, fields: Fields) -> VerbalizationFragment:
        return clause(Noun(content=fields["action"]), VerbForm(form="endangers"), Noun(content=fields["thing"]))


def _plays(affordance: typing.Any, wanted: Action | None, role: str | None) -> bool:
    """Whether an affordance is for that action and that role in it, as far as either is said."""
    action = wanted or action_called(affordance.action)
    own = action.role_of(affordance.disposition)
    return own is not None and own == (own if role is None else action.called_before.get(role, role))


def _can_be(thing: Thing, action: Action, role: str) -> bool:
    """Nobody pours from an apple, so pouring does it no harm."""
    return not any(need.is_ruled_out_by(thing) for need in action.needs if need.role == role)


def _ruled_out(hazard: typing.Any) -> bool:
    """Only if the world says that it cannot happen now.  What is not known can still happen."""
    possible = hazard.can_be_realised()
    return not isinstance(possible, NotKnown) and not possible
