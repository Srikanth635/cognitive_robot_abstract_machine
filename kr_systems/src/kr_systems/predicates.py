"""
The forms that everything can be asked in, which are those of CRAM's own predicates: a class with named arguments that KRROOD evaluates inside of
a query and can say in English.  What is yes or no is a :class:`YesOrNo`, such as ``IsFragile(thing=mug)``, and what has a value is a
:class:`ValueOf`, such as ``WeightOf(thing=mug) < 0.5``.  What is asked about two things at once is a ``Triple`` of KRROOD.

A predicate holds only if it is known to be so, and ``not_`` turns that around, as everywhere in EQL.  ``IsFragile(thing=mug) == False`` finds only
what is known not to be fragile, and ``== None`` what is not known.
"""

from __future__ import annotations

import abc
import typing
from dataclasses import dataclass

from krrood.entity_query_language.predicate import Predicate, RenderedFields, SymbolicFunction
from krrood.entity_query_language.verbalization.fragments.base import VerbalizationFragment
from krrood.entity_query_language.verbalization.vocabulary.parts_of_speech import (
    FunctionVerbalizationTemplates,
    Noun,
    predicate_clause,
)

from kr_systems.statements import Standing, Statement, Trust


class YesOrNo(Predicate, abc.ABC):
    """Whether something is so."""

    about: typing.ClassVar[str] = "thing"
    """The field that says what it is asked about."""

    @property
    @abc.abstractmethod
    def said(self) -> typing.Any:
        """True, False or what is not known."""

    def __call__(self) -> bool:
        return bool(self.said)

    def __eq__(self, other: object) -> bool:
        return self is other or bool(self.said == other)

    def __ne__(self, other: object) -> bool:
        return self is not other and bool(self.said != other)

    __hash__ = object.__hash__

    @classmethod
    def _verbalization_fragment_(cls, *, fields: RenderedFields) -> VerbalizationFragment:
        return predicate_clause(cls, Noun(content=fields[cls.about]))


class ValueOf(SymbolicFunction, abc.ABC):
    """What something has as one of its properties.  KRROOD reads from the return type of ``__call__`` what the query gives."""

    about: typing.ClassVar[str] = "thing"

    @classmethod
    def _verbalization_fragment_(cls, *, fields: RenderedFields) -> VerbalizationFragment:
        noun = type(cls.__name__.removesuffix("Of"), (), {})
        return FunctionVerbalizationTemplates.possessive(Noun(content=fields[cls.about]), function_class=noun)


def made[Base: (type[YesOrNo], type[ValueOf])](
    base: Base,
    called: str,
    doc: str,
    *,
    module: str,
    about: str = "thing",
    holds: type | None = None,
    **fixed: typing.Any,
) -> Base:
    """
    A predicate for one property, for systems whose predicates follow from what their objects have.

    :param base: a subclass of :class:`YesOrNo` or :class:`ValueOf` that knows how to look something up.
    :param module: where the class will be found.
    :param about: the name of its argument.
    :param holds: for a :class:`ValueOf`, the type of the value.
    :param fixed: further attributes of the class, such as the name of the property.
    """
    content = {"__module__": module, "__doc__": doc, "about": about, "__annotations__": {about: typing.Any}, **fixed}
    if holds is not None:

        def __call__(self: ValueOf) -> typing.Any:
            return base.__call__(self)

        __call__.__annotations__["return"] = holds
        content["__call__"] = __call__
    return dataclass(kw_only=True, eq=False)(type(called, (base,), content))


# Where a statement is from, the same for all systems ------------------------------------------------------


@dataclass(kw_only=True, eq=False)
class IsHypothesis(YesOrNo):
    """Whether a statement rests on the word of a language model, or is an expectation.  It stays so, whatever was observed since."""

    about: typing.ClassVar[str] = "statement"
    statement: Statement

    @property
    def said(self) -> bool:
        return self.statement.is_hypothesis


@dataclass(kw_only=True, eq=False)
class StandingOf(ValueOf):
    """What observations say to a statement so far."""

    about: typing.ClassVar[str] = "statement"
    statement: Statement

    def __call__(self) -> Standing:
        return self.statement.standing


@dataclass(kw_only=True, eq=False)
class TrustOf(ValueOf):
    """How far a statement can be relied on."""

    about: typing.ClassVar[str] = "statement"
    statement: Statement

    def __call__(self) -> Trust:
        return self.statement.trust


@dataclass(kw_only=True, eq=False)
class SaidBy(ValueOf):
    """The language model whose word a statement rests on, or None."""

    about: typing.ClassVar[str] = "statement"
    statement: Statement

    def __call__(self) -> str:  # or None; KRROOD reads from this what the query gives
        return self.statement.said_by

    @classmethod
    def _verbalization_fragment_(cls, *, fields: RenderedFields) -> VerbalizationFragment:
        return FunctionVerbalizationTemplates.possessive(
            Noun(content=fields[cls.about]), function_class=type("Author", (), {})
        )
