"""
Conditions as they are written in a frame, turned into conditions of KRROOD's entity query language (EQL).  What is stored stays the
text and the objects of ``expressions.py``, since a language model writes them and they belong to no variable yet.
"""

from __future__ import annotations

import typing

from krrood.entity_query_language.factories import and_, not_, or_

from kr_systems.knowledge_systems.frames.frame_classes.expressions import (
    WORKED_OUT,
    AllOf,
    AnyOf,
    Comparison,
    Expression,
    Fixed,
    Negative,
    Not,
    Sign,
    SlotOf,
)

NEEDS_BOTH = (Sign.AT_MOST, Sign.AT_LEAST, Sign.LESS, Sign.MORE)
"""Comparisons that Python refuses if one side is not known."""


def symbolic(expression: Expression, scope: typing.Any) -> typing.Any:
    """
    :param scope: where the roles are attributes that EQL can follow: a variable, or an action whose roles are filled with some.
    :return: The same condition or value in EQL.  What is not known fulfils no condition, except that it is not something.
    """
    match expression:
        case Fixed(value=value):
            return value
        case SlotOf():
            found = scope
            for name in expression.path:
                found = getattr(found, name)
            return found
        case Negative(of=of):
            return -symbolic(of, scope)
        case Comparison(left=left, sign=sign, right=right):
            sides = [symbolic(side, scope) for side in (left, right)]
            compared = WORKED_OUT[sign](*sides)
            if sign not in NEEDS_BOTH:
                return compared
            known = [side != None for side, said in zip(sides, (left, right)) if not isinstance(said, Fixed)]  # noqa: E711
            return and_(*known, compared)
        case Not(of=of):
            return not_(symbolic(of, scope))
        case AllOf(of=parts):
            return and_(*(symbolic(part, scope) for part in parts))
        case AnyOf(of=parts):
            return or_(*(symbolic(part, scope) for part in parts))
    raise TypeError(f"Nothing in EQL is like {expression!r}.")
