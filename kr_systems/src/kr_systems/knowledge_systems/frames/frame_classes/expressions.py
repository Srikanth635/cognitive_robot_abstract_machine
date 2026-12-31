"""
What conditions are made of, such as ``target.weight <= robot.payload``.  A condition is an object: here a
:class:`Comparison` of two :class:`SlotOf`.  So it can be worked out, compared, searched and queried part by part.

People and language models write it as a text that looks like Python, and that is also how it is saved.  :func:`parse` makes
the object of it, and ``str`` gives the text back.  The text is never run as Python: only the classes below exist, so an
answer of a language model cannot do anything else.
"""

from __future__ import annotations

import abc
import ast
import enum
import functools
import operator
import typing
from collections.abc import Iterator
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.exceptions import FrameError
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value

MAX_LENGTH = 200


class ExpressionError(FrameError):
    """An expression uses something outside the language, or mixes up types."""


class Sign(enum.Enum):
    """How the two sides of a comparison are to each other."""

    IS = "=="
    IS_NOT = "!="
    LESS = "<"
    AT_MOST = "<="
    MORE = ">"
    AT_LEAST = ">="

    def holds(self, left: typing.Any, right: typing.Any) -> bool:
        return WORKED_OUT[self](left, right)


WORKED_OUT: dict[Sign, typing.Callable[..., bool]] = {
    Sign.IS: operator.eq,
    Sign.IS_NOT: operator.ne,
    Sign.LESS: operator.lt,
    Sign.AT_MOST: operator.le,
    Sign.MORE: operator.gt,
    Sign.AT_LEAST: operator.ge,
}


@dataclass(frozen=True)
class Expression(abc.ABC):
    """Something that has a value once it is known what plays the roles in it."""

    binds: typing.ClassVar[int] = 5
    """How tightly it holds together in writing.  What holds less tightly is put in brackets inside of it."""

    @abc.abstractmethod
    def value_in(self, scope: typing.Any) -> typing.Any:
        """
        Its value, with roles looked up as attributes of ``scope``.

        :raises UnknownValue: if a slot it needs is empty.
        """

    @property
    def parts(self) -> tuple[Expression, ...]:
        """What it is directly made of."""
        return ()

    def everything(self) -> Iterator[Expression]:
        """Itself and all that is in it, from left to right."""
        yield self
        for part in self.parts:
            yield from part.everything()

    @property
    def slots(self) -> tuple[SlotOf, ...]:
        """Every slot and role that it mentions."""
        return tuple(part for part in self.everything() if isinstance(part, SlotOf))

    def canonical(self, is_so: bool = True) -> Expression:
        """The same, or the opposite, in the one way in which others look for it."""
        return self if is_so else Not(self)

    def _inside(self, part: Expression, binds: int) -> str:
        return f"({part})" if part.binds < binds else str(part)


@dataclass(frozen=True)
class Fixed(Expression):
    """A value that is always the same."""

    value: Value

    def value_in(self, scope: typing.Any) -> Value:
        is_whole = isinstance(self.value, int) and not isinstance(self.value, bool)
        return float(self.value) if is_whole else self.value

    def __str__(self) -> str:
        return repr(self.value)


@dataclass(frozen=True)
class SlotOf(Expression):
    """What a slot of something holds, such as ``target.weight``, or without a slot what plays a role."""

    role: str
    slot: str = ""
    """If that leads to another thing, a slot of that can follow: ``target.location.clear`` has ``location.clear``."""

    @property
    def path(self) -> tuple[str, ...]:
        return (self.role, *self.slot.split(".")) if self.slot else (self.role,)

    def value_in(self, scope: typing.Any) -> typing.Any:
        from kr_systems.knowledge_systems.frames.frame_classes.frame import UnknownValue

        value = scope
        for name in self.path:
            value = getattr(value, name, None)
            if value is None:
                raise UnknownValue(name)
        return value

    def canonical(self, is_so: bool = True) -> Expression:
        return Comparison(self, Sign.IS, Fixed(is_so)) if self.slot else super().canonical(is_so)

    def __str__(self) -> str:
        return ".".join(self.path)


@dataclass(frozen=True)
class Negative(Expression):
    """A number with its sign turned round."""

    of: Expression
    binds: typing.ClassVar[int] = 4

    @property
    def parts(self) -> tuple[Expression, ...]:
        return (self.of,)

    def value_in(self, scope: typing.Any) -> typing.Any:
        return -self.of.value_in(scope)

    def __str__(self) -> str:
        return f"-{self._inside(self.of, 4)}"


@dataclass(frozen=True)
class Comparison(Expression):
    """Two sides, and how they have to be to each other."""

    left: Expression
    sign: Sign
    right: Expression
    binds: typing.ClassVar[int] = 3

    @property
    def parts(self) -> tuple[Expression, ...]:
        return self.left, self.right

    def value_in(self, scope: typing.Any) -> bool:
        return self.sign.holds(self.left.value_in(scope), self.right.value_in(scope))

    def canonical(self, is_so: bool = True) -> Expression:
        if self.sign not in (Sign.IS, Sign.IS_NOT):
            return super().canonical(is_so)
        if isinstance(self.left, Fixed) and not isinstance(self.right, Fixed):
            return Comparison(self.right, self.sign, self.left).canonical(is_so)
        if isinstance(self.left, SlotOf) and self.left.slot and self.right in (Fixed(True), Fixed(False)):
            if isinstance(self.right.value, bool):  # since True == 1
                held = (self.right.value == (self.sign is Sign.IS)) == is_so
                return Comparison(self.left, Sign.IS, Fixed(held))
        return super().canonical(is_so)

    def __str__(self) -> str:
        return f"{self._inside(self.left, 4)} {self.sign.value} {self._inside(self.right, 4)}"


@dataclass(frozen=True)
class Not(Expression):
    """The opposite of something."""

    of: Expression
    binds: typing.ClassVar[int] = 2

    @property
    def parts(self) -> tuple[Expression, ...]:
        return (self.of,)

    def value_in(self, scope: typing.Any) -> bool:
        return not self.of.value_in(scope)

    def canonical(self, is_so: bool = True) -> Expression:
        return self.of.canonical(not is_so)

    def __str__(self) -> str:
        return f"not {self._inside(self.of, 2)}"


@dataclass(frozen=True)
class Several(Expression):
    """Conditions that are joined."""

    of: tuple[Expression, ...]
    settles: typing.ClassVar[bool]
    """The value of one part that decides the whole, whether or not the others are known."""
    word: typing.ClassVar[str]

    @property
    def parts(self) -> tuple[Expression, ...]:
        return self.of

    def value_in(self, scope: typing.Any) -> bool:
        from kr_systems.knowledge_systems.frames.frame_classes.frame import UnknownValue

        unknown = None
        for part in self.of:
            try:
                if bool(part.value_in(scope)) is self.settles:
                    return self.settles
            except UnknownValue as problem:
                unknown = unknown or problem
        if unknown:
            raise unknown
        return not self.settles

    def __str__(self) -> str:
        return f" {self.word} ".join(self._inside(part, self.binds + 2) for part in self.of)


@dataclass(frozen=True)
class AllOf(Several):
    binds: typing.ClassVar[int] = 1
    settles: typing.ClassVar[bool] = False
    word: typing.ClassVar[str] = "and"

    def canonical(self, is_so: bool = True) -> Expression:
        return AllOf(tuple(part.canonical() for part in self.of)) if is_so else super().canonical(is_so)


@dataclass(frozen=True)
class AnyOf(Several):
    binds: typing.ClassVar[int] = 0
    settles: typing.ClassVar[bool] = True
    word: typing.ClassVar[str] = "or"


# From a text and back ----------------------------------------------------------------------

WRITTEN: dict[type[ast.AST], Sign] = {
    ast.Eq: Sign.IS,
    ast.NotEq: Sign.IS_NOT,
    ast.Lt: Sign.LESS,
    ast.LtE: Sign.AT_MOST,
    ast.Gt: Sign.MORE,
    ast.GtE: Sign.AT_LEAST,
}


@functools.lru_cache(maxsize=4096)
def parse(text: str) -> Expression:
    """
    The object that a text stands for.

    :raises ExpressionError: if anything in it is not allowed.
    """
    if len(text) > MAX_LENGTH:
        raise ExpressionError(f"{text[:40]!r}... is too long.")
    try:
        tree = ast.parse(text, mode="eval").body
    except (SyntaxError, ValueError) as error:
        raise ExpressionError(f"{text!r} is not an expression.") from error
    return _made_of(tree, text)


def _made_of(node: ast.expr, text: str) -> Expression:
    match node:
        case ast.Name(id=name) | ast.Attribute(attr=name) if name.startswith("_"):
            raise ExpressionError(f"{text!r}: there is no slot {name}.")
        case ast.Constant(value=bool() | int() | float() as value):
            return Fixed(value)
        case ast.Name(id=name):
            return SlotOf(name)
        case ast.Attribute(value=ast.Name() | ast.Attribute() as inner, attr=name):
            whole = _made_of(inner, text)
            return SlotOf(whole.role, f"{whole.slot}.{name}" if whole.slot else name)
        case ast.Attribute():
            raise ExpressionError(f"{text!r}: only names have slots.")
        case ast.Compare(left=left, ops=ops, comparators=rest) if all(type(sign) in WRITTEN for sign in ops):
            sides = [Fixed(side.value) if _is_word(side) else _made_of(side, text) for side in (left, *rest)]
            pairs = [Comparison(a, WRITTEN[type(sign)], b) for sign, a, b in zip(ops, sides, sides[1:])]
            return pairs[0] if len(pairs) == 1 else AllOf(tuple(pairs))
        case ast.UnaryOp(op=ast.Not(), operand=operand):
            return Not(_made_of(operand, text))
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            return Negative(_made_of(operand, text))
        case ast.BoolOp(op=joined, values=values):
            return (AnyOf if isinstance(joined, ast.Or) else AllOf)(tuple(_made_of(part, text) for part in values))
    raise ExpressionError(f"{text!r} uses something that is not available: {ast.unparse(node)}.")


def _is_word(node: ast.expr) -> bool:
    """Something like ``'glass'``, which background can be compared with."""
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def paths(text: str) -> list[list[str]]:
    """Every slot an expression mentions, e.g. ``[["target", "weight"], ["robot", "payload"]]``."""
    return [list(slot.path) for slot in parse(text).slots]


def requirement(text: str) -> tuple[str, str] | None:
    """The slot of a role and what it has to hold, if that is all that a condition says, as in ``tool.held == True``."""
    match parse(text):
        case Comparison(left=SlotOf(path=(_, _)) as slot, sign=Sign.IS, right=held):
            return str(slot), str(held)
    return None


def canonical(text: str) -> str:
    """
    The same condition in the one way in which others look for it: ``tool.held``, ``True == tool.held`` and
    ``not tool.held == False`` are ``tool.held == True``.  What cannot be read stays as it is.
    """
    try:
        return str(parse(text).canonical())
    except ExpressionError:
        return text


def evaluate(text: str, scope: typing.Any) -> typing.Any:
    """
    The value of an expression, with names looked up as attributes of ``scope``.

    :raises UnknownValue: if a slot it needs is empty.
    """
    try:
        return parse(text).value_in(scope)
    except TypeError as error:
        raise ExpressionError(f"{text!r} cannot be worked out: {error}.") from error
