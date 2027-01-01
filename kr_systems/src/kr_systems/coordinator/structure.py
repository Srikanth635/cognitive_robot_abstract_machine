"""
What is kept is made of these objects, and none of them is a sentence. They say what
something is by their class and by what they are linked to, so a query can follow the
links. Two are the same if their class and all their parts are, where a number counts as
an :class:`Amount` and a :func:`note` does not count.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import hashlib
import json
import math
import sys
from dataclasses import dataclass

from krrood.utils import recursive_subclasses
from typing_extensions import (
    Any,
    Callable,
    ClassVar,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)

from kr_systems.coordinator.exceptions import StructureNameNotUnique, UnknownStructure

# %% what all of them have in common


def note(default: str = "") -> Any:
    """
    :return: A field for a sentence that somebody can read.
    """
    return dataclasses.field(
        default=default, compare=False, repr=False, metadata={"is_note": True}
    )


@dataclass(frozen=True, kw_only=True)
class Structure:
    """
    Something that can be kept. It is made once and does not change.

    Its fields are other structures, tuples of them, words from a fixed list, numbers and
    names of classes.
    """

    is_about_a_thing: ClassVar[bool] = False
    """
    Whether it says itself what a thing in the step is like. What it means then follows
    from that, whatever else the thing is.
    """

    @property
    def role_it_is_about(self) -> str | None:
        """
        The role of the thing that it is about, if it is about one.
        """
        return vars(self).get("role") if self.is_about_a_thing else None

    @property
    def trait_of_a_thing(self) -> Structure | None:
        """
        What a thing is like according to it, if that can change what other statements
        mean. An amount cannot, for it is compared where it is used.
        """
        return None

    def __init_subclass__(cls, **more: Any) -> None:
        """
        :raises StructureNameNotUnique: If there is another class of this name, since
            then nobody could tell which of them was kept. The same file can be imported
            twice under different names.
        """
        super().__init_subclass__(**more)
        known = cls._known_class(name=cls.__name__)
        if known.__qualname__ != cls.__qualname__ or known._file() != cls._file():
            raise StructureNameNotUnique(structure_name=cls.__name__)

    @classmethod
    def _file(cls) -> str | None:
        """
        :return: The file that the class is written in, if it is from a file.
        """
        module = sys.modules.get(cls.__module__)
        return vars(module).get("__file__") if module is not None else None

    @staticmethod
    def _known_class(*, name: str) -> type[Structure] | None:
        """
        :return: The class of structures with a name. It is the one from the module that
            had it first, as it was defined last there.
        """
        found = [
            each for each in recursive_subclasses(Structure) if each.__name__ == name
        ]
        same = [
            each
            for each in found
            if (each.__module__, each.__qualname__)
            == (found[0].__module__, found[0].__qualname__)
        ]
        return same[-1] if same else None

    @property
    def parts(self) -> dict[str, Any]:
        """
        What it is made of, without the notes.
        """
        return {name: vars(self)[name] for name in self._field_names(is_note=False)}

    def _field_names(self, *, is_note: bool) -> list[str]:
        """
        :return: The names of all fields that are notes, or of all others.
        """
        return [
            each.name
            for each in dataclasses.fields(self)
            if each.metadata.get("is_note", False) is is_note
        ]

    @property
    def links(self) -> list[tuple[str, Structure]]:
        """
        The structures that it is linked to, with the name of the link.
        """
        return linked_structures(self.parts)

    @property
    def everything(self) -> Iterator[Structure]:
        """
        Itself, and whatever can be reached from it.
        """
        yield self
        for _, each in self.links:
            yield from each.everything

    @functools.cached_property
    def key(self) -> str:
        """
        The same for the same content, also in another run. Amounts count, and notes do
        not.
        """
        content = self._content(write_link=lambda each: each.key)
        written = json.dumps(content, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(written.encode()).hexdigest()[:10]
        return f"{type(self).__name__} {digest}"

    @functools.cached_property
    def key_without_amounts(self) -> str:
        """
        The same for all that are equal, however large the amounts in them are.
        """
        content = self._content(write_link=lambda each: each.key_without_amounts)
        return json.dumps(content, sort_keys=True, ensure_ascii=False)

    def _content(self, *, write_link: Callable[[Structure], Any]) -> dict[str, Any]:
        """
        :param write_link: What stands in the place of a structure that it is linked to.
        :return: The class and all parts, as data for a file.
        """
        return {"is": type(self).__name__} | {
            name: self._write(value=value, write_link=write_link)
            for name, value in self.parts.items()
        }

    @classmethod
    def _write(cls, *, value: Any, write_link: Callable[[Structure], Any]) -> Any:
        """
        :return: One part as data for a file.
        """
        if isinstance(value, Structure):
            return write_link(value)
        if isinstance(value, tuple):
            return [cls._write(value=each, write_link=write_link) for each in value]
        return str(value) if isinstance(value, enum.StrEnum) else value

    def to_data(self) -> dict[str, Any]:
        """
        :return: The structure as one node of a file, with its notes. What it is linked
            to is only named, by its key.
        """
        notes = {name: vars(self)[name] for name in self._field_names(is_note=True)}
        return self._content(write_link=lambda each: {"link": each.key}) | notes

    @staticmethod
    def from_data(
        *, data: Mapping[str, Any], find_node: Callable[[str], Structure]
    ) -> Structure:
        """
        :param data: What :meth:`to_data` has made of a structure.
        :param find_node: Gives the structure with a key.
        :return: The structure.
        :raises UnknownStructure: If nobody has defined such a class.
        """
        structure_class = Structure._known_class(name=data["is"])
        if structure_class is None:
            raise UnknownStructure(structure_name=data["is"])

        def read(value: Any) -> Any:
            """
            :return: What :meth:`_write` has made this data of.
            """
            if isinstance(value, Mapping):
                return find_node(value["link"])
            return tuple(map(read, value)) if isinstance(value, list) else value

        names = {each.name for each in dataclasses.fields(structure_class)}
        return structure_class(
            **{name: read(value) for name, value in data.items() if name in names}
        )

    def __str__(self) -> str:
        """
        :return: The structure in words.
        """
        parts = ", ".join(
            f"{name}={_shortened(value)}"
            for name, value in self.parts.items()
            if value not in (None, (), "")
        )
        return f"{type(self).__name__}({parts})"


def rounded(value: Any) -> str:
    """
    :return: A value for a sentence, without more digits than anybody wants to read.
    """
    return f"{value:.3g}" if isinstance(value, float) else str(value)


def linked_structures(values: Mapping[str, Any]) -> list[tuple[str, Structure]]:
    """
    :param values: By name, what something is made of.
    :return: The structures among that, also those in tuples, with the name.
    """
    return [
        (name, each)
        for name, value in values.items()
        for each in (value if isinstance(value, tuple) else (value,))
        if isinstance(each, Structure)
    ]


def _shortened(value: Any) -> str:
    """
    :return: One part of a structure in words.
    """
    if isinstance(value, tuple):
        return f"[{', '.join(map(str, value))}]"
    return str(value)


@dataclass(frozen=True, kw_only=True, eq=False)
class Amount(Structure):
    """
    A number with its unit.

    Any two of the same unit count as the same structure, since the value is not what
    sort of thing it is. How far they differ says :func:`is_near`.
    """

    value: float
    """
    The number.
    """

    unit: str = ""
    """
    What it is measured in.
    """

    @functools.cached_property
    def key_without_amounts(self) -> str:
        """
        Only the unit.
        """
        return self.unit

    def __eq__(self, other: object) -> bool:
        """
        The number does not count here, since two amounts are compared by how near they are.
        """
        return isinstance(other, Amount) and other.unit == self.unit

    def __hash__(self) -> int:
        """
        :return: The same for all amounts with one unit, as they are equal.
        """
        return hash(self.unit)

    def __str__(self) -> str:
        """
        :return: The amount in words.
        """
        return f"{self.value:.3g} {self.unit}".strip()


def is_near(one: Structure, other: Structure, tolerance: float = 0.25) -> bool:
    """
    :param tolerance: The part of an amount from which on what was found out for one is
        not taken over for another.
    :return: Whether two structures are the same, and all the amounts in them are close.
    """
    if one != other:
        return False
    amounts = (
        [each.value for each in some.everything if isinstance(each, Amount)]
        for some in (one, other)
    )
    return all(
        math.isclose(this, that, rel_tol=tolerance)
        for this, that in zip(*amounts, strict=True)
    )


def in_order(structures: Iterable[Structure]) -> tuple[Any, ...]:
    """
    :param structures: Some that have no order of their own.
    :return: The same ones, in the same order however they came. Amounts do not count
        for it.
    """
    return tuple(sorted(structures, key=lambda each: each.key_without_amounts))


# %% what a step is made of


class RoleBesides(enum.StrEnum):
    """
    The roles of what takes part in a step without being a thing that it is done with.
    """

    DONE_NEXT = "done next"


@dataclass(frozen=True, kw_only=True)
class Part(Structure):
    """
    Something that takes part in a step, by what it is there and by its sort.

    Its own name is not in here, so what is found out holds for the next one of that
    sort.
    """

    role: str
    """
    What it is there.
    """

    kind: str
    """
    The class of the thing.
    """


@dataclass(frozen=True, kw_only=True)
class HandAbilities(Structure):
    """
    What a hand of a robot can do.
    """

    opening: Amount | None = None
    """
    How far apart its fingers are when it is open. None if nobody knows.
    """

    def __str__(self) -> str:
        """
        :return: The hand in words.
        """
        if self.opening is None:
            return "a hand of which nobody knows how far it opens"
        return f"a hand that opens {self.opening.value * 100:.0f} cm"


@dataclass(frozen=True, kw_only=True)
class RobotAbilities(Structure):
    """
    What a robot can do, whatever it is called, so that what was found out with one also
    counts for another that can do the same.
    """

    can_drive: bool
    """
    Whether it gets from one place to another.
    """

    drives_while_reaching: bool
    """
    Whether its base moves along while its arm does.
    """

    has_camera: bool
    """
    Whether it has a camera.
    """

    hands: tuple[HandAbilities, ...]
    """
    Its hands, in the order of its arms.
    """

    def __str__(self) -> str:
        """
        :return: The robot in words.
        """
        drives = "drives" if self.can_drive else "stays where it stands"
        if self.drives_while_reaching:
            drives += ", also while its arm moves"
        camera = "a camera" if self.has_camera else "no camera"
        hands = ", ".join(map(str, self.hands)) or "no hand"
        return f"{drives}; has {camera}; has {hands}"


@dataclass(frozen=True, kw_only=True)
class Given(Structure):
    """
    A number that the plan has set itself.
    """

    name: str
    """
    What the number is called.
    """

    amount: Amount
    """
    The number.
    """


@dataclass(frozen=True, kw_only=True)
class Named(Structure):
    """
    Something that has no parts that anybody told us, only what it is called.
    """

    name: str
    """
    What it is called.
    """


@dataclass(frozen=True, kw_only=True)
class Result(Structure):
    """
    Something that can be looked up in the world after a step, such as that the object
    stands on the goal.
    """

    first: str
    """
    The role of what it is about.
    """

    relation: str
    """
    What is so of it.
    """

    second: str | None = None
    """
    The role of what it is related to, if anything.
    """


@dataclass(frozen=True, kw_only=True)
class Decided(Structure):
    """
    What was taken for one open field.
    """

    field: str
    """
    The open field.
    """

    took: str
    """
    The sort of thing that was taken, or whether a way was added.
    """

    amount: Amount | None = None
    """
    The number, if it was one.
    """


@dataclass(frozen=True, kw_only=True)
class Failure(Structure):
    """
    That a step went wrong although all that was said held.
    """

    decided: tuple[Decided, ...]
    """
    What was decided.
    """

    missed: tuple[Structure, ...]
    """
    What did not come out.
    """


@dataclass(frozen=True, kw_only=True)
class WentWrong(Structure):
    """
    What went wrong in a try, and during which movement.
    """

    trouble: str
    """
    The sort of trouble, see :class:`~kr_systems.coordinator.words.Trouble`.
    """

    movement: str = ""
    """
    The class of the movement; empty if it was none of them.
    """

    moving: str = ""
    """
    What touched something, or was lost, by its role.
    """

    other: str = ""
    """
    What was touched, by its role or its kind.
    """

    def __str__(self) -> str:
        """
        :return: What went wrong, in words.
        """
        words = f"{self.moving} {self.trouble}".strip()
        if self.other:
            words = f"{self.moving} touched {self.other}"
        return f"{words} during {self.movement}" if self.movement else words


@dataclass(frozen=True, kw_only=True)
class Situation(Structure):
    """
    The sort of step. What was found out in one is only used in others of which all this
    is the same.
    """

    action: str
    """
    The class of the action.
    """

    parts_in_it: tuple[Part, ...]
    """
    What takes part.
    """

    robot: RobotAbilities | None = None
    """
    What the robot can do. None if nobody said which one it is.
    """

    given: tuple[Given, ...] = ()
    """
    The numbers that the plan has set itself.
    """

    task: str = ""
    """
    What the robot was told to do. It is the only sentence that counts: "something to
    drink from" is written nowhere else.
    """

    went_wrong_before: tuple[Failure, ...] = ()
    """
    How earlier steps like this failed.
    """

    @property
    def things(self) -> tuple[Part, ...]:
        """
        What takes part, without what is done next.
        """
        return tuple(
            each for each in self.parts_in_it if each.role != RoleBesides.DONE_NEXT
        )

    def is_same_but_for_parts(self, *, other: Situation) -> bool:
        """
        :return: Whether it is the same action, asked for in the same way and with the
            same past, whatever takes part and whatever the robot can do.
        """
        this, that = (
            dataclasses.replace(each, parts_in_it=(), robot=None)
            for each in (self, other)
        )
        return is_near(this, that)


@dataclass(frozen=True, kw_only=True)
class Seen(Structure):
    """
    What the world says of an option.
    """

    what: Structure
    """
    What was looked at.
    """

    holds: bool | None
    """
    Whether what the step needs is so. None if nobody can tell.
    """

    grade: str
    """
    How good that is.
    """

    can_be_changed: bool = False
    """
    Whether another step could bring it about.
    """


@dataclass(frozen=True, kw_only=True)
class AskedOfWorld(Structure):
    """
    A question about the world, as somebody picked it from those that are known.
    """

    answered_by: str
    """
    What answers it, such as the name of a predicate.
    """

    about: Structure
    """
    What it was asked of.
    """


@dataclass(frozen=True, kw_only=True)
class ToldByWorld(Structure):
    """
    What the world says to a question that somebody picked.
    """

    asked: AskedOfWorld
    """
    The question.
    """

    answer: Structure | None
    """
    The answer. None if nobody can tell.
    """


@dataclass(frozen=True, kw_only=True)
class Doubted(Structure):
    """
    Something that was said, and that observations spoke against already when it was used.

    What it means may then be something else.
    """

    what: Structure
    """
    What was said.
    """


@dataclass(frozen=True, kw_only=True)
class Stated(Structure):
    """
    That a system said something, with how good that was when it was weighed.
    """

    system: str
    """
    The name of the system.
    """

    what: Structure
    """
    What it said.
    """

    standing: str
    """
    What observations say to it.
    """

    is_guess: bool = False
    """
    Whether it settles nothing by itself.
    """


@dataclass(frozen=True, kw_only=True)
class ReliedOn(Structure):
    """
    Something that a system said and that a decision rested on.
    """

    system: str
    """
    The name of the system.
    """

    what: Structure
    """
    What it said.
    """


# %% what something can mean something for


@dataclass(frozen=True, kw_only=True)
class Target(Structure):
    """
    Something that is open.
    """

    field: str
    """
    The open field.
    """


@dataclass(frozen=True, kw_only=True)
class OptionTarget(Target):
    """
    One of several things to choose from.
    """

    kind: str
    """
    The sort of thing that it is.
    """

    built_in: tuple[str, ...] = ()
    """
    The sorts of what is built into it, so that two of the same sort can be told apart,
    such as one with a sink and one without.
    """

    facts: tuple[Structure, ...] = ()
    """
    What the world says of it.
    """


@dataclass(frozen=True, kw_only=True)
class NumberTarget(Target):
    """
    A number that is to be found, with what the robot can do.
    """

    unit: str
    """
    What it is measured in.
    """

    low: float
    """
    The lowest number that is possible.
    """

    high: float
    """
    The highest number that is possible.
    """

    usual: float
    """
    What is taken if nobody says anything.
    """


@dataclass(frozen=True, kw_only=True)
class WayTarget(Target):
    """
    A way of doing it that is added or not.
    """

    needs: tuple[str, ...] = ()
    """
    The numbers that it needs.
    """


@dataclass(frozen=True, kw_only=True)
class Nature(Structure):
    """
    What was said of the things in a step when a statement was read. It takes the place
    of their names: a statement means the same for two things that are alike.

    What a thing is like just now counts too. Something empty is no longer like the same thing when it is full.
    """

    traits: tuple[Structure, ...] = ()
    """
    What the things are like, in order.
    """

    def is_covered_by(self, *, other: Nature) -> bool:
        """
        :return: Whether the other things have everything that these have.
        """
        return {*self.traits} <= {*other.traits}


def nature_told_by(
    *, said: Iterable[Structure], things: Sequence[Part]
) -> Nature | None:
    """
    :param said: What the systems say in a step.
    :param things: The things that take part in it.
    :return: What the things are like; none if nobody says anything of one of them.
    """
    said = [*said]
    told = {each.role_it_is_about for each in said} - {None}
    if len(told) < len(things):
        return None
    traits = {each.trait_of_a_thing for each in said} - {None}
    return Nature(traits=in_order(traits))


# %% how a step was planned


@dataclass(frozen=True, kw_only=True)
class CanBeAsked(Structure):
    """
    Something that a system can be asked about.
    """

    system: str
    """
    The name of the system.
    """

    topic: str
    """
    The name of the topic.
    """


@dataclass(frozen=True, kw_only=True)
class Responsible(Structure):
    """
    Whose word counts for an open field.
    """

    field: str
    """
    The open field.
    """

    system: str
    """
    The name of the system.
    """

    because: str = note()
    """
    The reason, in a sentence.
    """


@dataclass(frozen=True, kw_only=True)
class ToAsk(Structure):
    """
    That a system is asked about something, for a field.
    """

    field: str
    """
    The open field.
    """

    system: str
    """
    The name of the system.
    """

    topic: str
    """
    The name of the topic.
    """

    question: str = note()
    """
    The question in words.
    """


@dataclass(frozen=True, kw_only=True)
class HasToBe(Structure):
    """
    What the world has to be like after the step.
    """

    result: Structure
    """
    What will be looked up.
    """

    has_to_be: str
    """
    One of :class:`~kr_systems.coordinator.words.Requirement`.
    """

    because: str = note()
    """
    The reason, in a sentence.
    """
