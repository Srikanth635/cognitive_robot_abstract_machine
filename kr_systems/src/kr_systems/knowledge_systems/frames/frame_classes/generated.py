"""
Actions nobody wrote a class for: a description as data, and the class made from it.
"""

from __future__ import annotations

import dataclasses
import functools
import operator
import typing
from collections.abc import Iterable
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.background import Trait, traits
from kr_systems.knowledge_systems.frames.frame_classes.expectations import Expectation, Tracing, WrittenExpectation
from kr_systems.knowledge_systems.frames.frame_classes.expressions import Comparison, Expression, Fixed, Sign, SlotOf, evaluate, parse
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame, View
from kr_systems.knowledge_systems.frames.frame_classes.records import documented
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, slot, spanning
from kr_systems.knowledge_systems.frames.frame_classes.transitions import Aspect, Transition, merged

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity
    from kr_systems.knowledge_systems.frames.frame_classes.making import Maker


@dataclass(frozen=True, kw_only=True)
class Role:
    """A thing that takes part in the action."""

    name: str = documented("snake_case. The thing acted on is always called target.")
    kind: str = documented("The most general known class that can play the role.")
    prepositions: tuple[str, ...] = documented(
        "The words that introduce it in an instruction, e.g. with, into. An empty string for the direct object."
    )
    typical: str | None = documented("The class that usually plays it, or null.", default=None)
    confidence: float = documented("0 to 1, how often the typical class plays it. 0 without one.", default=0.0)
    part_of: str | None = documented(
        "If it is a part of another thing in the action, such as the cap of the target, the role of that thing. "
        "Its class is then a kind of Part, and no word introduces it. Otherwise null.",
        default=None,
    )
    fits: tuple[str, ...] = documented(
        "The known classes that people really use for it, if not everything of the kind is. The typical class is among them. Leave it out if everything will do.",
        is_optional=True,
        default=(),
    )


@dataclass(frozen=True, kw_only=True)
class Parameter:
    """A typical measure of the action, such as how much is poured or how long it takes."""

    name: str = documented("snake_case")
    typical: float = documented("A usual value, in the given unit.")
    confidence: float = documented("0 to 1. Low for estimates.")
    unit: str = documented("s, min, ml, mm, kg or another unit people measure in.")
    least: float | None = documented("Nine out of ten are not below this.", is_optional=True, default=None)
    most: float | None = documented("Nine out of ten are not above this.", is_optional=True, default=None)


@dataclass(frozen=True, kw_only=True)
class NewSlot:
    """A property of a class that the action depends on and the class does not have yet."""

    kind: str = documented("The most general known class that has the property.")
    name: str = documented("snake_case")
    yes_or_no: bool = documented("True for a truth value, false for a number.")
    unit: str | None = documented("For numbers.", default=None)
    transient: bool = documented("True if it only describes the moment.", default=False)
    is_sign: bool = documented(
        "True if it is out of the ordinary for this to be true, so that it says something about what is going on in "
        "the room, as with used or broken.",
        default=False,
    )

    def as_slot(self) -> Slot:
        return Slot(
            name=self.name,
            unit=self.unit,
            transient=self.transient,
            yes_or_no=self.yes_or_no,
            is_sign=self.is_sign,
        )


@dataclass(frozen=True, kw_only=True)
class Argument:
    name: str
    value: str = documented("A role for a thing. For a number, an expression.")


@dataclass(frozen=True, kw_only=True)
class RepairBy:
    """The action to try when an expectation fails.  It may itself be unknown so far."""

    action: str = documented("CamelCase gerund. An unknown one is described later.")
    target: str = documented("A role, or role.slot, that becomes the target of that action.")
    others: tuple[Argument, ...] = documented(
        "What fills further roles of that action, each a role or role.slot. Usually none.", default=()
    )

    def __str__(self) -> str:
        return " ".join([self.action, self.target, *(f"{other.name}={other.value}" for other in self.others)])


def usual_repair(expectation: Expectation) -> tuple[str, dict[str, str]] | None:
    """
    The name of the action that usually makes it true, and what plays the roles of that apart from the robot, whether somebody wrote
    a method for it or not.  None if there is no such action.
    """
    if isinstance(expectation, GeneratedExpectation) and (repair := expectation.otherwise):
        return repair.action, {"target": repair.target} | {other.name: other.value for other in repair.others}
    if isinstance(expectation, WrittenExpectation) and (action := expectation.usual_repair):
        things = {name: str(value.slot) for name, value in vars(action).items() if isinstance(value, Tracing)}
        return action.kind, {name: thing for name, thing in things.items() if name != "robot"}
    return None


@dataclass(frozen=True, kw_only=True)
class DescribedStep:
    """One of the smaller things that an action usually consists of."""

    action: str | None = documented(
        "What is done: a known action, or one of the movements. Null only if none fits."
    )
    roles: tuple[Argument, ...] = documented(
        "Who plays the roles of that. The value is a role of the whole action, or else the class of something that nobody mentions. Leave out what cannot be said in this way."
    )
    until: str | None = documented(
        "An expression that is true as soon as the step has done its work, such as target.clean == True. Null if no "
        "slot says that."
    )
    repeats: bool = documented("Whether it is done over and over, or for one thing after another.")
    words: str = documented(
        "The same for people, in a short phrase over the names of the roles and without numbers, e.g. 'tilt the vessel "
        "over the other'."
    )

    @property
    def goes_on_until(self) -> Expression | None:
        """The condition as an object."""
        return parse(self.until) if self.until else None

    @property
    def outline(self) -> tuple:
        """What it comes down to, whatever words it is put in."""
        fillers = frozenset((role.name, role.value) for role in self.roles)
        return self.action, fillers, self.until, self.repeats, None if self.action else self.words

    def __str__(self) -> str:
        return in_brief(
            self.action, {role.name: role.value for role in self.roles}, self.until, self.repeats, self.words
        )


def in_brief(action: str | None, roles: dict[str, str], until: str | None, repeats: bool, words: str) -> str:
    """A step in one line, with the words for people as a comment."""
    if action is None:
        return f"# {words}"
    does = f"{action}({', '.join(f'{name}={value}' for name, value in roles.items())})"
    return f"{does}{' again and again' if repeats else ''}{f' until {until}' if until else ''}  # {words}"


@dataclass(frozen=True, kw_only=True)
class GeneratedExpectation(Expectation):
    """An expectation as data, which a generated class uses like a written one."""

    condition: str = documented("An expression that has to be true.")
    sentence: str = documented("The same in a few words, e.g. 'the target is in the hand'.")
    otherwise: RepairBy | None = documented("What to do if it is false, or null.", default=None)

    def holds(self, action: View) -> bool:
        return bool(evaluate(self.condition, action))

    @property
    def formula(self) -> Expression:
        return parse(self.condition)

    @property
    def is_repairable(self) -> bool:
        return self.otherwise is not None

    def repair(self, action: Action, imagination: Maker) -> Action:
        kind = imagination.knowledge.action_or_new(self.otherwise.action, self.goal(action))
        return imagination.make(kind, robot=action.robot, **self.repair_roles(action))

    def repair_roles(self, frame: Frame) -> dict[str, typing.Any]:
        """What takes part in the repair, apart from the robot."""

        def thing(path: str) -> typing.Any:
            return functools.reduce(getattr, path.split("."), frame)

        others = {argument.name: thing(argument.value) for argument in self.otherwise.others}
        return {"target": thing(self.otherwise.target), **others}

    def goal(self, action: Action) -> Goal | None:
        """What a repair has to bring about, if the condition says so plainly."""
        match self.formula:
            case Comparison(left=SlotOf(path=(*owner, slot)), sign=Sign.IS, right=Fixed(value=bool() as value)) if (
                self.otherwise and ".".join(owner) == self.otherwise.target
            ):
                return Goal(kind=getattr(action, owner[0]).kind, slot=slot, value=value)
        return None

    def __str__(self) -> str:
        return self.sentence


@dataclass(frozen=True, kw_only=True)
class Goal:
    """A yes-or-no slot of a thing that an action should bring about."""

    kind: str
    slot: str
    value: bool

    def __str__(self) -> str:
        return f"{self.kind}.{self.slot} == {self.value}"


@dataclass(frozen=True, kw_only=True)
class ActionDescription:
    """
    Everything needed to make an action class.  One with a parent says only what it adds to that
    or does differently.
    """

    name: str = documented("CamelCase gerund.")
    parent: str | None = documented(
        "The more general generated action that this is a special case of, or null. Everything is inherited from "
        "it, except what is given here under the same name.",
        default=None,
    )
    summary: str
    roles: tuple[Role, ...] = documented("Without the robot, which every action has.")
    parameters: tuple[Parameter, ...] = documented(
        "Typical measures of it, such as an amount or a duration. Often none."
    )
    new_slots: tuple[NewSlot, ...]
    expectations: tuple[GeneratedExpectation, ...] = documented("In the order in which they should be repaired.")
    steps: tuple[DescribedStep, ...] = documented(
        "What it usually consists of, in order. Empty to do it like the parent, or if this is only the general idea of "
        "several actions."
    )
    before: tuple[Aspect, ...] = documented(
        "The frame it starts from: what the slots it is about hold before it. Expectations of the form "
        "role.slot == value are part of it by themselves."
    )
    after: tuple[Aspect, ...] = documented(
        "The frame it leads to: what the same slots hold afterwards. What this leaves out is as before."
    )
    traits: tuple[Trait, ...] = traits()
    origin: str = "handwritten"
    formerly: tuple[str, ...] = ()
    """Parents that it turned out not to be a special case of."""

    @property
    def expressions(self) -> tuple[str, ...]:
        """Every condition in it."""
        aspects = (aspect.holds for aspect in (*self.before, *self.after) if aspect.holds)
        ends = (step.until for step in self.steps if step.until)
        return *(expected.condition for expected in self.expectations), *aspects, *ends

    def completed_by(self, general: ActionDescription) -> ActionDescription:
        """
        The same with everything it inherits.  Inherited expectations come first, unless they are
        repeated here, which puts them in another order.
        """

        def merge(field_name: str, key: typing.Callable[[typing.Any], typing.Any]) -> tuple:
            both = (*getattr(general, field_name), *getattr(self, field_name))
            return tuple({key(part): part for part in both}.values())

        by_name = operator.attrgetter("name")
        own = {x.condition for x in self.expectations}
        return dataclasses.replace(
            self,
            roles=merge("roles", by_name),
            parameters=merge("parameters", by_name),
            traits=merge("traits", by_name),
            new_slots=merge("new_slots", operator.attrgetter("kind", "name")),
            expectations=(*(x for x in general.expectations if x.condition not in own), *self.expectations),
            steps=self.steps or general.steps,
            before=merged(general.before, self.before),
            after=merged(general.after, self.after),
        )

    def without(self, general: ActionDescription) -> ActionDescription:
        """What it says beyond a more general one, which is the reverse of :meth:`completed_by`."""
        shared = ("roles", "parameters", "traits", "new_slots", "expectations", "before", "after")
        own = {
            name: tuple(part for part in getattr(self, name) if part not in getattr(general, name)) for name in shared
        }
        return dataclasses.replace(self, **own, steps=() if self.steps == general.steps else self.steps)

    @property
    def transition(self) -> Transition:
        """Both frames as they are for this action alone, so without what it inherits."""
        lineage = [self.name, self.parent] if self.parent else [self.name]
        return Transition.of(lineage, self.before, self.after, requires=(x.condition for x in self.expectations))

    def make_class(
        self, kinds: typing.Callable[[str], type[Entity]], parent: type[GeneratedAction] | None = None
    ) -> type[GeneratedAction]:
        """An action class like the written ones, given a way to look up entity classes."""
        whole = self.completed_by(parent.described_by) if parent else self
        fields: list[tuple[str, typing.Any, typing.Any]] = []
        for role in self.roles:
            kind = kinds(role.kind)
            if role.part_of:
                fields.append((role.name, kind | None, field(default=None)))
            elif role.typical is None:
                fields.append((role.name, kind))
            else:
                usual = field(default=None, metadata={"slot": Slot(typical=role.typical, confidence=role.confidence)})
                fields.append((role.name, kind | None, usual))
        for number in self.parameters:
            span = spanning(number.least, number.most)
            usual = slot(number.typical, number.confidence, unit=number.unit, span=span)
            fields.append((number.name, float | None, usual))
        namespace: dict[str, typing.Any] = {
            "__doc__": self.summary,
            "described_by": whole,
            "is_general": not whole.steps,
            "part_roles": {role.name: role.part_of for role in whole.roles if role.part_of},
        }
        for number, expectation in enumerate(whole.expectations):  # all of them, for their order
            namespace[f"expectation_{number}"] = expectation
        return dataclasses.make_dataclass(
            self.name, fields, bases=(parent or GeneratedAction,), namespace=namespace, kw_only=True, eq=False
        )


@dataclass(kw_only=True, eq=False)
class GeneratedAction(Action):
    """What all generated actions share: they expect and change what their description says."""

    described_by: typing.ClassVar[ActionDescription]
    """Including what is inherited."""

    @classmethod
    def transition(cls, requires: Iterable[str] = ()) -> Transition:
        described = cls.described_by
        return Transition.of(
            [kind.__name__ for kind in cls.generated_lineage()],
            described.before,
            described.after,
            requires=(*(expectation.condition for expectation in described.expectations), *requires),
        )

    @classmethod
    def generated_lineage(cls) -> list[type[GeneratedAction]]:
        """The class and the generated ones it inherits from, most specific first."""
        return [kind for kind in cls.lineage() if issubclass(kind, GeneratedAction) and kind is not GeneratedAction]
