"""
What happens to the things in an action of CRAM: which are taken, lifted, held, set down, let go, filled and so on.

Whoever is careful goes by that, and not by which action it is.  Nobody has written it down by hand.  A language model reads what CRAM says of an
action and of its fields, once, and it is kept in ``what_happens.json``.  What cannot be so together is sent back.  An action that consists of
others needs no answer of its own: in it happens what happens in its steps.
"""

from __future__ import annotations

import dataclasses
import inspect
import typing
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from types import UnionType

from coraplex.robot_plans.actions.base import Action
from coraplex.robot_plans.mixins import HasGraspableParameter, HasToolParameter
from kr_systems.knowledge_core import Contract, Happening, Learned, Model, contradictions, settle
from krrood.class_diagrams.utils import get_type_hints_of_object
from krrood.symbol_graph.symbol_graph import Symbol
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_parts import AbstractRobot, AbstractRobotPart, Camera
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.world_description.world_entity import KinematicStructureEntity

from kr_systems.coraplex_care.what_cram_says import described, summary

LIBRARY = Path(__file__).with_name("what_happens.json")
"""What a model said of the actions that CRAM has now."""


# The fields ----------------------------------------------------------------------------------------


def _kinds(hint: typing.Any) -> typing.Iterator[type]:
    """The classes in the type of a field, such as both of ``Body | Pose``."""
    if typing.get_origin(hint) in (typing.Union, UnionType):
        for each in typing.get_args(hint):
            yield from _kinds(each)
    elif inspect.isclass(hint) and hint is not type(None):
        yield hint


@cache
def _fields_of(action: type[Action]) -> dict[str, tuple[type, ...]]:
    hints = get_type_hints_of_object(action)
    names = (each.name for each in dataclasses.fields(action) if each.init and not each.name.startswith("_"))
    return {name: tuple(_kinds(hints[name])) for name in names}


@cache
def fields_with_things(action: type[Action]) -> tuple[str, ...]:
    """The fields that say what the action is done with: a thing, its body, or a grasp of it.  A part of the robot is none."""
    about, robot = (GraspCandidate, HasRootBody, KinematicStructureEntity), (AbstractRobot, AbstractRobotPart, Camera)
    return tuple(
        name
        for name, kinds in _fields_of(action).items()
        if any(issubclass(each, about) for each in kinds) and not any(issubclass(each, robot) for each in kinds)
    )


@cache
def steps_in(action: type[Action]) -> dict[str, type[Action]]:
    """The fields that hold other actions, for an action that consists of these."""
    return {
        name: each for name, kinds in _fields_of(action).items() for each in kinds if issubclass(each, Action)
    }


@cache
def names_held_before(action: type[Action]) -> tuple[str, ...]:
    """CRAM has a mixin for what is in the hand already when an action begins, and one for a tool that is used."""
    said = {
        name
        for mixin in (HasGraspableParameter, HasToolParameter)
        if issubclass(action, mixin)
        for name in vars(mixin).get("__annotations__", {})
    }
    return tuple(name for name in fields_with_things(action) if name in said)


def thing_behind(value: typing.Any) -> typing.Any:
    """What a field is about: of a grasp that is what is grasped."""
    return value.graspable if isinstance(value, GraspCandidate) else value


# Asking --------------------------------------------------------------------------------------------


@dataclass(eq=False, kw_only=True)
class HappensTo(Symbol):
    """That something happens to what stands in a field of an action, to be asked for with EQL."""

    action: type[Action]
    field_name: str
    happening: Happening
    said_by: str
    """The language model that said it, or that it was read from the types of the fields."""


class HappeningsContract(Contract[type[Action], dict[str, frozenset[Happening]]]):
    """Asks what happens to the things in an action."""

    task = (
        "You know the actions that a household robot can carry out with its software. From how one of them is documented, you say what happens to each "
        "thing that takes part in it."
    )
    rules = (
        "Say only what always happens when this one action is carried out from its beginning to its end, and nothing that another action does before or after it.",
        "The words mean exactly what is said under 'happenings', and nothing else.",
        "A field for a grasp stands for the thing or the handle that is grasped.",
        "Something that is in the hand already when the action begins is held, but not taken. A tool that the documentation says is held by the arm is held.",
        "If the action only gets the hand to a thing and does not close it, or only looks, nothing happens to the thing. Then its list is empty.",
        "A door or a drawer that is moved by its handle stays attached: the handle is taken, and let go in the end if the hand opens again, but it is "
        "neither lifted nor set down.",
        "Something that is screwed into its place by the hand is taken, and let go if the hand opens again.",
    )  # fmt: skip
    attempts = 3

    def subject(self, about: type[Action]) -> str:
        return about.__name__

    def background(self, about: type[Action]) -> dict[str, str]:
        return {"happenings": "\n".join(f"- {each}: {each.words}." for each in Happening)}

    def request(self, about: type[Action]) -> str:
        fields = "\n".join(f"- {name}: {described(about, name)}" for name in _fields_of(about) if name != "name")
        wanted = ", ".join(fields_with_things(about))
        return (
            f"<action>\n{about.__name__}: {' '.join((inspect.getdoc(about) or '').split())}\n\nIts fields:\n{fields}\n</action>\n\n"
            f"What happens to what stands in each of these fields: {wanted}?"
        )

    def schema(self, about: type[Action]) -> dict[str, typing.Any]:
        some = {"type": "array", "items": {"type": "string", "enum": [str(each) for each in Happening]}}
        one = {
            "type": "object",
            "properties": {"because": {"type": "string"}, "happens": some},
            "required": ["because", "happens"],
            "additionalProperties": False,
        }
        names = fields_with_things(about)
        return {"type": "object", "properties": dict.fromkeys(names, one), "required": [*names], "additionalProperties": False}

    def read(self, about: type[Action], data: typing.Any) -> dict[str, frozenset[Happening]]:
        return {name: frozenset(map(Happening, data[name]["happens"])) for name in fields_with_things(about)}

    def check(self, about: type[Action], answer: dict[str, frozenset[Happening]]) -> list[str]:
        found = [f"{name} {each}." for name, happenings in answer.items() for each in contradictions(happenings)]
        for name in names_held_before(about):
            if Happening.HELD not in answer[name] or Happening.TAKEN in answer[name]:
                found.append(f"{name} is in the hand already when the action begins, so it is held and not taken.")
        return found


# The book ------------------------------------------------------------------------------------------


@dataclass(kw_only=True)
class HappeningsBook:
    """Knows what happens to the things in every action that it was asked about."""

    path: Path | None = LIBRARY
    model: Model | None = None
    """Whoever is asked about an action that is not in the book.  Without one, only as much is said as the types of its fields tell."""

    _learned: Learned = field(init=False, repr=False)
    _known: dict[type[Action], dict[str, frozenset[Happening]]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._learned = Learned(self.path, sorts=("actions",))

    def of(self, action: type[Action]) -> dict[str, frozenset[Happening]]:
        """By the field, what happens to the thing in it.  Fields of steps have the name of the step before them, as in ``pick_up.grasp_candidate``."""
        if action not in self._known:
            found = self._own(action)
            for step, kind in steps_in(action).items():
                found |= {f"{step}.{name}": happenings for name, happenings in self.of(kind).items()}
            if self._is_only_a_guess(action):  # a model may be there the next time
                return found
            self._known[action] = found
        return self._known[action]

    def to(self, action: type[Action], field_name: str) -> frozenset[Happening]:
        """What happens to the thing in one field."""
        return self.of(action).get(field_name, frozenset())

    def fields(self, action: type[Action], happening: Happening) -> list[str]:
        """The fields with a thing to which this happens."""
        return [name for name, happenings in self.of(action).items() if happening in happenings]

    def things(self, action: Action, *happenings: Happening) -> list[typing.Any]:
        """The things in an action to which any of these happens, each once.  Things in its steps are left out: the steps are asked themselves."""
        found = []
        for name, those in self.of(type(action)).items():
            if "." in name or not those & {*happenings}:
                continue
            thing = thing_behind(getattr(action, name))
            if thing is not None and thing not in found:
                found.append(thing)
        return found

    def facts(self, *actions: type[Action]) -> list[HappensTo]:
        """The same as facts, for the domain of a variable of EQL."""
        return [
            HappensTo(action=action, field_name=name, happening=each, said_by=self.said_by(action))
            for action in actions
            for name, happenings in self.of(action).items()
            for each in sorted(happenings)
        ]

    def said_by(self, action: type[Action]) -> str:
        entry = self._entry(action)
        return "the types of the fields" if entry is None else entry["model"]

    # ---

    def _entry(self, action: type[Action]) -> dict[str, typing.Any] | None:
        """A special kind of an action counts as the action if it adds no thing of its own."""
        names = fields_with_things(action)
        for each in action.__mro__:
            entry = self._learned["actions"].get(each.__name__)
            if entry is not None and issubclass(each, Action) and fields_with_things(each) == names:
                return entry
        return None

    def _is_only_a_guess(self, action: type[Action]) -> bool:
        has_none = bool(fields_with_things(action)) and self._entry(action) is None
        return has_none or any(self._is_only_a_guess(each) for each in steps_in(action).values())

    def _own(self, action: type[Action]) -> dict[str, frozenset[Happening]]:
        names = fields_with_things(action)
        if not names:
            return {}
        contract = HappeningsContract()
        entry = self._entry(action)
        if entry is None and self.model is not None:
            data = self._said_twice(action, contract)
            if data is not None:
                entry = self._learned.note("actions", action.__name__, data, self.model.name)
        if entry is not None:
            return contract.read(action, entry["answer"])
        return {name: self._told_by_the_type(action, name) for name in names}

    def _said_twice(self, action: type[Action], contract: HappeningsContract, most: int = 4) -> typing.Any:
        """The first answer that is given a second time, so that a slip does not stay for good.  None if there is no such answer."""
        seen: list[dict[str, frozenset[Happening]]] = []
        for _ in range(most):
            settled = settle(self.model, contract, action)
            if settled.data is None or settled.problems:
                continue
            answer = contract.read(action, settled.data)
            if answer in seen:
                return settled.data
            seen.append(answer)
        return None

    @staticmethod
    def _told_by_the_type(action: type[Action], name: str) -> frozenset[Happening]:
        """A field for a grasp is about something that is grasped."""
        if issubclass(GraspCandidate, _fields_of(action)[name]):
            return frozenset({Happening.TAKEN})
        if name in names_held_before(action):
            return frozenset({Happening.HELD})
        return frozenset()


BOOK = HappeningsBook()
"""The one that everybody shares."""
