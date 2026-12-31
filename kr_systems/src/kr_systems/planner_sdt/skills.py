"""
Which action of CRAM carries out an action of the frames.

Nobody has written that down by hand. The actions that CRAM has are looked up, with what
CRAM itself says about them. A language model proposes once which of them do what a
frame describes, and which of their fields stands for which role. The proposal has to
fit: the fields and roles have to be there, and the kinds of things in them have to
match. Then it is tried in simulation, and it only counts as confirmed once the digital
twin has shown afterwards what the frame says.
"""

from __future__ import annotations

import importlib
import inspect
import json
import pkgutil
import re
import sys
import typing
from collections.abc import Iterator
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from functools import cache
from pathlib import Path

import coraplex.robot_plans.actions as cram_actions
from coraplex.robot_plans.actions.base import Action
from kr_systems.knowledge_core import Contract, Model, settle
from krrood.symbol_graph.symbol_graph import Symbol
from krrood_spatial_math.spatial_types import Pose3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from kr_systems.minsky_oo.asking.known import KnownAction
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_parts import (
    AbstractRobot,
    AbstractRobotPart,
    Camera,
)
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)
from typing_extensions import Any

# %% what CRAM can do


def _first_sentence(words: str | None) -> str:
    """
    :return: The first sentence of a description, on one line.
    """
    plain = re.sub(r":\w+:`~?([^`]+)`", r"\1", inspect.cleandoc(words or ""))
    return re.split(r"(?<=\.)\s|\n\n", plain, maxsplit=1)[0].replace("\n", " ")


@dataclass(frozen=True, kw_only=True)
class ActionField:
    """
    A field of an action of CRAM.
    """

    name: str
    """
    Its name.
    """

    kinds: tuple[type, ...]
    """
    What it can hold.
    """

    is_required: bool
    """
    Whether the action cannot do without.
    """

    def holds(self, kind: type) -> bool:
        """
        :return: Whether it holds something of a kind.
        """
        return any(issubclass(each, kind) for each in self.kinds)

    @property
    def is_about_a_thing(self) -> bool:
        """
        Whether it says what the action is done with, and not how: a thing, a grasp of
        it, or a place.
        """
        about = (
            GraspCandidate,
            HasRootBody,
            KinematicStructureEntity,
            Pose3Dimensional,
            Pose2Dimensional,
        )
        parts_of_the_robot = (AbstractRobot, AbstractRobotPart, Camera)
        return any(self.holds(each) for each in about) and not any(
            self.holds(each) for each in parts_of_the_robot
        )


@dataclass(frozen=True, kw_only=True)
class CramAction:
    """
    An action that CRAM can carry out.
    """

    kind: type[Action]
    """
    The class.
    """

    fields: tuple[ActionField, ...]
    """
    Its fields.
    """

    @property
    def name(self) -> str:
        """
        The name of the class.
        """
        return self.kind.__name__

    @property
    def summary(self) -> str:
        """
        What CRAM says that it does.
        """
        return _first_sentence(self.kind.__doc__)

    @property
    def about(self) -> tuple[ActionField, ...]:
        """
        The fields that say what it is done with.
        """
        return tuple(each for each in self.fields if each.is_about_a_thing)

    @property
    def parts(self) -> tuple[ActionField, ...]:
        """
        The fields that hold other actions.
        """
        return tuple(each for each in self.fields if each.holds(Action))

    def field(self, name: str) -> ActionField | None:
        """
        :return: The field with a name.
        """
        return next((each for each in self.fields if each.name == name), None)

    @classmethod
    def from_class(cls, kind: type[Action]) -> CramAction:
        """
        :return: What a class says of itself.
        """
        return cls(
            kind=kind,
            fields=tuple(
                ActionField(
                    name=each.name,
                    kinds=tuple(_classes_in(_type_of(kind=kind, name=each.name))),
                    is_required=each.default is MISSING
                    and each.default_factory is MISSING,
                )
                for each in fields(kind)
                if each.init and not each.name.startswith("_")
            ),
        )


def _type_of(*, kind: type, name: str) -> Any:
    """
    :return: The type of a field, or None if CRAM only names it for type checkers.
    """
    owner = next(
        each for each in kind.__mro__ if name in vars(each).get("__annotations__", {})
    )
    annotation = owner.__annotations__[name]
    if not isinstance(annotation, str):
        return annotation
    single = type("Single", (), {"__annotations__": {name: annotation}})
    try:
        return typing.get_type_hints(single, vars(sys.modules[owner.__module__]))[name]
    except NameError:
        return None


def _classes_in(hint: Any) -> Iterator[type]:
    """
    :return: The classes in the type of a field, such as both of ``Body | Pose``.
    """
    if isinstance(hint, type) and not typing.get_args(hint):
        if hint is not type(None):
            yield hint
        return
    if typing.get_origin(hint) is type:
        return
    for each in typing.get_args(hint):
        yield from _classes_in(each)


@cache
def actions_of_cram() -> dict[str, CramAction]:
    """
    :return: Every action that CRAM has, by its name.
    """
    found = {}
    for module in pkgutil.walk_packages(
        cram_actions.__path__, f"{cram_actions.__name__}."
    ):
        for kind in vars(importlib.import_module(module.name)).values():
            if (
                inspect.isclass(kind)
                and issubclass(kind, Action)
                and is_dataclass(kind)
                and not inspect.isabstract(kind)
                and kind.__module__.startswith(cram_actions.__name__)
            ):
                found[kind.__name__] = CramAction.from_class(kind)
    return dict(sorted(found.items()))


# %% links


@dataclass(kw_only=True, eq=False)
class Skill(Symbol):
    """
    That an action of CRAM carries out an action of the frames.
    """

    frame: str
    """
    The name of the action of the frames.
    """

    action: str
    """
    The name of the action of CRAM.
    """

    roles: dict[str, str]
    """
    The role that each field of the action of CRAM stands for.
    """

    proposed_by: str
    """
    Who said so.
    """

    because: str = ""
    """
    Why.
    """

    worked: int = 0
    """
    How often the digital twin showed afterwards what the frame says.
    """

    failed: int = 0
    """
    How often it did not.
    """

    most_failures: int = 2
    """
    How often it may fail before it has ever worked. One failure can also be due to
    where the thing stands.
    """

    @property
    def cram(self) -> CramAction:
        """
        The action of CRAM.
        """
        return actions_of_cram()[self.action]

    @property
    def is_confirmed(self) -> bool:
        """
        Whether it has worked.
        """
        return self.worked > 0

    @property
    def is_refuted(self) -> bool:
        """
        Whether it has only ever failed, and often enough.
        """
        return not self.is_confirmed and self.failed >= self.most_failures

    def role_of(self, kind: type) -> str | None:
        """
        :return: The role of the first field that holds something of a kind.
        """
        return next(
            (
                role
                for name, role in self.roles.items()
                if self.cram.field(name).holds(kind)
            ),
            None,
        )


# %% asking for a link


@dataclass(frozen=True, kw_only=True)
class SkillQuestion:
    """
    Which actions of CRAM do what a frame describes.
    """

    frame: KnownAction
    """
    The frame.
    """

    changes: tuple[str, ...]
    """
    What is different afterwards, in the words of the frame.
    """

    @property
    def roles(self) -> dict[str, str]:
        """
        What can play each role that is not the robot itself.
        """
        return {
            role.name: str(role.kind)
            for role in self.frame.roles
            if role.name != "robot"
        }


class SkillContract(Contract[SkillQuestion, tuple[Skill, ...]]):
    """
    Asks which actions of a robot do what a frame describes.
    """

    task = (
        "You know the actions that a household robot can carry out with its software, "
        "and you say which of them carries out an action that is described in everyday "
        "terms."
    )
    rules = (
        "Only name an action that brings about by itself every change that is listed, "
        "with the things in the roles. Something that only prepares it, or that comes "
        "close to it, does not count.",
        "Go by the changes and the needs, and not by the name: where a thing is taken "
        "from or put is only another value of a field, and a role that no field stands "
        "for does not matter if the changes come about all the same.",
        "It is common that there is none. Then give an empty list: the robot will say "
        "that it cannot do that, which is much better than doing something else.",
        "Give at most three, the one that fits best first, and prefer the plainest.",
        "Fill every required field that is listed for an action with the role that it "
        "stands for. A field for a grasp stands for what is grasped, and a field for a "
        "pose for the place or the thing that is there. A door, a drawer or a cupboard "
        "is grasped by its handle, which the robot finds by itself.",
        "Things that have to be held already are said under 'needs'. Do not choose an "
        "action that takes something that is held already.",
    )
    keeps_what_is_right = True

    def subject(self, about: SkillQuestion) -> str:
        return about.frame.name

    def background(self, about: SkillQuestion) -> dict[str, str]:
        known = "\n".join(
            f"- {each.name}: {each.summary} Fields: {self._fields(each)}"
            for each in actions_of_cram().values()
            if each.about and not each.parts
        )
        return {"actions_of_the_robot": known}

    @staticmethod
    def _fields(action: CramAction) -> str:
        """
        :return: The fields that say what an action is done with, in words.
        """
        return ", ".join(
            f"{each.name} ({' or '.join(kind.__name__ for kind in each.kinds)}"
            f"{', required' if each.is_required else ''})"
            for each in action.about
        )

    def request(self, about: SkillQuestion) -> str:
        frame = about.frame
        roles = "\n".join(f"- {name}: {kind}" for name, kind in about.roles.items())
        needs = "\n".join(f"- {each.words}" for each in frame.needs) or "- nothing"
        changes = "\n".join(f"- {each}" for each in about.changes) or "- nothing"
        return (
            f"<action>\n{frame.name}: {frame.summary}\n\nRoles:\n{roles}\n\n"
            f"Needs before:\n{needs}\n\nChanges:\n{changes}\n</action>\n\n"
            "Which of the actions of the robot carry this out?"
        )

    def schema(self, about: SkillQuestion) -> dict[str, Any]:
        possible = [
            name
            for name, each in actions_of_cram().items()
            if each.about and not each.parts
        ]
        filled = {
            "type": "object",
            "properties": {
                "field": {"type": "string"},
                "role": {"type": "string", "enum": [*about.roles]},
            },
            "required": ["field", "role"],
            "additionalProperties": False,
        }
        proposal = {
            "type": "object",
            "properties": {
                "because": {"type": "string"},
                "action": {"type": "string", "enum": possible},
                "fields": {"type": "array", "items": filled},
            },
            "required": ["because", "action", "fields"],
            "additionalProperties": False,
        }
        return {
            "type": "object",
            "properties": {"proposals": {"type": "array", "items": proposal}},
            "required": ["proposals"],
            "additionalProperties": False,
        }

    def read(self, about: SkillQuestion, data: Any) -> tuple[Skill, ...]:
        """
        :return: The proposals that fit.
        """
        return tuple(
            each
            for each in self._proposals(about=about, data=data)
            if not misfits(skill=each, roles=about.roles)
        )

    def judge(self, about: SkillQuestion, data: Any) -> tuple[Any, list[str]]:
        data, problems = super().judge(about, data)
        for each in self._proposals(about=about, data=data):
            problems += misfits(skill=each, roles=about.roles)
        return data, problems

    @staticmethod
    def _proposals(*, about: SkillQuestion, data: Any) -> list[Skill]:
        """
        :return: Everything that was proposed.
        """
        return [
            Skill(
                frame=about.frame.name,
                action=each["action"],
                roles={it["field"]: it["role"] for it in each["fields"]},
                proposed_by="",
                because=each["because"],
            )
            for each in data["proposals"]
        ]


def misfits(*, skill: Skill, roles: dict[str, str]) -> list[str]:
    """
    :param roles: What can play each role of the frame.
    :return: Why an action of CRAM cannot stand for a frame like this, in sentences.
    """
    action = actions_of_cram().get(skill.action)
    if action is None:
        return [f"There is no {skill.action}."]
    found = []
    for name, role in skill.roles.items():
        own = action.field(name)
        if own is None or not own.is_about_a_thing:
            found.append(f"{action.name} has no field {name} for a thing or a place.")
        elif role not in roles:
            found.append(f"{skill.frame} has no role {role}.")
    found += [
        f"The required field {each.name} of {action.name} is not filled."
        for each in action.about
        if each.is_required and each.name not in skill.roles
    ]
    return found


# %% the book


@dataclass(kw_only=True)
class SkillBook:
    """
    Remembers which action of CRAM carries out which action of the frames.
    """

    path: Path | None = None
    """
    The file that it is kept in.

    None if it is forgotten in the end.
    """

    is_kept: bool = True
    """
    Whether what is found out is written to the file.
    """

    model: Model | None = None
    """
    The language model that is asked about an action that is not in the book.

    None if nobody is asked.
    """

    most_askings: int = 3
    """
    How often the model is asked at most until it names an action, since it can overlook
    one.
    """

    skills: dict[str, list[Skill]] = field(default_factory=dict, init=False)
    """
    What is known for each action of the frames, the best first. It is empty for an
    action that CRAM cannot carry out.
    """

    def __post_init__(self) -> None:
        if self.path is None or not self.path.exists():
            return
        for frame, known in json.loads(self.path.read_text()).items():
            self.skills[frame] = [Skill(frame=frame, **each) for each in known]

    def skills_for(
        self, *, frame: KnownAction, changes: tuple[str, ...]
    ) -> list[Skill]:
        """
        :param changes: What the frame changes, in its words.
        :return: What carries an action out: what has worked for it first, and then
            what has not failed, and what has worked for other actions.

            Empty if CRAM has nothing for it, as far as is known.
        """
        if frame.name not in self.skills and self.model is not None:
            question = SkillQuestion(frame=frame, changes=changes)
            contract = SkillContract()
            found = None
            for _ in range(self.most_askings):
                answer = settle(self.model, contract, question)
                if answer.data is not None:
                    found = [*contract.read(question, answer.data)]
                if found:
                    break
            if found is None:
                return []
            self.skills[frame.name] = found
            for each in self.skills[frame.name]:
                each.proposed_by = self.model.name
            self._save()
        known = [
            each
            for each in self.skills.get(frame.name, [])
            if not each.is_refuted
            and not misfits(
                skill=each, roles={r.name: str(r.kind) for r in frame.roles}
            )
        ]
        have_worked = {
            each.action
            for others in self.skills.values()
            for each in others
            if each.is_confirmed
        }
        return sorted(
            known,
            key=lambda each: (
                not each.is_confirmed,
                each.failed,
                each.action not in have_worked,
            ),
        )

    def observe(self, *, skill: Skill, succeeded: bool) -> None:
        """
        :param succeeded: Whether the digital twin showed what the frame says after the
            action of CRAM.
        """
        if succeeded:
            skill.worked += 1
        else:
            skill.failed += 1
        self._save()

    def _save(self) -> None:
        """
        Write everything to the file.
        """
        if self.path is None or not self.is_kept:
            return
        kept = ("action", "roles", "proposed_by", "because", "worked", "failed")
        data = {
            frame: [{name: getattr(each, name) for name in kept} for each in known]
            for frame, known in sorted(self.skills.items())
        }
        self.path.write_text(json.dumps(data, indent=2) + "\n")
