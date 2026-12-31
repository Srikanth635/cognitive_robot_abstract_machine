"""
A whole plan as one plan of Coraplex, as a person would write it, and how it changed on
the way.

Each action is underspecified: it says which thing goes where, and what is open stays
``...``, for Coraplex to find once the robot is there.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from krrood.symbol_graph.symbol_graph import Symbol
from krrood_spatial_math.spatial_types import Pose3Dimensional
from kr_systems.knowledge_systems.frames.digital_twin import NamedSpot
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_parts import Arm
from typing_extensions import Any

from kr_systems.planner.exceptions import CannotBeStated
from kr_systems.planner.plans.frame_actions import FrameAction
from kr_systems.planner.goals.needs import SpotOn
from kr_systems.planner.plans.planning import Plan, PlannedStep
from kr_systems.planner.execution.skills import ActionField
from kr_systems.planner.execution.statements import (
    LinkedAction,
    action_that_goes_there,
    as_kind,
    graspable_of,
)

# %% one statement in words of Python


def _name(entity: Any) -> str:
    """
    :return: A name from the digital twin as Python can have it.
    """
    return re.sub(r"\W+", "_", entity.root.name.name).strip("_").lower()


def _place(place: Any) -> str:
    """
    :return: Where something goes, as Python.
    """
    if isinstance(place, SpotOn):
        place = place.spot
    if isinstance(place, NamedSpot):
        return f'"{place.label}"'
    return _name(place)


def _field(*, linked: LinkedAction, own: ActionField) -> str:
    """
    :return: What stands in a field.
    """
    if own.holds(Pose3Dimensional) and linked.place is not None:
        free = f"free_poses({_name(linked.held)}, at={_place(linked.place)})"
        return f"variable(Pose3Dimensional, domain={free})"
    filler = linked.filler(own=own)
    if own.holds(GraspCandidate):
        filler = graspable_of(filler)
        return f"a(GraspCandidate)(graspable={_name(filler)}, grasp_pose=...)"
    value = as_kind(filler=filler, own=own)
    owner = filler.carrier if isinstance(filler, SpotOn) else filler
    return _name(owner) if value is owner else f"{_name(owner)}.root"


def as_python(*, linked: LinkedAction, indent: str = "") -> str:
    """
    :return: The underspecified statement for an action, as Python.
    """
    deeper = indent + "    "
    cram = linked.cram
    whole = action_that_goes_there(action=cram)
    inner_indent = deeper + "    " if whole is not None else deeper
    lines = [
        f"{inner_indent}{own.name}={_field(linked=linked, own=own)},"
        for own in cram.about
        if own.name in linked.skill.roles
    ]
    lines += [
        f"{inner_indent}{own.name}=...," for own in cram.fields if Arm in own.kinds
    ]
    inner = "\n".join(lines)
    if whole is None:
        return f"{indent}a({cram.name})(\n{inner}\n{indent}),"
    (part,) = [each for each in whole.parts if cram.kind in each.kinds]
    return (
        f"{indent}a({whole.name})(\n{deeper}{part.name}=a({cram.name})(\n{inner}\n"
        f"{deeper}),\n{indent}),"
    )


# %% a whole plan


@dataclass(kw_only=True, eq=False)
class WrittenStep(Symbol):
    """
    A step of a plan with what carries it out.
    """

    step: PlannedStep
    """
    The step.
    """

    linked: tuple[LinkedAction, ...]
    """
    What a hand does for it, with the actions of CRAM, until the first that CRAM has no
    action for.
    """

    missing_skill: FrameAction | None = None
    """
    The first action that CRAM has none for.
    """


@dataclass(kw_only=True, eq=False)
class WrittenPlan(Symbol):
    """
    A whole plan as one plan of Coraplex.
    """

    plan: Plan
    """
    The plan.
    """

    steps: tuple[WrittenStep, ...]
    """
    Its steps.
    """

    @property
    def missing_skills(self) -> tuple[FrameAction, ...]:
        """
        What has to be done and CRAM has no action for.
        """
        return tuple(
            each.missing_skill for each in self.steps if each.missing_skill is not None
        )

    def __str__(self) -> str:
        """
        :return: The plan as Python.
        """
        park, indent = "ParkArmsAction(arms=robot.all_arms),", "    "
        if not self.steps:
            return "plan = Sequence(nodes=[])"
        lines = ["plan = Sequence(nodes=["]
        lines += [
            indent + park,
            f"{indent}MoveTorsoAction(torso_state=TorsoState.HIGH),",
        ]
        for number, each in enumerate(self.steps, 1):
            lines += ["", f"{indent}# {number}. {each.step}"]
            for linked in each.linked:
                lines += [self._stated(linked=linked, indent=indent), indent + park]
            if each.missing_skill is not None:
                words = f"{each.missing_skill.frame.name} ({each.missing_skill})"
                lines.append(f"{indent}# CRAM has no action for {words}.")
        return "\n".join([*lines, "])"])

    @staticmethod
    def _stated(*, linked: LinkedAction, indent: str) -> str:
        """
        :return: The statement, or why there is none.
        """
        try:
            return as_python(linked=linked, indent=indent)
        except CannotBeStated as problem:
            return f"{indent}# {linked.cram.name} does not suit: {problem}"


# %% how it changed


@dataclass(kw_only=True, eq=False)
class Revision(Symbol):
    """
    A plan that the robot had at some time, and what was different from the one before.
    """

    number: int
    """
    Its number, from 1 for the first plan.
    """

    written: WrittenPlan
    """
    The plan from then on.
    """

    after: str | None = None
    """
    What the robot had just done, or None for the first plan.
    """

    succeeded: bool = True
    """
    Whether that worked.
    """

    added: tuple[str, ...] = ()
    """
    The steps that were not in the plan before.
    """

    dropped: tuple[str, ...] = ()
    """
    The steps that were still to come before, and are not needed or not possible any
    more.
    """

    def __str__(self) -> str:
        """
        :return: What changed, and the plan, as Python with comments.
        """
        lines = [f"# Plan {self.number}"]
        if self.after is not None:
            outcome = "worked" if self.succeeded else "did not work"
            lines = [f"# Plan {self.number}, after: {self.after} ({outcome})"]
            lines += [f"#   + {each}" for each in self.added]
            lines += [f"#   - {each}" for each in self.dropped]
            if not self.added and not self.dropped:
                lines.append("#   The same steps in another order.")
        return "\n".join([*lines, str(self.written)])


def revision_after(
    *,
    before: Revision,
    done: PlannedStep,
    succeeded: bool,
    written: WrittenPlan,
) -> Revision | None:
    """
    :param before: The last plan that was written down.
    :param done: The step that the robot has done since, or could not do.
    :param written: The plan as it is now.
    :return: How the plan changed, or None if it goes on as it was.
    """
    words = [str(each.step) for each in before.written.steps]
    if str(done) in words:
        words = words[words.index(str(done)) + int(succeeded) :]
    now = [str(each.step) for each in written.steps]
    if now == words:
        return None
    return Revision(
        number=before.number + 1,
        written=written,
        after=str(done),
        succeeded=succeeded,
        added=tuple(each for each in now if each not in words),
        dropped=tuple(each for each in words if each not in now),
    )
