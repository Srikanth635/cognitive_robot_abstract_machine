"""
The NEEMs of a query to the inner world: one of the query, holding the believed world it
was asked in, and one of every plan tried for it, each starting from that world.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from coraplex.robot_plans.actions.base import Action
from semantic_digital_twin.world import World

from llm_reasoner.inner_world.action_trials import TriedPlan
from llm_reasoner.inner_world.physics_settings import (
    MujocoPhysicsSettings,
    PhysicsSettings,
)
from llm_reasoner.inner_world.settling import SettlingReport
from llm_reasoner.neems.code_versions import CodeVersion


# %% the NEEMs
@dataclass(kw_only=True)
class TrialNeem:
    """
    The NEEM of a plan tried for a query, from the believed world of the query on.
    """

    trial_round: int
    """
    The round of the query the plan was tried in, counted from one.
    """

    actions: list[Action]
    """
    The actions of the plan, with the parameters they were tried with.
    """

    reason: str
    """
    Why the plan was tried with these parameters.
    """

    tried_plan: TriedPlan
    """
    How the plan went.
    """


@dataclass(kw_only=True)
class QueryNeem:
    """
    The NEEM of a query to the inner world, the parent of the NEEMs of the plans tried
    for it.
    """

    started_at: datetime
    """
    When the query was asked.
    """

    ended_at: datetime
    """
    When the query was answered.
    """

    host_name: str
    """
    The name of the machine the plans were tried on.
    """

    code_version: CodeVersion | None
    """
    The version of the code the plans were tried with, ``None`` when it ran from no git
    checkout.
    """

    mirror_physics_settings: MujocoPhysicsSettings
    """
    How MuJoCo stepped the believed world's copy, in which nothing was commanded for the
    :attr:`settling_report`.
    """

    trial_physics_settings: PhysicsSettings
    """
    How the simulator that tried the plans stepped the hypothetical worlds they were
    tried in.
    """

    settling_report: SettlingReport
    """
    What moved in the believed world's copy while nothing was commanded, when the query
    was asked.
    """

    believed_world: World
    """
    The believed world the query was asked in, which every plan tried starts from.
    """

    trials: list[TrialNeem] = field(default_factory=list)
    """
    The NEEMs of the plans tried for the query, in the order they were tried.
    """
