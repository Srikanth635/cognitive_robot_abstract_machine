"""
Turns the vessel upright again after Coraplex has poured from it.

:class:`PouringAction` ends with the vessel tipped. The hand would then carry it on like
that, and whatever is left in it would run out on the way.
"""

from __future__ import annotations

from dataclasses import dataclass

from kr_systems.cram_interface.actions import PouringAction
from kr_systems.cram_interface.motions import CartesianPose
from kr_systems.cram_interface.plans import PlanTransformation
from kr_systems.knowledge_systems.sensorimotor.digital_twin.movements import (
    TellsWhenEnough,
)

# %% the transformation


@dataclass(kw_only=True)
class TurnUprightAfterPouring(PlanTransformation[PouringAction]):
    """
    Adds a last step that takes the hand back to where it was before tilting.

    It has to come after every other transformation of the pouring.
    """

    def is_applicable(self, *, plan_node: PouringAction) -> bool:
        return True

    def apply(self, *, plan_node: PouringAction) -> None:
        """
        .. note::
            A step that pours until there is enough turns the vessel upright itself.
        """
        if any(isinstance(each, TellsWhenEnough) for each in plan_node.nodes):
            return
        beside_the_rim, tilting, *_ = (
            each for each in plan_node.descendants if isinstance(each, CartesianPose)
        )
        turning = plan_node.tool_center_point_goal(
            target=beside_the_rim.goal_pose,
            arm=plan_node.arm,
            cruise_linear_velocity=tilting.cruise_linear_velocity,
            cruise_angular_velocity=tilting.cruise_angular_velocity,
        )
        plan_node.insert_after(reference=plan_node.nodes[-1], node=turning)
