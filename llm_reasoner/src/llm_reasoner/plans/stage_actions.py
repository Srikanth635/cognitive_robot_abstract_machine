"""
The two actions a transport is made of: fetching a thing and delivering it, each a drive
to where the robot stands together with what it does there, so that both are chosen and
tried as one.
"""

from __future__ import annotations

from dataclasses import dataclass

from coraplex.robot_plans.actions.base import SequentialAction
from coraplex.robot_plans.actions.composite.carrying import CarryAction
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from cramph.node import StatechartNode


# %% fetching and delivering
@dataclass(eq=False, repr=False, kw_only=True)
class StandAndPickUpAction(SequentialAction):
    """
    Drives to where the robot stands and picks a thing up from there.
    """

    navigate: NavigateAction
    """
    The drive to where the robot stands while picking up.
    """

    pick_up: PickUpAction
    """
    The step that picks the thing up.
    """

    def create_steps(self) -> list[StatechartNode]:
        return [self.navigate, self.pick_up]


@dataclass(eq=False, repr=False, kw_only=True)
class CarryAndPlaceAction(SequentialAction):
    """
    Carries the thing an arm holds upright to where the robot stands and puts it down
    from there.
    """

    navigate: NavigateAction
    """
    The drive to where the robot stands while placing, the thing carried along.
    """

    place: PlaceAction
    """
    The step that puts the thing down.
    """

    def create_steps(self) -> list[StatechartNode]:
        return [
            CarryAction(navigate=self.navigate, holding_arms=[self.place.arm]),
            self.place,
        ]
