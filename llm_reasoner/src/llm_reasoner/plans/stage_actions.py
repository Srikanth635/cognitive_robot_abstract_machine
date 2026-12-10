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
from krrood.entity_query_language.factories import a, variable
from krrood.entity_query_language.predicate import Symbol
from krrood.entity_query_language.query.match import Match
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable

from llm_reasoner.plans.slide import SlideToTheEdgeAction


# %% fetching and delivering
@dataclass(eq=False, repr=False, kw_only=True)
class StandAndPickUpAction(SequentialAction):
    """
    Drives to where the robot stands and picks a thing up from there, the thing taken
    where it lies.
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

    @classmethod
    def query_leaving_open(
        cls,
        *,
        things: list[IsGraspable],
        grasps: list[GraspCandidate],
        arms: list[Arm],
    ) -> Match:
        """
        :param things: The things the fetch may take.
        :param grasps: The grasps it may take one of them by.
        :param arms: The arms it may take it with.
        :return: The fetch of this way, left open where the robot stands, by which
            grasp it takes hold and with which arm.
        """
        return a(cls)(**cls._fields_left_open(things=things, grasps=grasps, arms=arms))

    @classmethod
    def _fields_left_open(
        cls,
        *,
        things: list[IsGraspable],
        grasps: list[GraspCandidate],
        arms: list[Arm],
    ) -> dict[str, Match]:
        """
        :return: The fields of the fetch as :meth:`query_leaving_open` leaves them.
        """
        return {
            "navigate": a(NavigateAction)(planar_goal_pose=...),
            "pick_up": a(PickUpAction)(
                grasp_candidate=variable(GraspCandidate, domain=grasps),
                arm=variable(Arm, domain=arms),
            ),
        }


@dataclass(eq=False, repr=False, kw_only=True)
class StandAndSlideAction(SequentialAction):
    """
    Drives to where the robot stands and slides a thing towards the edge of what it
    rests on from there.
    """

    navigate: NavigateAction
    """
    The drive to where the robot stands while sliding.
    """

    slide: SlideToTheEdgeAction
    """
    The step that slides the thing.
    """

    def create_steps(self) -> list[StatechartNode]:
        return [self.navigate, self.slide]


@dataclass(eq=False, repr=False, kw_only=True)
class SlideAndPickUpAction(StandAndPickUpAction):
    """
    Slides the thing towards the edge of what it rests on first, so that part of it
    stands over the edge, then drives to where the robot stands and picks it up there:

    for a thing no finger gets under where it lies, such as a flat one.
    """

    preparation: StandAndSlideAction
    """
    The slide before the fetch, with where the robot stands for it.
    """

    def create_steps(self) -> list[StatechartNode]:
        """
        Differs from :meth:`StandAndPickUpAction.create_steps` in putting the slide
        first.
        """
        return [self.preparation, *super().create_steps()]

    @classmethod
    def _fields_left_open(
        cls,
        *,
        things: list[IsGraspable],
        grasps: list[GraspCandidate],
        arms: list[Arm],
    ) -> dict[str, Match]:
        """
        Differs from :meth:`StandAndPickUpAction._fields_left_open` in also leaving open
        where the robot stands to slide, which thing it slides with which arm, and how.
        """
        return {
            "preparation": a(StandAndSlideAction)(
                navigate=a(NavigateAction)(planar_goal_pose=...),
                slide=a(SlideToTheEdgeAction)(
                    arm=variable(Arm, domain=arms),
                    thing=variable(IsGraspable, domain=things),
                    drag_distance=...,
                    fingertip_clearance=...,
                    grip_offset=...,
                ),
            ),
            **super()._fields_left_open(things=things, grasps=grasps, arms=arms),
        }


@dataclass(eq=False, kw_only=True)
class WayOfFetching(Symbol):
    """
    How a thing is fetched: by one of the kinds of fetching action.
    """

    kind: type[StandAndPickUpAction]
    """
    The kind of fetching action.
    """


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
