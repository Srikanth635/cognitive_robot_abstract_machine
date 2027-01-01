"""
What a robot can do is told from its parts, for robots that are built in different ways.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from krrood.entity_query_language.factories import entity, variable
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.robots.unitree_g1 import UnitreeG1
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.world_description.geometry import Scale

from kr_systems import DOES_NOT_APPLY, NOT_KNOWN
from kr_systems.world.world_agent import (
    Approach,
    CanDrive,
    DrivesWhileReaching,
    HandsOf,
    HasCamera,
    HeldBy,
    HighestReachOf,
    IsFree,
    OpeningWidthOf,
    WorldAgent,
)

from .test_reach import ON_A_TABLE, ON_AN_ISLAND, robot_in_a_room


@dataclass(frozen=True, kw_only=True)
class Built:
    """
    How a robot is built.
    """

    kind: type[AbstractRobot]
    """
    The class of the robot.
    """

    hands: int
    """
    How many hands it has.
    """

    can_drive: bool
    """
    Whether it has wheels or legs.
    """

    drives_while_reaching: bool
    """
    Whether these move along with its arm.
    """

    is_measured: bool
    """
    Whether CRAM knows how far its hands open.
    """

    def __str__(self) -> str:
        """
        :return: What a test with it is called.
        """
        return self.kind.__name__


ROBOTS = [
    Built(
        kind=PR2, hands=2, can_drive=True, drives_while_reaching=False, is_measured=True
    ),
    Built(
        kind=HSRB, hands=1, can_drive=True, drives_while_reaching=True, is_measured=True
    ),
    Built(
        kind=Tracy,
        hands=2,
        can_drive=False,
        drives_while_reaching=False,
        is_measured=True,
    ),
    Built(
        kind=UnitreeG1,
        hands=2,
        can_drive=True,
        drives_while_reaching=False,
        is_measured=False,
    ),
]


@pytest.fixture(scope="module", params=ROBOTS, ids=str)
def built(request) -> tuple[Built, AbstractRobot]:
    """
    How a robot is built, and the robot.
    """
    return request.param, robot_in_a_room(kind=request.param.kind)


def test_what_a_robot_can_do_is_told_from_its_parts(built):
    expected, robot = built
    hands = HandsOf(robot=robot)()
    assert len(hands) == expected.hands
    assert CanDrive(robot=robot).said is expected.can_drive
    assert DrivesWhileReaching(robot=robot).said is expected.drives_while_reaching
    assert HasCamera(robot=robot).said is True
    openings = [OpeningWidthOf(hand=each)() for each in hands]
    assert all(each is not NOT_KNOWN for each in openings) is expected.is_measured


def test_the_highest_place_is_told_for_a_robot_that_drives(built):
    expected, robot = built
    arm = robot.all_arms[0]
    above, beside = (
        HighestReachOf(arm=arm, approach=each)()
        for each in (Approach.FROM_ABOVE, Approach.FROM_THE_SIDE)
    )
    if not expected.can_drive:
        assert above is beside is DOES_NOT_APPLY
    elif not expected.is_measured:
        assert above is beside is NOT_KNOWN
    else:
        assert ON_A_TABLE < above < beside
        assert (above > ON_AN_ISLAND) is (expected.kind is PR2)


def test_a_free_hand_that_opens_wide_enough_is_found_in_one_query():
    robot = robot_in_a_room(kind=Tracy)
    full, free = robot.all_arms
    world = WorldAgent(world=robot._world)
    world.prepare()
    opening = OpeningWidthOf(hand=free.end_effector)()
    BodySpecification.box(name="thing", scale=Scale(x=0.02, y=0.02, z=0.02)).spawn(
        world=robot._world, parent=full.end_effector.tool_frame
    )
    thing = robot._world.get_body_by_name(name="thing")
    assert world.ask(HeldBy(thing=thing)).holds is full
    assert world.ask(HeldBy(thing=robot._world.root)).holds is None
    for width, found in ((opening - 0.01, [free]), (opening + 0.01, [])):
        arm = variable(Arm, domain=robot.all_arms)
        query = entity(arm).where(
            IsFree(hand=arm.end_effector),
            OpeningWidthOf(hand=arm.end_effector) > width,
        )
        assert world.ask(query).holds == found
