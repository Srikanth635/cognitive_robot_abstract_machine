"""
What is known of robots from their models alone: which grasps their joints allow from
any place to stand, and where their fingers are while they close.
"""

import numpy as np
import pytest
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.robots.unitree_g1 import UnitreeG1
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Knife,
    Mug,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale

from kr_systems import NOT_KNOWN
from kr_systems.world.world_agent import (
    Approach,
    ApproachOf,
    CanReach,
    FitsBetweenFingers,
    GraspedPart,
    GraspsOn,
    HasRoomForHand,
    InTheWayOfHand,
    ReachesIntoContents,
    WidthBetweenFingers,
    open_hand_of,
)

ON_A_TABLE, ON_AN_ISLAND = 0.75, 1.0
THICKNESS = 0.012
LEAN = np.pi / 4


# %% robots with something before them


def put(*, world, kind, scale: Scale, height: float, x: float | None = None) -> None:
    """
    Adds a thing that the robot does not touch where it stands.
    """
    name = f"{kind.__name__} at {height}"
    SemanticAnnotationWithRootSpecification(
        name=name,
        semantic_annotation_type=kind,
        root_specification=BodySpecification.box(name=name, scale=scale),
    ).spawn(
        world=world,
        parent=None,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=x if x is not None else 3.0 if kind is Mug else -3.0, z=height
        ),
    )


def thing_at(*, robot, kind, height: float):
    """
    :return: The thing of a kind at a height.
    """
    return next(
        each
        for each in robot._world.get_semantic_annotations_by_type(
            semantic_annotation_type=kind
        )
        if each.root.name.name == f"{kind.__name__} at {height}"
    )


def robot_in_a_room(*, kind: type[AbstractRobot]) -> AbstractRobot:
    """
    :return: A robot of a kind in a room with nothing else.
    """
    world = World.create_with_root_body(root_body_name="room")
    RobotSpecification(
        semantic_annotation_type=kind,
        localization_pose=HomogeneousTransformationMatrix3Dimensional(),
    ).spawn(world=world)
    (found,) = world.get_semantic_annotations_by_type(semantic_annotation_type=kind)
    return found


@pytest.fixture(scope="module", params=[PR2, HSRB], ids=lambda each: each.__name__)
def robot(request):
    """
    A robot with a mug and a knife as high as on a table, and as on a kitchen island.
    """
    found = robot_in_a_room(kind=request.param)
    world = found._world
    for height in (ON_A_TABLE, ON_AN_ISLAND):
        put(world=world, kind=Mug, scale=Scale(x=0.06, y=0.06, z=0.1), height=height)
        put(
            world=world,
            kind=Knife,
            scale=Scale(x=0.2, y=0.02, z=THICKNESS),
            height=height,
        )
    return found


def grasp_at(*, robot, height: float, approach: Approach) -> GraspCandidate:
    """
    :return: A grasp around the mug at a height.
    """
    mug = thing_at(robot=robot, kind=Mug, height=height)
    return next(
        each
        for each in GraspsOn(thing=mug, part=GraspedPart.BODY)()
        if ApproachOf(grasp=each)() is approach
    )


# %% what they reach


def test_only_a_tall_robot_gets_its_hand_over_what_is_high_up(robot):
    grasp = grasp_at(robot=robot, height=ON_AN_ISLAND, approach=Approach.FROM_ABOVE)
    answers = [CanReach(grasp=grasp, arm=arm)() for arm in robot.all_arms]
    assert answers == [isinstance(robot, PR2)] * len(robot.all_arms)


@pytest.mark.parametrize(
    "height, approach",
    [
        (ON_A_TABLE, Approach.FROM_ABOVE),
        (ON_A_TABLE, Approach.FROM_THE_SIDE),
        (ON_AN_ISLAND, Approach.FROM_THE_SIDE),
    ],
)
def test_every_robot_reaches_what_is_low_or_beside_it(robot, height, approach):
    grasp = grasp_at(robot=robot, height=height, approach=approach)
    assert all(CanReach(grasp=grasp, arm=arm)() for arm in robot.all_arms)


def test_asking_changes_nothing_in_the_world(robot):
    before = robot._world.state.version
    grasp = grasp_at(robot=robot, height=ON_A_TABLE, approach=Approach.FROM_ABOVE)
    CanReach(grasp=grasp, arm=robot.all_arms[0])()
    assert robot._world.state.version == before


# %% where the fingers are while they close


def flat_grasps(*, robot, height: float, lean: float) -> list[GraspCandidate]:
    """
    :return: The grasps of the knife at a height that the robot can close its hand on.
    """
    hand = robot.all_arms[0].end_effector
    knife = thing_at(robot=robot, kind=Knife, height=height)
    found = GraspsOn(
        thing=knife, part=GraspedPart.BODY, hands=(open_hand_of(hand),), lean=lean
    )()
    return [
        each
        for each in found
        if ApproachOf(grasp=each)() is not Approach.FROM_THE_SIDE
        and FitsBetweenFingers(grasp=each, end_effector=hand)()
    ]


def heights_of(*, corners: np.ndarray, grasp: GraspCandidate) -> np.ndarray:
    """
    :return: How high corners of the hand are at a grasp, in the frame of the thing.
    """
    thing_T_grasp = grasp.grasp_pose.to_np()
    return corners @ thing_T_grasp[2, :3] + thing_T_grasp[2, 3]


@pytest.mark.parametrize("lean", [0.0, LEAN])
def test_the_fingers_hold_what_is_flat_and_stay_off_the_table(robot, lean):
    hand = open_hand_of(robot.all_arms[0].end_effector)
    found = flat_grasps(robot=robot, height=ON_A_TABLE, lean=lean)
    assert found
    for each in found:
        swept = heights_of(corners=hand.while_closing, grasp=each)
        closed = heights_of(corners=hand.when_closed, grasp=each)
        assert swept.min() > -THICKNESS / 2, "above the table"
        assert closed.min() < THICKNESS / 2, "beside the knife"


def test_the_ends_of_the_fingers_tell_how_wide_something_flat_is(robot):
    widths = [
        WidthBetweenFingers(grasp=each)()
        for each in flat_grasps(robot=robot, height=ON_A_TABLE, lean=0.0)
    ]
    assert min(widths) == pytest.approx(0.02, abs=1e-4)


# %% leaning


def test_every_robot_reaches_what_is_flat_and_high_up_if_its_hand_leans(robot):
    arm = robot.all_arms[0]
    found = flat_grasps(robot=robot, height=ON_AN_ISLAND, lean=LEAN)
    assert found and all(
        CanReach(grasp=each, arm=arm)()
        and HasRoomForHand(grasp=each, end_effector=arm.end_effector)()
        for each in found
    )


# %% robots that are built in another way


@pytest.mark.parametrize("x, is_reachable", [(0.8, True), (3.0, False)])
def test_a_robot_without_a_base_reaches_only_what_is_around_it(x, is_reachable):
    robot = robot_in_a_room(kind=Tracy)
    height = 1.1
    put(
        world=robot._world,
        kind=Mug,
        scale=Scale(x=0.06, y=0.06, z=0.1),
        height=height,
        x=x,
    )
    mug = thing_at(robot=robot, kind=Mug, height=height)
    answers = [
        CanReach(grasp=each, arm=arm)()
        for each in GraspsOn(thing=mug, part=GraspedPart.BODY)()
        for arm in robot.all_arms
    ]
    assert any(answers) is is_reachable


def test_what_a_hand_with_many_fingers_can_do_is_not_known():
    robot = robot_in_a_room(kind=UnitreeG1)
    put(
        world=robot._world,
        kind=Mug,
        scale=Scale(x=0.06, y=0.06, z=0.1),
        height=ON_A_TABLE,
    )
    grasp = grasp_at(robot=robot, height=ON_A_TABLE, approach=Approach.FROM_ABOVE)
    arm = robot.all_arms[0]
    questions = [
        CanReach(grasp=grasp, arm=arm),
        *[
            kind(grasp=grasp, end_effector=arm.end_effector)
            for kind in (FitsBetweenFingers, HasRoomForHand, ReachesIntoContents)
        ],
    ]
    answers = [
        InTheWayOfHand(grasp=grasp, end_effector=arm.end_effector)(),
        *[each.said for each in questions],
    ]
    assert answers == [NOT_KNOWN] * len(answers)
