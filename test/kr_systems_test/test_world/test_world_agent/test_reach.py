"""
Which grasps the joints of a robot allow from any place to stand, for two robots.
"""

import pytest
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import Mug
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale

from kr_systems.world.world_agent import (
    Approach,
    ApproachOf,
    CanReach,
    GraspedPart,
    GraspsOn,
)

ON_A_TABLE, ON_AN_ISLAND = 0.75, 1.0


# %% two robots with something before them


@pytest.fixture(scope="module", params=[PR2, HSRB], ids=lambda each: each.__name__)
def robot(request):
    """
    A robot with one mug on a table, and another one on a kitchen island.
    """
    world = World.create_with_root_body(root_body_name="room")
    RobotSpecification(
        semantic_annotation_type=request.param,
        localization_pose=HomogeneousTransformationMatrix3Dimensional(),
    ).spawn(world=world)
    for height in (ON_A_TABLE, ON_AN_ISLAND):
        name = f"mug at {height}"
        SemanticAnnotationWithRootSpecification(
            name=name,
            semantic_annotation_type=Mug,
            root_specification=BodySpecification.box(
                name=name, scale=Scale(x=0.06, y=0.06, z=0.1)
            ),
        ).spawn(
            world=world,
            parent=None,
            parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=3.0, z=height
            ),
        )
    (found,) = world.get_semantic_annotations_by_type(
        semantic_annotation_type=request.param
    )
    return found


def grasp_at(*, robot, height: float, approach: Approach) -> GraspCandidate:
    """
    :return: A grasp around the mug at a height.
    """
    mug = next(
        each
        for each in robot._world.get_semantic_annotations_by_type(
            semantic_annotation_type=Mug
        )
        if each.root.name.name == f"mug at {height}"
    )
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
