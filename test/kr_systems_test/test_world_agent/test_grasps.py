"""
What can be asked about a grasp before the robot takes it, with a PR2 beside a table.
"""

import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from kr_systems.knowledge_core import DOES_NOT_APPLY, NOT_KNOWN
from krrood.entity_query_language.factories import entity, set_of, variable
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Handle,
    Knife,
    Mug,
    Plate,
    Table,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world_description.geometry import Scale

from .kitchen import Note
from kr_systems.world_agent import (
    Approach,
    ApproachOf,
    FitsBetweenFingers,
    GraspedPart,
    GraspsOn,
    HasRoomForHand,
    InTheWayOfHand,
    ReachesIntoContents,
    ShareOfOpeningCovered,
    WidthBetweenFingers,
    WorldAgent,
)

TOP = 0.75
ROOM = f"""<robot name="room"><link name="room"/>
<link name="table"><collision><geometry><box size="0.8 3 0.04"/></geometry></collision></link>
<joint name="table_joint" type="fixed"><parent link="room"/><child link="table"/><origin xyz="2 0 {TOP - 0.02}"/></joint></robot>"""


def vessel(radius, height, wall=0.004):
    """
    An open one, with its origin in the middle.
    """
    side = trimesh.creation.annulus(r_min=radius - wall, r_max=radius, height=height)
    floor = trimesh.creation.cylinder(radius=radius - wall / 2, height=wall)
    floor.apply_translation([0, 0, (wall - height) / 2])
    return trimesh.util.concatenate([side, floor])


def put(world, kind, name, mesh, y):
    path = f"{tempfile.mkdtemp()}/{name}.stl"
    mesh.export(path)
    at = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=1.8, y=y, z=TOP + mesh.extents[2] / 2 + 0.001
    )
    body = BodySpecification.mesh(name=name, filename=path)
    SemanticAnnotationWithRootSpecification(
        name=name, semantic_annotation_type=kind, root_specification=body
    ).spawn(world=world, parent=None, parent_T_self=at)
    return next(
        each
        for each in world.semantic_annotations
        if type(each) is kind and each.root.name.name == name
    )


@pytest.fixture(scope="module")
def scene():
    path = f"{tempfile.mkdtemp()}/room.urdf"
    with open(path, "w") as file:
        file.write(ROOM)
    world = WorldSpecification.from_urdf(file_path=path).create_world()
    RobotSpecification(
        semantic_annotation_type=PR2,
        localization_pose=HomogeneousTransformationMatrix3Dimensional(),
    ).spawn(world=world)
    made = dict(
        mug=put(world, Mug, "mug", vessel(0.04, 0.10), -1.2),
        cup=put(world, Mug, "cup", vessel(0.035, 0.10), -0.8),
        bowl=put(world, Mug, "bowl", vessel(0.08, 0.06), -0.4),
        plate=put(
            world,
            Plate,
            "plate",
            trimesh.creation.cylinder(radius=0.12, height=0.02),
            0.0,
        ),
        knife=put(world, Knife, "knife", trimesh.creation.box((0.2, 0.02, 0.01)), 0.4),
    )
    handle = BodySpecification.box(name="handle", scale=Scale(x=0.012, y=0.012, z=0.07))
    beside = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=-0.065)
    SemanticAnnotationWithRootSpecification(
        name="handle", semantic_annotation_type=Handle, root_specification=handle
    ).spawn(world=world, parent=made["cup"].root, parent_T_self=beside)
    with world.modify_world():
        world.add_semantic_annotation(
            semantic_annotation=Table(root=world.get_body_by_name(name="table"))
        )
        world.add_semantic_annotation(
            semantic_annotation=Note(root=made["mug"].root, fill_level=0.9)
        )
        world.add_semantic_annotation(
            semantic_annotation=Note(root=made["bowl"].root, fill_level=0.1)
        )
    robot = world.get_semantic_annotations_by_type(semantic_annotation_type=PR2)[0]
    agent = WorldAgent(world=world)
    agent.prepare()
    return SimpleNamespace(
        world=world, robot=robot, hand=robot.left_arm.end_effector, agent=agent, **made
    )


def grasps(scene, thing, part, approach=None):
    grasp = variable(GraspCandidate, domain=GraspsOn(thing=thing, part=part)())
    query = entity(grasp)
    if approach is not None:
        query = query.where(ApproachOf(grasp=grasp) == approach)
    return scene.agent.ask(query).holds


def answers(scene, kind, thing, part, approach=None):
    return [
        scene.agent.ask(kind(grasp=each, end_effector=scene.hand)).holds
        for each in grasps(scene, thing, part, approach)
    ]


def test_a_grasp_and_an_arm_are_found_in_one_query(scene):
    grasp = variable(
        GraspCandidate, domain=GraspsOn(thing=scene.mug, part=GraspedPart.BODY)()
    )
    arm = variable(Arm, domain=scene.robot.all_arms)
    hand = arm.end_effector
    query = set_of(arm, grasp).where(
        ApproachOf(grasp=grasp) == Approach.FROM_THE_SIDE,
        FitsBetweenFingers(grasp=grasp, end_effector=hand),
        HasRoomForHand(grasp=grasp, end_effector=hand),
    )
    found = scene.agent.ask(query).holds
    assert len(found) == 24, "twelve directions for each of the two arms"
    assert {type(each[arm]).__name__ for each in found} == {"PR2LeftArm", "PR2RightArm"}


def test_the_width_is_what_is_between_the_fingers(scene):
    width = lambda part, approach=None: [
        WidthBetweenFingers(grasp=each)()
        for each in grasps(scene, scene.mug, part, approach)
    ]  # noqa: E731
    assert width(GraspedPart.RIM) == pytest.approx([0.004] * 24, abs=0.001)
    assert width(GraspedPart.BODY) == pytest.approx([0.08] * 24, abs=0.002)
    assert (
        grasps(scene, scene.mug, GraspedPart.RIM)[0].width_along_closing_axis > 0.075
    ), "CRAM measures the whole mug"
    assert not any(answers(scene, FitsBetweenFingers, scene.plate, GraspedPart.BODY))


def test_grasps_on_a_handle_are_grasps_on_the_thing(scene):
    found = grasps(scene, scene.cup, GraspedPart.HANDLE)
    assert {each.graspable for each in found} == {scene.cup}, (
        "CRAM would lift only the handle otherwise"
    )
    assert np.allclose(
        [each.grasp_pose.to_np()[:3, 3] for each in found], [-0.065, 0, 0], atol=1e-6
    )
    assert max(WidthBetweenFingers(grasp=each)() for each in found) < 0.02
    room = answers(scene, HasRoomForHand, scene.cup, GraspedPart.HANDLE)
    assert any(room) and not all(room), "not from where the cup itself is"
    assert grasps(scene, scene.mug, GraspedPart.HANDLE) == []


def test_asking_leaves_the_handle_where_it_is(scene):
    mesh = scene.world.get_body_by_name(name="handle").collision.combined_mesh
    before = mesh.bounds.copy()
    for part in GraspedPart:
        answers(scene, HasRoomForHand, scene.cup, part)
    assert np.allclose(mesh.bounds, before)


def test_what_is_in_the_way_of_the_hand(scene):
    in_the_way = lambda approach: {
        body.name.name
        for each in answers(
            scene, InTheWayOfHand, scene.knife, GraspedPart.BODY, approach
        )
        for body in each
    }  # noqa: E731
    assert "table" in in_the_way(Approach.FROM_THE_SIDE)
    assert "table" not in in_the_way(Approach.FROM_ABOVE), (
        "the ends of the fingers reach what lies flat"
    )
    # the PR2 opens its hand all the way, and then its inner finger meets the other side of a narrow cup
    assert any(answers(scene, HasRoomForHand, scene.bowl, GraspedPart.RIM))
    upright = [
        each
        for each in grasps(scene, scene.cup, GraspedPart.RIM)
        if each.grasp_pose.to_np()[2, 0] < -0.999
    ]
    assert upright and not any(
        HasRoomForHand(grasp=each, end_effector=scene.hand)() for each in upright
    )


def test_a_finger_reaches_into_the_contents_only_at_the_rim(scene):
    assert all(answers(scene, ReachesIntoContents, scene.mug, GraspedPart.RIM))
    assert not any(
        answers(
            scene,
            ReachesIntoContents,
            scene.mug,
            GraspedPart.BODY,
            Approach.FROM_THE_SIDE,
        )
    )
    assert not any(answers(scene, ReachesIntoContents, scene.bowl, GraspedPart.RIM)), (
        "there is little in it"
    )
    assert NOT_KNOWN in answers(
        scene, ReachesIntoContents, scene.cup, GraspedPart.RIM
    ), "nobody has measured it"


def test_how_much_of_the_opening_is_under_the_hand(scene):
    share = lambda thing, approach: answers(
        scene, ShareOfOpeningCovered, thing, GraspedPart.BODY, approach
    )  # noqa: E731
    assert max(share(scene.mug, Approach.FROM_THE_SIDE)) == 0
    assert min(share(scene.mug, Approach.FROM_ABOVE)) > 0.5
    assert {*share(scene.knife, Approach.FROM_ABOVE)} == {DOES_NOT_APPLY}


def test_the_hand_is_not_moved_to_tell_its_shape(scene):
    before = scene.agent.moment
    answers(scene, HasRoomForHand, scene.mug, GraspedPart.BODY)
    assert scene.agent.moment == before


@pytest.mark.parametrize(
    "room, height",
    [(0.0, 0.0), (0.06, 0.06 - 0.05), (0.2, 0.05 - 0.02)],
    ids=["in the middle", "as high as the hand needs", "not above the top"],
)
def test_a_thing_is_held_higher_if_the_hand_needs_room_below(scene, room, height):
    grasp = variable(
        GraspCandidate,
        domain=GraspsOn(
            thing=scene.mug, part=GraspedPart.BODY, above_the_bottom=room
        )(),
    )
    level = entity(grasp).where(ApproachOf(grasp=grasp) == Approach.FROM_THE_SIDE)
    heights = [float(each.grasp_pose.to_np()[2, 3]) for each in level.tolist()]
    assert heights and heights == pytest.approx([height] * len(heights), abs=1e-6)


@pytest.mark.parametrize("beyond", [0.0, 0.013, 0.1])
def test_the_fingers_stay_out_of_the_table_from_above(scene, beyond):
    found = GraspsOn(thing=scene.bowl, part=GraspedPart.RIM, beyond_the_grasp=beyond)()
    low, high = scene.bowl.root.combined_mesh.bounds[:, 2]
    for each in found:
        height = float(each.grasp_pose.to_np()[2, 3])
        assert height >= min(low + beyond, high - 0.002) - 1e-6
        assert height < high
    assert found
