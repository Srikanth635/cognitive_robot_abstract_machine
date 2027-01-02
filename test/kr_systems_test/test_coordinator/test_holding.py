"""
How something is held: what the coordinator can choose from, and what Coraplex is given
to try.
"""

import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

pytest.importorskip("coraplex")
pytest.importorskip("kr_systems.coordinator.cram")
from kr_systems import NOT_KNOWN  # noqa: E402
from kr_systems.coordinator import Coordinator, OpenChoice  # noqa: E402
from kr_systems.coordinator.cram import (  # noqa: E402
    FingerInTheContents,
    HandOverTheOpening,
    IsWithinReach,
    OneAction,
    PropertiesExpert,
)
from kr_systems.coordinator.cram.action.left_to_coraplex import SampledStanding  # noqa: E402
from kr_systems.coordinator.cram.grasping.holding import WayOfHolding  # noqa: E402
from kr_systems.coordinator.cram.grasping.next_place import NextPlace  # noqa: E402
from kr_systems.coordinator.cram.reaching.reach_before_trying import (  # noqa: E402
    ReachBeforeTrying,
    Stop,
)
from kr_systems.world.world_agent import CanReach, OpeningWidthOf  # noqa: E402
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding  # noqa: E402
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor  # noqa: E402
from coraplex.plans.underspecified import ActionTrial  # noqa: E402
from coraplex.robot_plans.actions.composite.tool_based import PouringAction  # noqa: E402
from coraplex.robot_plans.actions.core.pick_up import PickUpAction  # noqa: E402
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction  # noqa: E402
from cramph.composites import Sequence  # noqa: E402
from cramph.context import StatechartContext  # noqa: E402
from cramph.statechart import Statechart  # noqa: E402
from krrood.entity_query_language.factories import entity, variable  # noqa: E402
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional as Pose,
    Pose3Dimensional,
)  # noqa: E402
from kr_systems.knowledge_systems.properties.digital_twin import SeenProperties  # noqa: E402
from semantic_digital_twin.datastructures.definitions import TorsoState  # noqa: E402
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate  # noqa: E402
from semantic_digital_twin.robots.hsrb import HSRB  # noqa: E402
from semantic_digital_twin.robots.pr2 import PR2  # noqa: E402
from semantic_digital_twin.robots.unitree_g1 import UnitreeG1  # noqa: E402
from semantic_digital_twin.semantic_annotations.semantic_annotations import (  # noqa: E402
    Floor,
    Handle,
    Mug,
    Plate,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)  # noqa: E402
from semantic_digital_twin.specifications.robots import RobotSpecification  # noqa: E402
from semantic_digital_twin.specifications.semantic_annotations import (  # noqa: E402
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.specifications.worlds import WorldSpecification  # noqa: E402
from semantic_digital_twin.world_description.geometry import Scale  # noqa: E402

from .conftest import Scripted

TOP = 0.95
ROOM = f"""<robot name="room"><link name="room"/>
<link name="table"><visual><geometry><box size="0.8 2.4 {TOP}"/></geometry></visual><collision><geometry><box size="0.8 2.4 {TOP}"/></geometry></collision></link>
<joint name="table_joint" type="fixed"><parent link="room"/><child link="table"/><origin xyz="2.6 0 {TOP / 2}"/></joint></robot>"""
HANDLE, RIM = "by the handle", "at the rim"
SIDE, ABOVE = "around it, from the side", "around it, from above"


def spawn(world, kind, body, pose, parent=None):
    SemanticAnnotationWithRootSpecification(
        name=body.name, semantic_annotation_type=kind, root_specification=body
    ).spawn(world=world, parent=parent, parent_T_self=pose)
    return next(
        each
        for each in world.semantic_annotations
        if type(each) is kind and each.root.name.name == body.name
    )


def room(kind, mesh, *, level=None, with_handle=False, robot_type=PR2):
    """
    A table, a robot and one thing.
    """
    folder = tempfile.mkdtemp()
    with open(f"{folder}/room.urdf", "w") as file:
        file.write(ROOM)
    mesh.export(f"{folder}/thing.stl")
    world = WorldSpecification.from_urdf(file_path=f"{folder}/room.urdf").create_world()
    RobotSpecification(
        semantic_annotation_type=robot_type,
        localization_pose=Pose.from_xyz_rpy(x=1.1),
    ).spawn(world=world)
    thing = spawn(
        world,
        kind,
        BodySpecification.mesh(name="thing", filename=f"{folder}/thing.stl"),
        Pose.from_xyz_rpy(x=2.35, z=TOP + mesh.extents[2] / 2 + 0.001),
    )
    if with_handle:
        spawn(
            world,
            Handle,
            BodySpecification.box(name="handle", scale=Scale(x=0.012, y=0.012, z=0.07)),
            Pose.from_xyz_rpy(x=-0.065),
            parent=thing.root,
        )
    if level is not None:
        with world.modify_world():
            world.add_semantic_annotation(
                semantic_annotation=SeenProperties(root=thing.root, fill_level=level)
            )
    robot = world.get_semantic_annotations_by_type(semantic_annotation_type=robot_type)[
        0
    ]
    context = StatechartContext.with_extensions(
        world=world,
        extensions=[RobotAccess(robot=robot), StatementGrounding(sampling_seed=0)],
    )
    return SimpleNamespace(world=world, robot=robot, thing=thing, context=context)


def vessel(radius=0.035, height=0.10, wall=0.004):
    side = trimesh.creation.annulus(r_min=radius - wall, r_max=radius, height=height)
    floor = trimesh.creation.cylinder(radius=radius - wall / 2, height=wall)
    floor.apply_translation([0, 0, (wall - height) / 2])
    return trimesh.util.concatenate([side, floor])


class Prefers(Scripted):
    """
    Takes the ways of holding in an order of its own, and reads nothing out of what is
    said.
    """

    def __init__(self, *order):
        super().__init__()
        self.order = order

    def _ask(self, text):
        fields = [
            each
            for each in text.split("open_fields")[1].splitlines()
            if each.startswith("- ")
        ]
        names = [each[2:].split(" (")[0] for each in fields if " (" in each]
        looked_up = [
            each[2:]
            for each in text.split("what_can_be_looked_up_afterwards")[1].splitlines()
            if each.startswith("- ")
        ]
        return {
            "experts": [
                {"field": each, "system": "properties", "because": "it knows the thing"}
                for each in names
            ],
            "questions": [
                {"field": each, "ask": "properties / what to mind", "question": "?"}
                for each in names
            ],
            "afterwards": [
                {
                    "what": each,
                    "has_to_be": "so" if "is held" in each else "either way",
                    "because": "that is wanted",
                }
                for each in looked_up
            ],
        }

    def _means(self, text):
        manners = [
            each[2:].split(" (")[0]
            for each in text.split("<numbers>")[1].split("<facts>")[0].splitlines()
            if each.startswith("- ") and " (" in each
        ]
        return {
            "readings": [],
            "nothing_to_mind": [
                {"about": each, "is_warned_of": "no", "because": "nothing concerns it"}
                for each in manners
            ],
        }

    def _left(self, text):
        left = text.split("options_left")[1].split("statements_and_facts")[0]
        self.left = next(
            (each, (f"{each}, ",)) for each in self.order if f"- {each}:" in left
        )
        return super()._left(text)


def taking(scene, *order, experts=(), **more):
    coordinator = Coordinator(experts=[PropertiesExpert(), *experts])
    one = OneAction(
        coordinator=coordinator,
        context=scene.context,
        action=PickUpAction,
        things={"grasp_candidate": scene.thing},
        open="grasp_candidate",
        intention="Take the thing",
        **more,
    )
    if order:
        with coordinator.asking(Prefers(*order), most=30):
            one.step.prepare()
    return one


def choice(one):
    return next(each for each in one.step.fields if isinstance(each, OpenChoice))


def facts(one, name):
    return next(each for each in choice(one).options if each.name == name).look()


def test_what_there_is_to_choose_from_depends_on_the_thing():
    with_handle = taking(room(Mug, vessel(), with_handle=True))
    assert [each.name for each in choice(with_handle).options] == [
        HANDLE,
        RIM,
        SIDE,
        ABOVE,
    ]
    plate = taking(room(Plate, trimesh.creation.cylinder(radius=0.12, height=0.02)))
    assert [each.name for each in choice(plate).options] == [SIDE, ABOVE]
    (side,), (above,) = facts(plate, SIDE), facts(plate, ABOVE)
    assert side.rules_out and above.rules_out, "the hand does not open wide enough"
    assert above.what.width.value == pytest.approx(0.24, abs=0.002)


def test_the_world_says_what_becomes_of_the_contents():
    one = taking(room(Mug, vessel(radius=0.04), level=0.9))
    kept = {
        name: [each.what for each in facts(one, name)] for name in (RIM, SIDE, ABOVE)
    }
    assert FingerInTheContents(is_so=True) in kept[RIM]
    assert (
        FingerInTheContents(is_so=False) in kept[SIDE]
        and HandOverTheOpening(is_so=False) in kept[SIDE]
    )
    assert HandOverTheOpening(is_so=True) in kept[ABOVE]
    assert not any(each.rules_out for name in kept for each in facts(one, name))
    nobody_measured = taking(room(Mug, vessel(radius=0.04)))
    assert FingerInTheContents(is_so=None) in [
        each.what for each in facts(nobody_measured, RIM)
    ]


def test_a_way_that_the_arm_never_reaches_is_ruled_out():
    one = taking(room(Mug, vessel(height=0.2), robot_type=HSRB))
    (above,), side = facts(one, ABOVE), facts(one, SIDE)
    assert above.rules_out and above.what == IsWithinReach()
    assert not any(each.rules_out for each in side)


@pytest.mark.parametrize("robot_type, hands", [(PR2, 2), (HSRB, 1)])
def test_a_robot_is_told_by_what_it_can_do_and_not_by_its_name(robot_type, hands):
    scene = room(Mug, vessel(), robot_type=robot_type)
    one = taking(scene)
    abilities = one.step.sort_of_step.robot
    assert len(abilities.hands) == hands
    (arm, *_) = scene.robot.all_arms
    opening = OpeningWidthOf(hand=arm.end_effector)()
    assert abilities.hands[0].opening.value == pytest.approx(opening, abs=1e-3)
    assert str(abilities) in one.step.things.values()
    assert robot_type.__name__ not in " ".join(map(str, one.step.things.values()))


def test_nobody_can_tell_how_a_hand_with_many_fingers_holds_something():
    one = taking(room(Mug, vessel(), robot_type=UnitreeG1))
    for name in (RIM, SIDE, ABOVE):
        (fact,) = facts(one, name)
        assert fact.holds is NOT_KNOWN and not fact.rules_out


def test_the_hand_leans_only_as_far_as_the_arm_needs_it():
    leans = {}
    for robot_type in (PR2, HSRB):
        one = taking(room(Mug, vessel(), robot_type=robot_type))
        way = next(each.thing for each in choice(one).options if each.name == ABOVE)
        found = one.ways_of_holding.possible(way=way)
        leans[robot_type] = {each.lean for each in found}
    assert leans[PR2] == {0.0}
    assert leans[HSRB] == {np.pi / 4}


def grasps_for(scene, *, yaw, along_the_table=0.0):
    """
    :param along_the_table: How far from where it is now the thing is put down, in m.
    :return: The grasps to try if the thing is put down turned like that.
    """
    ways = taking(scene).ways_of_holding
    way = next(each for each in WayOfHolding.all_of_them() if each.name == ABOVE)
    x, y, z = scene.thing.root.global_transform.to_np()[:3, 3]
    ways.next_place = NextPlace(
        thing=scene.thing.root,
        pose=Pose3Dimensional.from_xyz_rpy(
            x=x,
            y=y + along_the_table,
            z=z,
            yaw=yaw,
            reference_frame=scene.world.root,
        ),
        standing=SampledStanding(context=scene.context),
    )
    (arm,) = ways.arms()
    possible = [each.grasp for each in ways.possible(way=way)]
    return possible, ways.grasps_to_try(way=way, arm=arm)


def test_a_grasp_that_cannot_put_it_down_next_is_left_out():
    scene = room(Mug, trimesh.creation.box((0.2, 0.02, 0.06)), robot_type=HSRB)
    possible, ahead = grasps_for(scene, yaw=0.0)
    _, turned_around = grasps_for(scene, yaw=np.pi)
    assert 0 < len(ahead) < len(possible)
    assert 0 < len(turned_around) < len(possible)
    poses = [
        {each.grasp_pose.to_np().round(3).tobytes() for each in found}
        for found in (ahead, turned_around)
    ]
    assert poses[0] != poses[1], "which ones they are depends on how it lies there"


def rooms_behind_the_hand(scene, *, grasps, along_the_table):
    """:return: How far the wrist is from the nearest thing once it is put down, in m."""
    (arm,) = scene.robot.all_arms
    there = np.eye(4)
    there[1, 3] = along_the_table
    return [
        ReachBeforeTrying().room_at_the_wrist(
            stop=Stop(
                node=None,
                arm=arm,
                world_T_hand=there @ CanReach(grasp=each, arm=arm).poses_of_tool[0],
                world_T_standing=np.eye(4),
            ),
            robot=scene.robot,
            held=scene.thing.root,
        )
        for each in grasps
    ]


@pytest.mark.parametrize("side", [-1, 1], ids=["glass on one side", "on the other"])
def test_the_hand_does_not_lean_over_what_stands_beside_the_next_place(side):
    knife, away = trimesh.creation.box((0.2, 0.02, 0.06)), 0.6
    scene = room(Mug, knife, robot_type=HSRB)
    spawn(
        scene.world,
        Mug,
        BodySpecification.box(name="glass", scale=Scale(x=0.07, y=0.07, z=0.14)),
        Pose.from_xyz_rpy(x=2.35, y=away + side * 0.09, z=TOP + 0.071),
    )
    possible, tried = grasps_for(scene, yaw=0.0, along_the_table=away)
    about = {"along_the_table": away}
    assert min(rooms_behind_the_hand(scene, grasps=possible, **about)) < 0.02
    assert tried and min(rooms_behind_the_hand(scene, grasps=tried, **about)) >= 0.02


def test_what_comes_next_is_part_of_the_step():
    scene = room(Mug, vessel())
    pouring, nothing = taking(scene, followed_by=PouringAction), taking(scene)
    assert "Pour" in pouring.step.things["what is done with it next"]
    assert pouring.step.sort != nothing.step.sort, (
        "what is good for pouring is not kept for everything else"
    )
    assert "what is done with it next" not in nothing.step.things


def test_only_the_arm_of_the_plan_is_used_if_it_says_one():
    scene = room(Mug, vessel())
    way = lambda one: choice(one).options[-1].thing  # noqa: E731
    both, right = taking(scene), taking(scene, arm=scene.robot.right_arm)
    assert {each.arm for each in both.ways_of_holding.possible(way=way(both))} == {
        *scene.robot.all_arms
    }
    assert {each.arm for each in right.ways_of_holding.possible(way=way(right))} == {
        scene.robot.right_arm
    }


def test_an_action_that_says_how_it_holds_leaves_nothing_open():
    scene = room(Mug, vessel())
    one = OneAction(
        coordinator=Coordinator(experts=[PropertiesExpert()]),
        context=scene.context,
        action=PickUpAction,
        things={"grasp_candidate": scene.thing},
        intention="Take the thing",
    )
    assert not one.is_a_grasp and one.ways_of_holding is None
    assert not any(isinstance(each, OpenChoice) for each in one.step.fields)


def carried_out(scene, one):
    """:return: The plan's outcome, and how the thing was held in each trial."""
    tried, succeeds = [], ActionTrial.succeeds

    def watched(trial, **more):
        done = succeeds(trial, **more)
        tried.append((one.step.decisions["grasp_candidate"].chosen.name, done))
        return done

    executor = KinematicallySimulatedPlanExecutor(
        context=scene.context, collision_avoidance=True
    )
    one.join(executor=executor)
    ready = [
        ParkArmsAction(arms=scene.robot.all_arms),
        MoveTorsoAction(torso_state=TorsoState.HIGH),
    ]
    plan, chart = (
        Sequence(nodes=[*ready, one.designator]),
        Statechart(context=executor.context),
    )
    chart.add_node(node=plan)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ActionTrial, "succeeds", watched)
        executor.compile(statechart=chart)
        executor.attempt()
    return tried


def on_a_floor(scene):
    floor = spawn(
        scene.world,
        Floor,
        BodySpecification.box(name="floor", scale=Scale(x=7, y=7, z=0.02)),
        Pose.from_xyz_rpy(x=2.6, z=-0.012),
    )
    floor.navigable_space(robot=scene.robot, margin=0.0)
    return scene


def test_the_mug_is_lifted_with_its_handle():
    scene = on_a_floor(room(Mug, vessel(), with_handle=True))
    one = taking(scene, HANDLE)
    before = scene.thing.root.global_transform.to_np()[2, 3]
    carried_out(scene, one)
    assert one.follower.ran["grasp_candidate"] == HANDLE
    assert scene.thing.root.parent_connection.parent is one.arm.end_effector.tool_frame
    assert (
        scene.world.get_body_by_name(name="handle").parent_connection.parent
        is scene.thing.root
    ), "it is still on the mug"
    assert scene.thing.root.global_transform.to_np()[2, 3] > before + 0.05


def test_the_second_best_is_tried_if_the_first_cannot_be_done(monkeypatch):
    scene = on_a_floor(room(Mug, vessel(height=0.11)))
    one = taking(scene, ABOVE, SIDE)
    succeeds = ActionTrial.succeeds

    def never_from_above(trial, **more):
        return one.step.decisions["grasp_candidate"].chosen.name != ABOVE and succeeds(
            trial, **more
        )

    monkeypatch.setattr(ActionTrial, "succeeds", never_from_above)
    with one.coordinator.asking(Prefers(ABOVE, SIDE), most=10):
        tried = carried_out(scene, one)
    names = [name for name, _ in tried]
    assert names[0] == ABOVE and names == sorted(names), (
        "all of one way before the next"
    )
    assert one.follower.ran["grasp_candidate"] == SIDE
    now = one.step.decisions["grasp_candidate"]
    assert now.earlier.chosen.name == ABOVE and now.earlier.chosen.failed


def test_a_grasp_leads_back_to_what_was_decided():
    scene = room(Mug, vessel())
    one = taking(scene, SIDE)
    ways = one.ways_of_holding
    way = next(iter(ways))
    assert way.name == SIDE
    possible = variable(
        GraspCandidate, domain=[each.grasp for each in ways.possible(way=way)]
    )
    grasp = entity(possible).tolist()[0]
    assert ways.option_behind(grasp=grasp).thing is way
    above = next(each.thing for each in choice(one).options if each.name == ABOVE)
    other = ways.possible(way=above)[0].grasp
    assert not np.allclose(other.grasp_pose.to_np(), grasp.grasp_pose.to_np())
    assert ways.option_behind(grasp=other) is None, "nobody has offered that"
