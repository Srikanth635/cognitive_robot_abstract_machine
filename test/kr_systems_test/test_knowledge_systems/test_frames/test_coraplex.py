"""
Action designators of Coraplex and what the frames know about their open fields.  Coraplex is not needed: the actions here only
have the names and fields that the plugin relies on.  Whether the real ones still have them is asked at the end, if it is installed.
"""

import pathlib
import re
import subprocess
import sys
from dataclasses import dataclass

import pytest
from krrood.entity_query_language.factories import a, variable, variable_from
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Container,
    CounterTop,
    Fridge,
    MilkCarton,
    Mug,
    ShelfLayer,
    Table,
    Tool,
    WineBottle,
)
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_entity import Body
from .small_worlds import world_with

from kr_systems.knowledge_systems.frames import coraplex
from kr_systems.knowledge_systems.frames.coraplex import (
    TRANSLATIONS,
    Designator,
    DesignatorAdvisor,
    DesignatorError,
    State,
    check_against,
)
from kr_systems.knowledge_systems.frames import FrameGenerator, KnowledgeBase, household
from kr_systems.knowledge_systems.frames.digital_twin import AnnotationDescriber, WorldReader


@dataclass(kw_only=True, eq=False)
class NavigateAction:
    planar_goal_pose: Pose2Dimensional
    position_threshold: float = 0.01


@dataclass(kw_only=True, eq=False)
class PickUpAction:
    grasp_candidate: GraspCandidate
    arm: str
    retreat_distance: float = 0.1


@dataclass(kw_only=True, eq=False)
class PlaceAction:
    graspable: IsGraspable
    goal_pose: Pose3Dimensional
    arm: str


@dataclass(kw_only=True, eq=False)
class PouringAction:
    target_container: Body
    source_container: Tool
    arm: str
    tilt_angle: float = 1.85


@dataclass(kw_only=True, eq=False)
class CarryAction:
    navigate: NavigateAction


@dataclass(kw_only=True, eq=False)
class MoveAndPickUpAction:
    navigate: NavigateAction
    pick_up: PickUpAction


@dataclass(kw_only=True, eq=False)
class MoveAndPlaceAction:
    carry: CarryAction
    place: PlaceAction


@dataclass(kw_only=True, eq=False)
class PickAndPlaceAction:
    pick_up: PickUpAction
    place: PlaceAction


@dataclass(kw_only=True, eq=False)
class DanceAction:
    arm: str


STAND_INS = (
    NavigateAction, PickUpAction, PlaceAction, PouringAction, MoveAndPickUpAction, MoveAndPlaceAction, PickAndPlaceAction,
)  # fmt: skip


@pytest.fixture(scope="module")
def world():
    small = (0.09, 0.09, 0.1)
    return world_with(
        (Table, "table", 0.0, 0.70, (1.2, 0.8, 0.04)), (Bowl, "bowl", 0.0, 0.75, (0.16, 0.16, 0.07)),
        (CounterTop, "counter", 3.0, 0.90, (1.2, 0.8, 0.04)), (MilkCarton, "milk", 2.8, 1.02, (0.07, 0.07, 0.2)),
        (WineBottle, "wine", 3.2, 1.07, (0.08, 0.08, 0.3)), (Mug, "mug", 3.0, 0.97, small),
        (ShelfLayer, "shelf", 6.0, 1.50, (1.2, 0.8, 0.04)), (ShelfLayer, "low_shelf", 6.0, 0.50, (1.2, 0.8, 0.04)),
    )  # fmt: skip


@pytest.fixture
def advise(world):
    knowledge = KnowledgeBase(describer=AnnotationDescriber(other=household()))
    reader = WorldReader(world=world, context="kitchen")
    return DesignatorAdvisor(generator=FrameGenerator(knowledge=knowledge), reader=reader).advise


def the(world, kind):
    return next(annotation for annotation in world.semantic_annotations if type(annotation) is kind)


def grasp(world, kind):
    return GraspCandidate.from_body_origin(graspable=the(world, kind))


def names(annotations):
    return [annotation.name.name for annotation in annotations]


# What a designator says ----------------------------------------------------------------


def test_every_field_is_stated_open_or_a_default(world):
    pattern = a(MoveAndPickUpAction)(pick_up=a(PickUpAction)(arm="left", grasp_candidate=variable_from([1, 2])))
    states = {found.path: found.state for found in Designator.of(pattern).fields}
    assert states == {
        "navigate.planar_goal_pose": State.OPEN,
        "navigate.position_threshold": State.DEFAULT,
        "pick_up.grasp_candidate": State.CANDIDATES,
        "pick_up.arm": State.STATED,
        "pick_up.retreat_distance": State.DEFAULT,
    }


def test_a_default_that_is_asked_for_is_open():
    assert Designator.of(a(PouringAction)(tilt_angle=...)).field("tilt_angle").state is State.OPEN


def test_an_action_with_everything_in_it_is_a_designator_too(world, advise):
    action = PickUpAction(grasp_candidate=grasp(world, Mug), arm="left")
    (advice,) = advise(action)
    assert advice.frame.kind == "PickingUp" and not advice.open_fields
    assert advice.field("retreat_distance").field.state is State.DEFAULT


# What the frames say -------------------------------------------------------------------


def test_the_open_source_is_what_the_substance_is_kept_in(world, advise):
    (advice,) = advise(a(PouringAction)(target_container=the(world, Bowl).root), substance="Milk")
    source = advice.field("source_container")
    assert source.role == "source" and names(source.suggested) == ["milk"]
    assert "Tool" in source.remark  # which a milk carton is not in the digital twin
    assert advice.added["amount"].value == 200 and "source" not in advice.added
    assert advice.field("tilt_angle").field.value == 1.85


def test_candidates_of_the_designator_are_put_in_order(world, advise):
    among = [the(world, kind) for kind in (Bowl, Mug, WineBottle, MilkCarton)]
    pattern = a(PouringAction)(
        target_container=the(world, Bowl).root, source_container=variable(Container, domain=among)
    )
    (advice,) = advise(pattern, substance="Milk")
    candidates = advice.field("source_container").choice.candidates
    assert [c.fit for c in candidates] == ["usual", "possible", "unlikely", "unlikely"]
    assert candidates[0].entity.endswith("milk")


def test_many_grasps_of_one_object_are_about_that_object(world, advise):
    (advice,) = advise(a(PickUpAction)(grasp_candidate=variable_from([grasp(world, Mug), grasp(world, Mug)])))
    assert advice.field("grasp_candidate").entity.endswith("mug") and not advice.problem
    (advice,) = advise(a(PickUpAction)(grasp_candidate=variable_from([grasp(world, Mug), grasp(world, Bowl)])))
    assert advice.problem and advice.field("grasp_candidate").choice.chosen is None


def test_a_pose_stands_for_the_surface_under_it(world, advise):
    def at(kind, z):
        pose = Pose3Dimensional.from_xyz_rpy(x=0.1, z=z, reference_frame=the(world, kind).root)
        (advice,) = advise(a(PlaceAction)(graspable=the(world, Mug), goal_pose=pose))
        return advice.field("goal_pose").entity

    assert at(Table, 0.05).endswith("table")
    assert at(CounterTop, 0.02).endswith("counter")


def test_of_two_shelves_above_each_other_the_closest_counts(world):
    reader = WorldReader(world=world, context="kitchen")
    assert reader.surface_under([0.0, 6.0, 0.9]).endswith("low_shelf")
    assert reader.surface_under([0.0, 6.0, 1.6]) == "shelf"
    assert reader.surface_under([0.0, 6.0, 0.1]) is None and reader.surface_under([0.0, 9.0, 1.0]) is None


def test_an_open_place_is_the_usual_one(world, advise):
    (advice,) = advise(a(MoveAndPlaceAction)(place=a(PlaceAction)(graspable=the(world, Mug))))
    assert names(advice.field("place.goal_pose").suggested)[0] in ("shelf", "low_shelf")
    assert not advice.field("place.goal_pose").choice.is_settled


def test_equally_usual_places_are_named_and_none_is_chosen(world, advise):
    (advice,) = advise(a(MoveAndPlaceAction)(place=a(PlaceAction)(graspable=the(world, Mug))))
    place = advice.field("place.goal_pose")
    assert place.entity is None and set(names(place.by_rank[0])) == {"shelf", "low_shelf"}
    assert [thing for group in place.by_rank for thing in group] == list(place.suggested)
    assert "are equally usual" in str(place)
    standing = advice.field("carry.navigate.planar_goal_pose")
    assert not standing.suggested and "are equally usual" in standing.remark
    (location,) = [expected for expected in advice.leads_to if expected.slot == "target.location"]
    assert {"shelf", "low_shelf"} <= {name.rpartition("/")[2] for name in location.places}


def test_where_to_stand_is_where_the_thing_is(world, advise):
    (advice,) = advise(a(MoveAndPickUpAction)(pick_up=a(PickUpAction)(grasp_candidate=grasp(world, Mug))))
    assert names(advice.field("navigate.planar_goal_pose").suggested) == ["counter"]


def test_what_is_picked_up_is_what_is_placed(world, advise):
    picking, placing = advise(a(PickAndPlaceAction)(pick_up=a(PickUpAction)(grasp_candidate=grasp(world, Mug))))
    assert picking.frame.kind == "PickingUp" and placing.frame.kind == "Placing"
    assert placing.field("place.graspable").entity.endswith("mug")
    assert all(found.path.startswith("place.") for found in placing.fields)


def test_driving_to_a_pose_is_driving_to_what_is_there(world, advise):
    pose = Pose2Dimensional.from_xy_yaw(x=0.9, y=3.0, reference_frame=world.root)
    (advice,) = advise(a(NavigateAction)(planar_goal_pose=pose))
    assert advice.field("planar_goal_pose").entity.endswith("counter")


def test_candidates_that_are_worked_out_later_are_left_alone(world, advise):
    def poses():
        raise AssertionError("somebody has started to work them out")
        yield

    navigate = a(NavigateAction)(planar_goal_pose=variable(Pose2Dimensional, domain=poses()))
    (advice,) = advise(
        a(MoveAndPickUpAction)(navigate=navigate, pick_up=a(PickUpAction)(grasp_candidate=grasp(world, Mug)))
    )
    assert advice.field("navigate.planar_goal_pose").field.candidates is None


def test_the_designator_stays_as_it_is(world, advise):
    pattern = a(PouringAction)(target_container=the(world, Bowl).root)
    advise(pattern, substance="Milk")
    assert set(pattern._kwargs_) == {"target_container"}


def test_what_has_no_frame_is_refused(advise):
    with pytest.raises(DesignatorError, match="DanceAction"):
        advise(a(DanceAction)(arm="left"))


def test_it_can_be_read(world, advise):
    (advice,) = advise(a(PouringAction)(target_container=the(world, Bowl).root), substance="Milk")
    text = str(advice)
    assert "source_container (open)" in text and "defaults of Coraplex: tilt_angle=1.85" in text


# Before, after, and what became of it ----------------------------------------------------


def test_both_frames_are_in_the_printout(world, advise):
    (advice,) = advise(a(PickUpAction)(grasp_candidate=grasp(world, Mug)))
    assert "before: robot.hand_empty: true" in str(advice) and "after: robot.hand_empty: false" in str(advice)


def test_putting_down_builds_on_picking_up(world, advise):
    picking, placing = advise(a(PickAndPlaceAction)(pick_up=a(PickUpAction)(grasp_candidate=grasp(world, Mug))))
    for slot in ("robot.hand_empty", "target.held"):
        assert placing.frame.starts_as.slot(slot).value == picking.frame.ends_as.slot(slot).value
        assert placing.frame.starts_as.slot(slot).status == "observed"
    verdicts = {expected.sentence: expected.verdict for expected in placing.frame.expectations}
    assert verdicts["the target is in the hand"] == "satisfied"


@pytest.fixture
def placing():
    """A world with a mug that is to be put on the table, and what the frames say of that."""
    small = world_with(
        (Table, "table", 0.0, 0.70, (1.2, 0.8, 0.04)), (CounterTop, "counter", 3.0, 0.90, (1.2, 0.8, 0.04)),
        (Mug, "mug", 3.0, 0.97, (0.09, 0.09, 0.1)),
    )  # fmt: skip
    knowledge = KnowledgeBase(describer=AnnotationDescriber(other=household()))
    reader = WorldReader(world=small, context="kitchen")
    advisor = DesignatorAdvisor(generator=FrameGenerator(knowledge=knowledge), reader=reader)
    pose = Pose3Dimensional.from_xyz_rpy(z=0.77, reference_frame=small.root)
    (advice,) = advisor.advise(a(PlaceAction)(graspable=the(small, Mug), goal_pose=pose))
    return advisor, advice, the(small, Mug)


def put(thing, y, z):
    world, body = thing.root._world, thing.root
    pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(y=y, z=z, reference_frame=world.root)
    with world.modify_world():
        world.remove_connection(connection=body.parent_connection)
        moved = FixedConnection(parent=world.root, child=body, parent_T_connection_expression=pose)
        world.add_connection(connection=moved)


@pytest.mark.parametrize(
    "y, z, found",
    [(0.0, 0.77, "table"), (0.0, 1.01, "on nothing, somewhere above"), (3.0, 0.97, "counter")],
    ids=["on the table", "above the table", "left on the counter"],
)
def test_where_it_ended_up_is_held_against_the_frame_afterwards(placing, y, z, found):
    advisor, advice, mug = placing
    put(mug, y, z)
    outcome = advisor.check(advice)
    location = next(f for f in outcome.findings if f.expected.slot == "target.location")
    assert found in location.found
    assert (location not in outcome.differences) == (found == "table")
    assert ("did not go as expected" in str(outcome)) == (not outcome.is_as_expected)


def test_checking_changes_nothing(placing):
    advisor, advice, mug = placing
    put(mug, 0.0, 1.01)
    world = mug.root._world
    before = hash(world), world.state._data.copy(), mug.root.global_transform.to_np().copy()
    advisor.check(advice)
    assert hash(world) == before[0]
    assert (world.state._data == before[1]).all() and (mug.root.global_transform.to_np() == before[2]).all()


@pytest.fixture
def pouring():
    """Milk, and two mugs that are equally good to pour it into."""
    small = world_with(
        (CounterTop, "counter", 3.0, 0.90, (1.2, 0.8, 0.04)), (MilkCarton, "milk", 2.8, 1.02, (0.07, 0.07, 0.2)),
        (Mug, "mug", 3.0, 0.97, (0.09, 0.09, 0.1)), (Mug, "mug_2", 3.2, 0.97, (0.09, 0.09, 0.1)),
    )  # fmt: skip
    reader = WorldReader(world=small, context="kitchen")
    advisor = DesignatorAdvisor(generator=FrameGenerator(knowledge=KnowledgeBase(describer=AnnotationDescriber(other=household()))), reader=reader)
    (advice,) = advisor.advise(a(PouringAction)(source_container=the(small, MilkCarton), target_container=...), substance="Milk")
    return advisor, advice, the(small, Mug)


@pytest.mark.parametrize("is_empty, verdict", [(True, "different"), (False, "as expected"), (None, "not visible")])
def test_what_was_poured_into_is_looked_at_once_somebody_says_what_it_was(pouring, monkeypatch, is_empty, verdict):
    advisor, advice, mug = pouring
    read = WorldReader._moment
    said = {} if is_empty is None else {"empty": is_empty}
    monkeypatch.setattr(WorldReader, "_moment", lambda self, thing: read(self, thing) | (said if thing is mug else {}))
    (unsaid,) = advisor.check(advice).not_checked
    assert unsaid.expected.slot == "target.empty" and unsaid.standing == "open"
    outcome = advisor.check(advice, target=mug)
    (level,) = [found for found in outcome.findings if found.expected.slot == "target.empty"]
    assert level.verdict.value == verdict and not outcome.not_checked
    assert level.is_hypothesis and level.standing == {True: "disagreed", False: "agreed", None: "open"}[is_empty]


def test_a_role_that_there_is_not_is_refused(pouring):
    advisor, advice, mug = pouring
    with pytest.raises(DesignatorError, match="no role destination"):
        advisor.check(advice, destination=mug)


@pytest.mark.parametrize("y, is_best", [(6.0, True), (3.0, False)], ids=["fridge", "counter"])
def test_a_place_that_is_only_the_second_choice_is_named_as_such(y, is_best):
    small = world_with(
        (CounterTop, "counter", 3.0, 0.90, (1.2, 0.8, 0.04)), (Fridge, "fridge", 6.0, 0.90, (1.2, 0.8, 0.04)),
        (MilkCarton, "milk", 3.0, 1.02, (0.07, 0.07, 0.2)),
    )  # fmt: skip
    reader = WorldReader(world=small, context="kitchen")
    advisor = DesignatorAdvisor(generator=FrameGenerator(knowledge=KnowledgeBase(describer=AnnotationDescriber(other=household()))), reader=reader)
    (advice,) = advisor.advise(a(PlaceAction)(graspable=the(small, MilkCarton), goal_pose=...))
    put(the(small, MilkCarton), y, 1.02)
    (found,) = [each for each in advisor.check(advice).findings if each.expected.slot == "target.location"]
    assert found.standing == "agreed"
    assert found.verdict.value == ("as expected" if is_best else "not the first choice")
    assert is_best or "not the first choice: that is " in str(found)


# Keeping the two apart ------------------------------------------------------------------


def test_nobody_imports_coraplex():
    package = pathlib.Path(coraplex.__file__).parent
    for path in package.rglob("*.py"):
        code = path.read_text()
        assert not re.search(r"^\s*(from|import) (coraplex|kr_systems\.cram_interface\.(actions|plans))", code, re.MULTILINE), path
        assert set(re.findall(r"from kr_systems\.knowledge_systems\.(frames(?!\.coraplex)[\w.]*) import", code)) <= {"frames", "frames.digital_twin"}, path
    for path in package.parent.rglob("*.py"):
        if package not in path.parents:
            assert "coraplex" not in path.read_text().lower(), path


def test_it_works_without_coraplex():
    code = "import sys; sys.modules['coraplex'] = None; from kr_systems.knowledge_systems.frames import coraplex"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_change_in_coraplex_is_noticed():
    assert check_against(STAND_INS) == []

    @dataclass(kw_only=True, eq=False)
    class Changed:
        source: Tool
        target_container: Body

    Changed.__name__ = "PouringAction"
    others = [action for action in STAND_INS if action not in (PouringAction, NavigateAction)]
    assert check_against([*others, Changed]) == [
        "There is no NavigateAction.", "PouringAction has no field source_container.",
    ]  # fmt: skip


def test_the_real_actions_are_as_written_down():
    """Fails if Coraplex has renamed something.  Then ``correspondence.py`` is what to change."""
    transporting = pytest.importorskip("coraplex.robot_plans.actions.composite.transporting")
    tool_based = pytest.importorskip("coraplex.robot_plans.actions.composite.tool_based")
    real = {name: getattr(transporting, name, None) or getattr(tool_based, name, None) for name in TRANSLATIONS}
    assert check_against(filter(None, real.values())) == []


def test_a_real_designator_is_understood(world, advise):
    transporting = pytest.importorskip("coraplex.robot_plans.actions.composite.transporting")
    designator = transporting.MoveAndPickUpAction.from_graspable_by_closest_grasps(
        graspable=the(world, Mug), arm=None, context=None
    )
    (advice,) = advise(designator)
    assert advice.field("pick_up.grasp_candidate").entity.endswith("mug")
    assert names(advice.field("navigate.planar_goal_pose").suggested) == ["counter"]
