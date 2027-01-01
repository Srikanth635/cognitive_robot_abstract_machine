"""With a world of the semantic digital twin and CRAM's segmind.  It is skipped where CRAM is not installed."""

from dataclasses import dataclass

import pytest

pytest.importorskip("segmind")

from krrood.entity_query_language.factories import entity, not_, variable  # noqa: E402
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional as Transform  # noqa: E402
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName  # noqa: E402
from semantic_digital_twin.reasoning.predicates import SupportedBy  # noqa: E402
from semantic_digital_twin.semantic_annotations.mixins import HasFillLevel  # noqa: E402
from semantic_digital_twin.world import World  # noqa: E402
from semantic_digital_twin.world_description.connections import Connection6DoF, FixedConnection  # noqa: E402
from semantic_digital_twin.world_description.geometry import Box, Scale  # noqa: E402
from semantic_digital_twin.world_description.shape_collection import ShapeCollection  # noqa: E402
from semantic_digital_twin.world_description.world_entity import Body  # noqa: E402

from kr_systems.knowledge_systems.sensorimotor import (  # noqa: E402
    FlowBegins,
    FlowEnds,
    Holds,
    IsMissing,
    LiftOff,
    Outcome,
    SensorimotorSystem,
    compare,
    look_before,
)
from kr_systems.knowledge_systems.sensorimotor.digital_twin.movements import carrier_of, is_above, surface_below  # noqa: E402
from kr_systems.knowledge_systems.sensorimotor.digital_twin.observing import SegmindObserver  # noqa: E402
from kr_systems.knowledge_systems.sensorimotor.digital_twin.streams import StreamObserver  # noqa: E402


def box(name, x, y, z):
    return Body(name=PrefixedName(name=name), collision=ShapeCollection(shapes=[Box(scale=Scale(x=x, y=y, z=z))]))


@pytest.fixture
def scene():
    world, root = World(), Body(name=PrefixedName(name="root"))
    table, mug = box("table", 1, 1, 0.1), box("mug", 0.08, 0.08, 0.1)
    with world.modify_world():
        world.add_connection(connection=FixedConnection(parent=root, child=table))
        world.add_connection(connection=Connection6DoF.create_with_dofs(world=world, parent=root, child=mug))
    return world, table, mug


def put(mug, z):
    mug.parent_connection.origin = Transform.from_xyz_rpy(z=z, reference_frame=mug.parent_connection.parent)


ON_THE_TABLE, ABOVE = 0.1005, 0.4


def test_lift_off_and_contact_are_seen_once_each(scene):
    world, table, mug = scene
    put(mug, ON_THE_TABLE)
    observer = SegmindObserver(world=world, bodies=[mug])
    observer.look(0.0)
    assert observer.touched_by(mug) == [table]
    put(mug, ABOVE)
    [lifted] = observer.look(1.0)
    assert (lifted.makes_contact, lifted.with_object, lifted.at) == (False, table, 1.0)
    assert observer.look(2.0) == []
    put(mug, ON_THE_TABLE)
    [landed] = observer.look(3.0)
    assert landed.makes_contact and landed.senses is None


def test_a_query_with_a_predicate_of_cram(scene):
    world, table, mug = scene
    put(mug, ON_THE_TABLE)
    observer = SegmindObserver(world=world, bodies=[mug])
    observer.look(0.0)
    picking_up = SensorimotorSystem().expect("PickingUp", object=mug, support=table)
    compare(picking_up, observer.seen[1:], is_over=True)
    event = variable(LiftOff, picking_up.events)
    # whose lift-off is missing, and which is still on the table
    query = entity(event).where(
        event.tracked_object == mug,
        IsMissing(event=event),
        SupportedBy(supported=event.tracked_object, supporting=table),
    )
    assert [each.outcome for each in query.tolist()] == [Outcome.MISSING]


def test_what_has_to_be_so_before_is_checked_in_the_world(scene):
    world, table, mug = scene
    observer = SegmindObserver(world=world, bodies=[mug])
    put(mug, ABOVE)
    observer.look(0.0)
    picking_up = SensorimotorSystem().expect("PickingUp", object=mug, support=table)
    missing = look_before(picking_up, observer.touch)
    assert missing and {(each.first, each.second) for each in missing} == {(mug, table)}
    condition = variable(type(missing[0]), picking_up.phases[0].preconditions)
    assert entity(condition).where(not_(Holds(condition=condition))).tolist()
    put(mug, ON_THE_TABLE)
    observer.look(1.0)
    assert look_before(picking_up, observer.touch) == [] and picking_up.phases[0].can_start


# Pouring, with CRAM's model of liquids


@dataclass(eq=False, kw_only=True)
class Vessel(HasFillLevel):
    pass


@pytest.fixture
def vessels():
    world, root = World(), Body(name=PrefixedName(name="root"))
    carton, mug = box("carton", 0.1, 0.1, 0.2), box("mug", 0.1, 0.1, 0.2)
    with world.modify_world():
        world.add_connection(connection=FixedConnection(parent=root, child=mug))
        world.add_connection(connection=Connection6DoF.create_with_dofs(world=world, parent=root, child=carton))
        source, receiver = Vessel(root=carton), Vessel(root=mug)
        world.add_semantic_annotation(semantic_annotation=source)
        world.add_semantic_annotation(semantic_annotation=receiver)
    source.initialize_fill_level(initial_fill=0.8)
    receiver.initialize_fill_level(initial_fill=0.0)
    receiver.receive_outflow_from(source=source)
    return source, receiver


def tilt(source, angle):
    source.root.parent_connection.origin = Transform.from_xyz_rpy(
        x=-0.1, z=0.3, pitch=angle, reference_frame=source.root.parent_connection.parent
    )


def test_it_begins_to_run_and_stops(vessels):
    source, receiver = vessels
    stream = StreamObserver(source=source, receiver=receiver)
    pouring = SensorimotorSystem().expect("Pouring", object=source.root, goal=receiver.root, contents=stream.contents)
    for at, angle in enumerate((0.0, 1.0, 1.0, 0.0)):
        tilt(source, angle)
        stream.look(float(at))
    assert [(each.makes_contact, each.at) for each in stream.seen] == [(True, 1.0), (False, 3.0)]
    compare(pouring, stream.seen, is_over=True)
    assert [pouring.event_of(each).outcome for each in (FlowBegins, FlowEnds)] == [Outcome.AS_PREDICTED] * 2


def test_nothing_runs_beside_the_opening(vessels):
    source, receiver = vessels
    stream = StreamObserver(source=source, receiver=receiver)
    source.root.parent_connection.origin = Transform.from_xyz_rpy(x=-0.6, z=0.3, pitch=1.0, reference_frame=source.root.parent_connection.parent)
    assert stream.look(0.0) == []


def test_what_is_in_a_vessel_is_told_by_its_level(vessels):
    """segmind cannot see contents, so it must not be asked whether they are there."""
    source, receiver = vessels
    stream = StreamObserver(source=source, receiver=receiver)
    assert stream.touch(stream.contents, source.root) and stream.touch(receiver.root, stream.contents) is False
    assert stream.touch(source.root, receiver.root) is None


def test_above_or_right_beside_it_but_higher(vessels):
    source, receiver = vessels
    for x, z, expected in ((0.0, 0.3, True), (-0.12, 0.05, True), (-0.12, -0.05, False), (-0.6, 0.3, False)):
        source.root.parent_connection.origin = Transform.from_xyz_rpy(x=x, z=z, reference_frame=source.root.parent_connection.parent)
        assert is_above(source.root, receiver.root) is expected


# %% which surface is meant


@dataclass
class NoRobot:
    bodies: tuple = ()


def test_a_neighbour_is_no_support(scene):
    world, table, mug = scene
    cup = box("cup", 0.08, 0.08, 0.1)
    with world.modify_world():
        world.add_connection(connection=Connection6DoF.create_with_dofs(world=world, parent=world.root, child=cup))
    put(mug, ON_THE_TABLE)
    cup.parent_connection.origin = Transform.from_xyz_rpy(x=0.0802, z=ON_THE_TABLE, reference_frame=world.root)
    observer = SegmindObserver(world=world, bodies=[mug])
    observer.look(0.0)
    touched = observer.touched_by(mug)
    assert set(touched) == {table, cup} and carrier_of(mug, among=touched) is table


@pytest.mark.parametrize("height", [ON_THE_TABLE - 0.01, ON_THE_TABLE, ABOVE])
def test_the_surface_below_a_place(scene, height):
    world, table, mug = scene
    place = Transform.from_xyz_rpy(x=0.3, z=height, reference_frame=world.root).pose
    assert surface_below(mug, at=place, robot=NoRobot()) is table


def test_no_surface_beside_the_table(scene):
    world, _, mug = scene
    place = Transform.from_xyz_rpy(x=3.0, z=ABOVE, reference_frame=world.root).pose
    assert surface_below(mug, at=place, robot=NoRobot()) is None
