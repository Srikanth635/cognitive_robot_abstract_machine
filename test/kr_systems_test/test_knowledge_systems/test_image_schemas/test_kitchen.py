"""In CRAM's own kitchen, with a PR2.  It is skipped where CRAM is not installed."""

from contextlib import contextmanager

import pytest

pytest.importorskip("coraplex")

from krrood.entity_query_language.factories import entity, set_of, variable  # noqa: E402
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional as Transform  # noqa: E402
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment  # noqa: E402
from semantic_digital_twin.robots.pr2 import PR2  # noqa: E402
from semantic_digital_twin.semantic_annotations.semantic_annotations import Cupboard, Fridge, MilkCarton, Table  # noqa: E402
from semantic_digital_twin.specifications.connections import Connection6DoFSpecification  # noqa: E402
from semantic_digital_twin.specifications.robots import RobotSpecification  # noqa: E402
from semantic_digital_twin.world_description.geometry import Scale  # noqa: E402

from kr_systems.knowledge_systems.image_schemas import (  # noqa: E402
    GoesOutOf,
    ImageSchema,
    ImageSchemas,
    Link,
    Opening,
    PartWhole,
    Requires,
    SourcePathGoal,
    scenes_like_now,
)
from kr_systems.knowledge_systems.image_schemas.digital_twin import HoldsNow, WorldLooks  # noqa: E402

FETCHING = "take the milk out of the closed fridge and put it on the table"


IN_THE_DRAWER = 0.2
"""The height of a carton that stands in the drawer of the fridge, in m.  The fridge has no shelves in this kitchen."""


class Kitchen:
    def __init__(self):
        self.world = KitchenEnvironment().create_world()
        RobotSpecification(semantic_annotation_type=PR2, localization_pose=Transform.from_xyz_rpy(x=1.5, y=0)).spawn(world=self.world)
        [self.fridge] = self.of(Fridge)
        [self.door] = self.fridge.doors
        self.table = next(each for each in self.of(Table) if each.name.name == "coffee_table")
        self.hand = self.of(PR2)[0].all_end_effectors[0]
        place = self.fridge.root.global_transform.to_np()[:3, 3]
        self.in_the_fridge = (*place[:2], IN_THE_DRAWER)
        self.carton = MilkCarton.create_with_new_body_in_world(
            name="milk",
            world=self.world,
            scale=Scale(x=0.06, y=0.06, z=0.2),
            world_root_T_self=self.at(*self.in_the_fridge),
            parent_connection_specification=Connection6DoFSpecification(),
        )

    def of(self, kind):
        return self.world.get_semantic_annotations_by_type(semantic_annotation_type=kind)

    def at(self, x, y, z):
        return Transform.from_xyz_rpy(x=x, y=y, z=z, reference_frame=self.world.root)

    def put(self, x, y, z):
        self.carton.root.parent_connection.origin = self.at(x, y, z)

    def put_on_the_table(self, higher=0.0):
        x, y, z = self.table.root.global_transform.to_np()[:3, 3]
        top = z + self.table.root.combined_mesh.bounds[1][2]
        self.put(x, y, top + 0.1005 + higher)

    @contextmanager
    def held(self):
        """With the carton in the hand, wherever both are, as CRAM attaches what has been gripped."""
        carton = self.carton.root
        with self.world.modify_world():
            self.world.move_branch_with_fixed_connection(branch_root=carton, new_parent=self.hand.tool_frame)
        try:
            yield
        finally:
            self.world.move_branch(branch_root=carton, new_parent=self.world.root)
            with self.world.modify_world():
                Connection6DoFSpecification().reconnect(world=self.world, child=carton)

    def open(self, door, share):
        limits = door.movable_joint.dof.limits
        furthest = max((limits.lower.position, limits.upper.position), key=abs)
        door.movable_joint.position = share * furthest


@pytest.fixture(scope="module")
def made():
    return Kitchen()


@pytest.fixture
def kitchen(made):
    made.open(made.door, 0)
    made.put(*made.in_the_fridge)
    return made


@pytest.fixture
def fetching(kitchen):
    return ImageSchemas().imagine(FETCHING, carton=kitchen.carton, fridge=kitchen.fridge, door=kitchen.door, table=kitchen.table, hand=kitchen.hand)


def scenes(event):
    return [each.number + 1 for each in scenes_like_now(event, WorldLooks())]


def test_the_world_tells_how_far_the_milk_has_come(kitchen, fetching):
    assert scenes(fetching) == [1, 2]
    kitchen.open(kitchen.door, 1)
    assert scenes(fetching) == [3, 4]
    kitchen.put_on_the_table()
    assert scenes(fetching) == [9, 10]  # they only differ in whether a hand pushes the door
    kitchen.open(kitchen.door, 0)
    assert scenes(fetching) == [11, 12]


def test_what_is_missing_for_the_milk_to_come_out(kitchen, fetching):
    out, needed = variable(SourcePathGoal, fetching.schemas), variable(ImageSchema, fetching.schemas)
    missing = set_of(out, needed).where(
        GoesOutOf(movement=out, container=kitchen.fridge), out.mover == kitchen.carton, Requires(schema=out, needed=needed), HoldsNow(schema=needed) == False
    )
    assert {type(each[needed]).__name__ for each in missing.tolist()} == {"Opening", "Link"}
    kitchen.open(kitchen.door, 1)
    assert {type(each[needed]).__name__ for each in missing.tolist()} == {"Link"}


def test_what_the_opening_needs_is_the_door(kitchen, fetching):
    [opening] = [each for each in fetching.schemas if isinstance(each, Opening)]
    movement = variable(SourcePathGoal, opening.conditions)
    assert kitchen.door in [each.mover for each in entity(movement).tolist()]


def test_a_door_that_turns_the_other_way_is_closed_at_first_too(kitchen):
    cupboard = next(each for each in kitchen.of(Cupboard) if each.name.name == "cupboard")
    looks, opening = WorldLooks(), Opening(locatum=cupboard)
    assert [door.opening_ratio for door in cupboard.doors] == [0, 1]  # as CRAM has it
    assert looks(opening) is False
    kitchen.open(cupboard.doors[1], 1)
    assert looks(opening) is True
    kitchen.open(cupboard.doors[1], 0.5)
    assert looks(opening) is True, "open begins at half of the way, as for all systems"
    kitchen.open(cupboard.doors[1], 0.4)
    assert looks(opening) is False
    kitchen.open(cupboard.doors[1], 0)


def test_picking_up_ends_with_the_thing_in_the_hand(kitchen):
    kitchen.put_on_the_table()
    picking_up = ImageSchemas().imagine("PickUpAction", hand=kitchen.hand, object=kitchen.carton, support=kitchen.table)
    assert scenes(picking_up) == [1]
    kitchen.put_on_the_table(higher=0.3)
    assert scenes(picking_up) == []  # it is above the table, but in no hand
    with kitchen.held():
        assert scenes(picking_up) == [3]


def test_what_the_world_cannot_tell(kitchen):
    looks = WorldLooks()
    assert looks(Link(locatum=kitchen.door, relatum=kitchen.hand)) is None  # a held door stays on its hinge
    assert looks(Link(locatum=kitchen.carton, relatum=kitchen.hand)) is False
    assert looks(PartWhole(locatum=kitchen.door, relatum=kitchen.fridge)) is True
    assert looks(PartWhole(locatum=kitchen.carton, relatum=kitchen.fridge)) is False
    assert looks(Opening(locatum=kitchen.carton)) is None
