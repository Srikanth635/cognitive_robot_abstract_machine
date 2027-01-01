"""In CRAM's own kitchen, with a PR2.  It is skipped where CRAM is not installed."""

from contextlib import contextmanager
from dataclasses import dataclass

import pytest

pytest.importorskip("coraplex")

from krrood.entity_query_language.factories import entity, set_of, variable  # noqa: E402
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional as Transform  # noqa: E402
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment  # noqa: E402
from semantic_digital_twin.robots.pr2 import PR2  # noqa: E402
from semantic_digital_twin.semantic_annotations.mixins import HasFillLevel  # noqa: E402
from semantic_digital_twin.semantic_annotations.semantic_annotations import (  # noqa: E402
    BottleCap,
    Bowl,
    Cupboard,
    Fridge,
    Lid,
    Milk,
    MilkCarton,
    Mug,
    Pot,
    Table,
    WineBottle,
)
from semantic_digital_twin.specifications.connections import Connection6DoFSpecification, FixedConnectionSpecification  # noqa: E402
from semantic_digital_twin.specifications.robots import RobotSpecification  # noqa: E402
from semantic_digital_twin.world_description.geometry import Scale  # noqa: E402

from kr_systems.knowledge_systems.image_schemas import (  # noqa: E402
    Above,
    CannotTakePart,
    Containment,
    Covering,
    Following,
    GoesOutOf,
    ImageSchema,
    Link,
    Opening,
    PartWhole,
    Requires,
    SourcePathGoal,
    Support,
    scenes_like_now,
)
from kr_systems.knowledge_systems.image_schemas.digital_twin import HoldsNow, ImageSchemas, WorldLooks  # noqa: E402
from kr_systems.knowledge_systems.image_schemas.digital_twin.looking import MovingLooks  # noqa: E402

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


def test_a_robot_drives_up_and_picks_up(kitchen):
    kitchen.put_on_the_table()
    [robot] = kitchen.of(PR2)
    event = ImageSchemas().imagine("MoveAndPickUpAction", robot=robot, hand=kitchen.hand, object=kitchen.carton, support=kitchen.table)
    following = Following(event=event, looks=WorldLooks(), source="a test")
    following.look(at=0)
    kitchen.put_on_the_table(higher=0.3)
    with kitchen.held():
        assert following.finish(at=1) == []
    assert [each.number + 1 for each in following.seen] == [1, 3]
    assert following.untold == []


def test_only_a_robot_or_somebody_drives(kitchen):
    with pytest.raises(CannotTakePart):
        ImageSchemas().imagine("NavigateAction", robot=kitchen.fridge)


# %% what the digital twin says that a thing is


def beside(kitchen, kind, name, z, at=(4.0, 4.0), connection=None, **fields):
    """A new thing of a kind, where nothing else is."""
    return kind.create_with_new_body_in_world(
        name=name,
        world=kitchen.world,
        scale=Scale(x=0.1, y=0.1, z=0.1),
        world_root_T_self=kitchen.at(*at, z),
        parent_connection_specification=connection or Connection6DoFSpecification(),
        **fields,
    )


def test_a_thing_is_the_same_whether_its_body_or_its_annotation_is_given(kitchen):
    looks, fridge, door = WorldLooks(), kitchen.fridge, kitchen.door
    for schema in (Opening(locatum=fridge), Opening(locatum=fridge.root)):
        assert looks(schema) is False
    for schema in (PartWhole(locatum=door, relatum=fridge.root), Covering(locatum=door.root, relatum=fridge.root)):
        assert looks(schema) is True


def test_a_hand_can_be_named_by_its_arm_its_robot_or_its_body(kitchen):
    looks, [robot] = WorldLooks(), kitchen.of(PR2)
    arm = next(each for each in robot.all_arms if each.end_effector is kitchen.hand)
    hands = [kitchen.hand, kitchen.hand.root, arm, robot]
    assert [looks(Link(locatum=kitchen.carton, relatum=each)) for each in hands] == [False] * 4
    with kitchen.held():
        assert [looks(Link(locatum=kitchen.carton, relatum=each)) for each in hands] == [True] * 4


def test_the_surface_of_a_table_supports_what_the_table_does(kitchen):
    kitchen.put_on_the_table()
    with kitchen.world.modify_world():
        surface = kitchen.table.calculate_supporting_surface()
    assert WorldLooks()(Support(locatum=kitchen.carton, relatum=surface)) is True


def test_an_open_vessel_is_open_until_a_lid_lies_on_it(kitchen):
    looks = WorldLooks()
    assert looks(Opening(locatum=beside(kitchen, Bowl, "bowl_to_look_into", 1.0))) is True
    pot = beside(kitchen, Pot, "pot", 1.0, at=(5.0, 4.0))
    lid = beside(kitchen, Lid, "lid", 2.0, at=(5.0, 4.0))
    assert looks(Opening(locatum=pot)) is True
    assert looks(Covering(locatum=lid, relatum=pot)) is False
    lid.root.parent_connection.origin = kitchen.at(5.0, 4.0, 1.1005)
    assert looks(Opening(locatum=pot)) is False
    assert looks(Covering(locatum=lid, relatum=pot)) is True


def test_nothing_is_said_of_a_bottle_whose_cap_nobody_has_found_or_that_cannot_turn(kitchen):
    looks, bottle = WorldLooks(), beside(kitchen, WineBottle, "bottle", 1.0, at=(6.0, 4.0))
    assert looks(Opening(locatum=bottle)) is None
    cap = beside(kitchen, BottleCap, "cap", 1.1, at=(6.0, 4.0), connection=FixedConnectionSpecification())
    with kitchen.world.modify_world():
        bottle.bottle_cap = cap
    assert looks(Opening(locatum=bottle)) is None
    assert looks(Covering(locatum=cap, relatum=bottle)) is None


@pytest.mark.parametrize("wrong", [{"object": "table"}, {"hand": "fridge"}, {"object": "fridge"}])
def test_nobody_plays_a_part_that_the_digital_twin_rules_out(kitchen, wrong):
    things = {"hand": kitchen.hand, "object": kitchen.carton, "support": kitchen.table}
    for role, name in wrong.items():
        for thing in (getattr(kitchen, name), getattr(kitchen, name).root):
            with pytest.raises(CannotTakePart):
                ImageSchemas().imagine("PickUpAction", **things | {role: thing})


def test_what_a_hand_opens_and_what_the_digital_twin_says_nothing_of_is_allowed(kitchen):
    system = ImageSchemas()
    system.imagine("OpenAction", hand=kitchen.hand, container=kitchen.fridge, door=kitchen.door)
    unknown = system.imagine("PickUpAction", hand="left hand", object=kitchen.world.root, support=None)
    assert unknown.participants["support"] == "support"


# %% pouring


@dataclass(eq=False, kw_only=True)
class CartonWithLevel(MilkCarton, HasFillLevel):
    """A carton whose level is measured."""


@dataclass(eq=False, kw_only=True)
class MugWithLevel(Mug, HasFillLevel):
    """A mug whose level is measured."""


PLACE = (7.0, 4.0)
UPRIGHT, TIPPED = 0.0, 1.85
"""The second is how far Coraplex tilts a vessel to pour."""


class Pouring:
    """A carton and a mug, which already has something in it."""

    def __init__(self, kitchen, number):
        self.kitchen = kitchen
        at = (PLACE[0] + number, PLACE[1])
        self.mug = beside(kitchen, MugWithLevel, f"mug{number}", 0.5, at=at)
        self.carton = beside(kitchen, CartonWithLevel, f"carton{number}", 0.9, at=(at[0], at[1] + 1))
        self.mug.initialize_fill_level(initial_fill=0.1)
        self.carton.initialize_fill_level(initial_fill=0.9)
        with kitchen.world.modify_world():
            self.milk = Milk(root=self.carton.root)
            kitchen.world.add_semantic_annotation(semantic_annotation=self.milk)
        self.event = ImageSchemas().imagine("PouringAction", hand=kitchen.hand, object=self.carton, contents=self.milk, goal=self.mug)

    def hold(self, aside, tilt):
        """Beside the mug, tipped towards it."""
        x, y = self.mug.root.global_transform.to_np()[:2, 3]
        self.carton.root.parent_connection.origin = Transform.from_xyz_rpy(
            x=x, y=y + aside, z=0.9, roll=tilt, reference_frame=self.kitchen.world.root
        )

    def run(self, milk):
        self.carton.fill_connection.fill_level -= milk
        self.mug.fill_connection.fill_level += milk


@pytest.fixture(scope="module")
def numbers():
    return iter(range(10))


@pytest.fixture
def pouring(kitchen, numbers):
    return Pouring(kitchen, next(numbers))


def test_a_tipped_vessel_is_above_what_its_lip_is_over(pouring):
    looks, above = WorldLooks(), Above(locatum=pouring.carton, relatum=pouring.mug)
    pouring.hold(aside=0.07, tilt=UPRIGHT)
    assert looks(above) is False
    pouring.hold(aside=0.07, tilt=TIPPED)
    assert looks(above) is True
    pouring.hold(aside=0.07, tilt=-TIPPED)
    assert looks(above) is False, "it is tipped the other way"


def test_it_is_not_known_where_a_vessel_without_a_known_opening_pours_over(pouring):
    bottle = beside(pouring.kitchen, WineBottle, "tipped_bottle", 0.9, at=(pouring.mug.root.global_transform.to_np()[0, 3] + 0.07, PLACE[1]))
    looks, above = WorldLooks(), Above(locatum=bottle, relatum=pouring.mug)
    assert looks(above) is False
    x, y, z = bottle.root.global_transform.to_np()[:3, 3]
    bottle.root.parent_connection.origin = Transform.from_xyz_rpy(x=x, y=y, z=z, roll=TIPPED, reference_frame=pouring.kitchen.world.root)
    assert looks(above) is None


@pytest.mark.parametrize("poured", [0.3, 0.9])
def test_the_milk_leaves_its_carton_also_if_only_a_part_of_it_is_poured(pouring, poured):
    watching = MovingLooks(event=pouring.event)
    following = Following(event=pouring.event, looks=lambda schema: True if isinstance(schema, Link) else watching(schema), source="a test")
    steps = [(0.5, UPRIGHT, 0), (0.0, UPRIGHT, 0), (0.07, TIPPED, 0), (0.07, TIPPED, poured), (0.0, UPRIGHT, 0), (0.5, UPRIGHT, 0)]
    for moment, (aside, tilt, milk) in enumerate(steps):
        pouring.hold(aside, tilt)
        pouring.run(milk)
        watching.notice(moment)
        following.look(at=moment)
    assert following.finish(at=len(steps)) == []
    assert [each.number + 1 for each in following.seen] == [1, 2, 3, 4, 5, 6]


def test_what_one_look_tells_of_the_milk(pouring):
    looks = WorldLooks()
    inside, poured = Containment(locatum=pouring.milk, relatum=pouring.carton), Containment(locatum=pouring.milk, relatum=pouring.mug)
    assert looks(inside) is True
    assert looks(poured) is None, "there is something in the mug, and nobody knows what"
    pouring.run(-0.1)
    assert looks(poured) is False
    pouring.carton.fill_connection.fill_level = 0
    assert looks(inside) is False
